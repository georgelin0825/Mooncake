---
orphan: true
---

# HIP NoCU validation for remote HBM

This note records the December 24, 2026 development test of
`f5c2c199ad3253e0c6a440a6dc817da0f8c1d124`, based on shared branch commit
`22f20da5a9e19ba5b20717fcbd3cfdb77656f1cf`.

## Configuration and compatibility

`MC_HIP_D2D_NOCU` defaults to off. Enabling it selects the public
`hipMemcpyDeviceToDeviceNoCU` kind for HipTransport copies classified as
device-to-device. Those copies bypass `hipMemcpyBatchAsync`. Host-to-device,
device-to-host, and the Store device relay retain their existing implementation.
Stream selection, completion events, and mapping ownership are unchanged.

The option accepts `0`, `1`, `false`, and `true`. Boolean words are
case-insensitive. Invalid values generate a warning and preserve the current
setting. CMake checks for the public enum. Builds using older headers remain
supported and warn if the option is requested without enum support. Startup
logs report the requested and effective setting, header support, and whether
NoCU bypasses batching.

The modified C++ configuration and transport layouts require rebuilding the
native components together. This experiment rebuilt the Python Store binding,
Transfer Engine binding, `libasio.so`, and `mooncake_master`. The option adds
no wire-protocol field.

## Measured workload

The run used two P GPUs on e17-13 and four D GPUs on e17-15 in the same fabric
domain. P and D each had one 128 GiB DRAM owner. Four D HBM owners each held
86 GiB. These pools remained resident throughout the Store comparison.

The workload used the real Store APIs with sustained PUT allocation and
recycling, plus GETs of seeded objects. Each API operation contained 26 pieces
of 4,976,640 bytes, or 129,392,640 payload bytes. Each requester used a pool of
64 HIP streams. C4 means four reader and four writer threads per requester.
C1 means one reader and one writer per requester.

The four formal points used the same candidate package and owner processes.
Each point started fresh requester processes. Only their NoCU setting and the
listed concurrency changed. Owners kept NoCU off. Other relevant settings
included per-device fabric mapping on, HIP batch submission off, target grouping
on, and the existing source-ready contract. Host NUMA balancing remained at 1
and proactive compaction at 20.

Formal points ran without HSA or ROCProfiler tools. Throughput uses completed
logical payload bytes divided by the common requester-host interval, from the
earliest start to the latest completion. GET and PUT are reported separately
and summed. The interval includes final completion draining. Units are decimal
GB/s.

| Point | Duration | GET | PUT | Combined |
|---|---:|---:|---:|---:|
| C4 off, before | 20 s | 104.910 | 97.485 | 202.395 |
| C4 on | 60 s | 1108.901 | 869.934 | 1978.835 |
| C4 off, after | 20 s | 101.044 | 97.325 | 198.369 |
| C1 on | 20 s | 410.479 | 316.387 | 726.865 |

The enabled C4 result was 9.777 times the first disabled result and 9.976 times
the return result. The two disabled results differed by 1.99%. All four points
had zero API and recycling errors, normal requester exits, and completed Store
shutdown. Independent checks verified native identities, actual settings,
owner mappings, object placement, completed bytes, and time accounting.

The enabled C4 interval was 60.011209306 seconds, with 514,299 successful GETs
and 403,468 successful PUTs. Its 60 complete one-second windows ranged from
1869.853 to 2006.233 GB/s, with a coefficient of variation of 1.07%. Six
successive ten-second averages were 1948.886, 1971.491, 1981.648, 1993.345,
1988.092, and 1991.560 GB/s. The last windows showed no throughput decline.
Mean GET latency on the two requesters was approximately 0.919 and 0.924 ms.
Mean PUT latency was approximately 1.086 and 1.091 ms.

A previous raw-copy test recorded 2258.321 GB/s with NoCU. It used a similar
piece shape and four remote owners but had different allocation, metadata,
recycling, and GET/PUT balance. The comparison provides context for the Store
result. It does not establish a physical bandwidth limit or an exact Store
efficiency ratio.

## Content checks and coverage

A dedicated transport-content test preceded the Store measurements. Each copy
kind used two importer and four exporter processes with fresh backing memory.
Owner, importer, lane, piece, and word position contributed to unique payload
patterns. Each piece had 256-byte guards on both sides. P independently checked
GET destinations and local guards through device-to-host copies. After both
importers stopped, D independently checked PUT destinations, unchanged GET
sources, guards, and allocation padding.

For each copy kind, the two importers completed 1,664 piece copies. Endpoint
checks covered 16,562,257,920 payload bytes and 7,667,712 guard bytes, with zero
bad words. These counts include repeated endpoint verification and are excluded
from performance accounting. Independent readers verified all 12 processes,
their runtime libraries, arguments, visible devices, exits, and cleanup order.

The content test created 64 streams and used 32 in its one-round workload.
Guards changed its spacing relative to the throughput workload. This validates
the selected regions of the new transport test. It does not retrospectively
verify earlier raw-copy data or every object in the Store performance runs.
Model accuracy testing remains outside this experiment.

## Copy-path and profiling evidence

The installed HSA binary has a branch that selects an internal `BlitKernel`
when the source, destination, and executing agent are the same and
`force_sdma` is false. Earlier raw-copy observations matched that condition
under the default copy kind. Switching to NoCU changed the observed argument
to true.

The new Store HSA diagnostic recorded the same local P source and destination
agent, `force_sdma=true`, and successful API statuses for both GET and PUT.
Each requester reached its 65,536-record limit, including 260 initialization
records and 65,276 timed records. The observed timed span was approximately
0.343 seconds. The records establish submission behavior for that span.
They do not measure physical engine utilization or cover the full diagnostic.

The actual HIP runtime hash was
`a64765773940767aecd4c9412c70623b8844bb991382ad5e7c5def5f2b3548ca`.
The HSA runtime hash was
`3fe3af9daca220b566739e727aa8a029fbab9d5dbec7780f26f00058cb6b5e4b`.

Full ROCProfiler tracing substantially changed the fast path. The separate
two-second diagnostic recorded 664.640 GB/s, approximately one third of the
unprofiled formal result. Its API timings therefore require their own context.
The SDK also adjusts copy intervals when converting profiling timestamps.
Copy-start differences and API wall time should not be labeled pure DMA time.

In 40 of 10,305 Store-call groups in the new trace, a reported copy end was
later than the Store return, despite matching copy counts and observed
successful HIP event queries. These transformed timestamps are unsuitable
for establishing precise completion order. This observation alone does not
establish that the actual copy completed after the API returned. The cause
of these timestamp inconsistencies has not been isolated.

Before the run, a conditional Amdahl estimate predicted approximately
626–650 GB/s. It used the previous profiled HIP API wall fraction and held the
remaining cost fixed. The formal result exceeded that estimate substantially.
Copy-dependent completion waits and tracing overhead invalidate a direct
projection of those profiled fractions onto the unprofiled workload.

## Validation and remaining scope

The candidate passed 50 extracted-production CPU cases across four combinations
of NoCU-enum and batch-API support, and the same 50 cases under ASan/UBSan.
Two independent reviewers repeated those matrices. Five production-flag syntax
checks, changed-file pre-commit checks, and the documentation HTML build passed.
CPU import and binding checks verified the packaged native libraries without
initializing GPUs. The full native build retained warnings in existing code.

An independent CPU review caught a race in the new experiment wrapper's
temporary shared setting. The wrapper was corrected to construct each command
independently and passed deterministic concurrent tests before the GPU run.
The native candidate was unchanged by that harness correction.

The measured benefit applies to P requesters accessing remote D HBM. The option
can also affect same-GPU and same-tray device copies, whose performance was not
measured here. A deployment derived from this evidence should scope opt-in to
the validated requester path while those other paths are evaluated.

Full-capacity P 1024 GiB and D 1800 GiB DRAM pools, with four 86 GiB HBM owners,
remain unvalidated. The large-memory nodes lacked active GPU drivers during
this run. The experiment did not start model inference or establish the
260k total tokens/s/GPU goal. GPU clock, temperature, and power telemetry were
also unavailable in this group.

The run held normal lease `Lc63279` and released it on the first normal attempt
at 06h20m26 Beijing time after stopping its containers and samplers. No source,
package, driver, or host parameter was changed during the run.

## Reproducible evidence

The reusable CPU tests are in
`mooncake-transfer-engine/tests/hip_copy_cpu/`. Their README provides normal
and sanitizer commands. The Store driver records its complete point plan,
source snapshots, actual commands, package hashes, and owner inventory in
`prepared_hbm_store_nocu_f5_13_15/`.

The internal shared evidence directory is
`/srv/agent-ant-455/data/codex-c256-review/store_nocu_0624/`.
It includes the independent formal-result and content reports, configuration,
profiling summaries, source manifests, and checksums. Performance updates are
published on [LLM-Booster issue 838](https://github.com/wuhuikx/LLM-Booster/issues/838).
Codex implemented and reviewed this incremental option, tests, and validation
documentation. The existing transport and Store implementation retains its
original contribution history.
