---
orphan: true
---

# HIP fabric mapping and Store validation

This note records the configuration and evidence for the shared development
branch at `dcb71b64041466c80f612d058fe768b74b4c3a1d`. The integration preserves
that tested production code and its defaults. Subsequent documentation and CPU
test packaging have no intended production behavior changes.

## Per-device fabric mappings

`MC_HIP_FABRIC_PER_DEVICE_MAPPING` is disabled when unset, empty, or `0`.
Setting it to `1` enables separate mappings of a remote fabric allocation for
each local copy device. As with the existing environment flag helper, any
nonempty value other than `0` also enables it. Use `0` and `1` in deployments.

The physical allocation remains shared. Each local device imports it under its
own device context, with an independent virtual address and runtime mapping
object. This consumes additional virtual address space, page tables, and
runtime resources. IPC and POSIX mappings retain the shared cache behavior.

A change in the remote descriptor generation, length, or handle type
invalidates the applicable cached mappings across devices. Copies already in
progress retain shared ownership of their mapping until completion. Enabling
the option also validates the length on shared-cache fast hits. The option
introduces no new Store wire fields. Native components that use the modified
transport and Store classes must be rebuilt together because their C++ layouts
and interfaces changed in the tested development stack.

The owner selects the local copy device before mapping a requester buffer.
With a shared mapping, the first import can associate the remote allocation
with a different device from a subsequent copy stream. The installed HIP
binary examined in this experiment contains a stream-selection branch for
that combination. Controlled copying and HSA submission observations support
an associated serialization cost. The observations do not establish physical
DMA routing or execution-engine utilization.

## Tested configuration

The December 24, 2026 Beijing-time run used e17-13 with two P GPUs and
e17-15 with four D GPUs.
Each tray had one 128 GiB DRAM owner. Four D HBM owners, each holding 86 GiB,
remained resident during the measurements. Both DRAM owners used plain NUMA
bind1. The requester relay pool was 512 MiB per device and the owner relay pool
was 256 MiB. Relay slots were 16 MiB with eight rounds in flight.

PUT and GET grouping were enabled, requester buffers satisfied the
`source_ready=True` contract, `MC_HIP_MEMCPY_BATCH=0`, and owner one-hop
buffers-ready was disabled. Kernel NUMA balancing remained 1 and proactive
compaction remained 20. These results depend on the tested combination.

| Formal point | GET GB/s | PUT GB/s | Total GB/s |
| --- | ---: | ---: | ---: |
| D DRAM, fresh requesters 1 | 127.517 | 123.839 | 251.356 |
| D DRAM, fresh requesters 2 | 127.813 | 124.169 | 251.981 |
| D DRAM, fresh requesters 3 | 127.389 | 123.829 | 251.218 |
| P DRAM | 104.397 | 104.035 | 208.432 |

Each point ran for 60 seconds. Rates are successful logical payload bytes in
decimal GB/s across both P requesters, divided by their common wall time,
including timed recycling and final completion waits. Formal Store processes
had no HSA observer loaded. All formal API and recycling errors were zero.

The D mean was 251.518 GB/s with a range equal to 0.303% of the mean. The
previous f4 configuration produced 137.376, 251.328, and 251.534 GB/s. The three
new runs reproduced the prior high state. They do not establish that a low
state can never recur. The P historical reference was 120.980 GB/s at an older
1680 build. Its 72.29% difference includes multiple code changes and one new
P measurement, so it does not isolate the per-device option's effect.

The bounded Store observations contained 23,709 complete D owner/copy pairs
and 6,445 P pairs with matching identity, fields, and bytes. Mapping records
showed separate virtual addresses for each local device, with matching
attribute, local, and current device values. D0 and D1 still had longer host
completion waits than D2 and D3.

## Dynamic HSA observations

A separate raw diagnostic fixed host registration on D0, the copy stream on
D1, the access-grant order D0 then D1, and the final access set. Both points
used the same P1 512 MiB backing. Changing the import device changed the
arguments observed at `hsa_amd_memory_async_copy_on_engine`.

| Import device | Submitted GPU agent | Observed engine arguments |
| --- | --- | --- |
| D0 | D0 | 1 |
| D1 | D1 | 1, 2, 4, 8, 16, 32, 64, 128 |

The installed headers define these engine IDs as one-hot values. Each point
recorded 1,024 submissions with successful return codes. Of those, 128 were
warmup submissions and 896 were inside the timed window. The record budget
covered about 51.4 ms and 35.8 ms of the two 2-second diagnostics. It did not
cover their entire duration. HSA API arguments alone cannot prove that eight
physical DMA engines executed concurrently. The observer did not directly
trace the HIP null-stream branch.

The earlier controlled 20-second raw experiment measured mixed rates of
69.834 and 126.064 GB/s under the two import contexts. Those figures describe
the controlled raw workload. They do not quantify a model throughput gain.

## Regression evidence and coverage limits

The mapping candidate passed 65 targeted ASan/UBSan CPU cases and 200
concurrent case executions. The complete production-linked CPU regression
recorded 300 cases, with 298 passing and two conditional trace-off skips.
Those same two cases passed in the trace-on suite. The prior 298 baseline
case names and statuses remained unchanged. The delivery package rebuilt the
four production targets together.

The reusable mapping test runner is
`mooncake-transfer-engine/tests/hip_mapping_cpu/run.py`. It extracts production
method bodies and the device guard from the current checkout, with fake HIP
open/grant calls, fixture metadata, and a shared-mutex lock adapter. These
CPU tests validate that simulated environment. Real HIP device behavior is
covered only by the separately described GPU measurements. The runner's
README lists dependencies, source-identity checks, and commands.

The integrated stack also contains behavior changes in TCP HIP staging,
strict relay shutdown, HIP relay nonblocking streams and producer events,
one-hop mapping lifetime, and grouped READ slot packing. These changes retain
their existing defaults in this integration. They are part of the validation
scope and should be considered during deployment review.

GPU coverage is concentrated on the small-pool HIP configuration described
above. TCP GPU staging, protocol fallback, unknown-completion faults,
concurrent mapping invalidation, and every shutdown race have not received
equivalent real-device coverage. The failure policy can retain buffers and
mappings while waiting for uncertain device completion, with a corresponding
risk of extended blocking.

Payload content accuracy was deferred for these performance experiments.
Full P 1024 GiB and D 1800 GiB DRAM pools, long-running stability, model
compute contention, and model end-to-end throughput remain unvalidated.
The HBM direct-transfer path is under separate investigation. Neither Store
link saturation nor the 260k tok/s/GPU model target is established here.

The benchmark harness, raw logs, exact checksums, and independent reports
are referenced by the [performance report](https://github.com/wuhuikx/LLM-Booster/issues/838#issuecomment-8008960818).
The local shared evidence directory is
`/srv/agent-ant-455/data/codex-c256-review/store_per_device_0512/`.
The GPU-ready archive SHA256 is
`a543bcdb0ca6a85c5c2fe97a41669c3d314c11ba5b07a69fb5b4f13fc38804af`.

## Contribution history

The tested history is retained without rewriting frozen candidate commits.
Haifeng supplied patches authored by
`georgelin <georgelin0825@gmail.com>` with the original trailer
`Co-Authored-By: Claude <noreply@anthropic.com>`. The table records the source
and local integration identities. Codex performed the local adaptations,
review corrections, experiments, analysis, and this integration documentation.

| Contribution | Source identity | Tested local identity |
| --- | --- | --- |
| One-hop mapping lifetime holder | `f25b2505` | `086b37d0` |
| Relay batch switch coverage | `02457b57` | `d272e376` |
| Copy phase tracing | `b599e59d` | `e073a491` |
| Mapping tracing and correction | `7784193c`, `8d751d35` | `5e7bd549`, `c84e0547` |
| Paired sampling | `cfd29714`, superseding `46b30414` | `f4b4a543` |
| Safe pointer observations | Review of withdrawn `59cc0aab` | `645f84ad` |
| Per-device fabric mappings | `2447f7ef` | `80443d0f`, `dcb71b64` |

The local per-device adaptation corrected cross-type generation invalidation,
trace-budget handling, and shared-cache length validation. The safe pointer
observation adaptation removed allocation-handle observations. An earlier
retain-lifetime concern was disproven by inspection of the installed runtime,
whose retain function increments its reference count. That concern is not a
basis for the current fix. Host-split patch `b93425e4` is outside this tested
stack.
