# Batch put tracing

The native client can record the phases of an individual slow batch put. The
feature is disabled by default. It changes no retry, transfer grouping, stream,
allocation or synchronization policy.

Enable it before the first batch put in the process.

```bash
export MC_STORE_BATCH_PUT_TRACE=1
export MC_STORE_BATCH_PUT_TRACE_SLOW_US=100000
```

`MC_STORE_BATCH_PUT_TRACE` accepts `1`, `true` or `on` to enable tracing. Other
values leave it disabled. The threshold is an unsigned integer in microseconds
and defaults to 100,000 microseconds. Zero records every completed call. Invalid
or overflowing thresholds retain the default. Configuration is read once at
first use.

## Output and correlation

Each qualifying call writes one `[BATCH-PUT-TRACE]` JSON record. The record has
`schema_version=1`, a process-local `batch_id`, `pid`, Linux `native_tid`, and
`mono_start_ns` and `mono_end_ns` in the `CLOCK_MONOTONIC` clock domain. A nested
call has a nonzero `parent_batch_id`.

`RealClient::batch_put_from` owns the outer record. Its synchronous
`Client::BatchPut` contributes phases to the same record. A direct C++ BatchPut
call owns its own record with `api="BatchPut"`. Python argument conversion and
GIL transitions are outside the native record.

On Linux, Python `time.monotonic_ns()` and `threading.get_native_id()` can bracket
the synchronous call. Match records using the process and native thread, then
require the complete native interval to be contained in exactly one Python call
interval. Preserve ambiguous matches as unassigned. Log ordering and wall-clock
timestamps are insufficient. Monotonic timestamps from different hosts cannot
be compared directly.

## Phases

| Field | Scope |
| --- | --- |
| `client` | The complete Client BatchPut overload |
| `prepare` | Configuration checks, operation construction and checksums |
| `start` | StartBatchPut, including request preparation and response processing |
| `start_rpc` | The synchronous BatchPutStart RPC invocation |
| `pre_submit` | Staging, cold-write preparation and cold task initiation |
| `submit` | SubmitTransfers |
| `wait` | WaitForTransfers |
| `post_wait` | SharedKv and DFS writes, transfer metrics and cold-result collection |
| `finalize` | FinalizeBatchPut, including End and Revoke RPCs |
| `collect` | CollectResults and result counting |

An unvisited phase is `null`. Each visited phase contains `mono_start_ns`,
`mono_end_ns`, `duration_ns`, `calls` and `exceptions`. All time fields use
nanoseconds. Repeated calls accumulate duration while the start and end fields
enclose all those calls, including gaps.

`client` contains the other Client phases. `start_rpc` is nested inside `start`.
Do not add these inclusive intervals together. RPC duration includes connection,
request and response work. It does not isolate network time, server locks or
allocator time. Transfer wait can include relay queues and device work. An
exception can also leave cleanup time outside the narrower phase intervals.

## Results and limitations

The record reports key, requested-byte, slice and result counts. Requested bytes
are valid only when `requested_bytes_valid` is true. `ok_count` includes the API's
idempotent success for existing objects. `already_exists_count` preserves that
internal distinction. `no_available_handle_count` counts failed keys.

`exception=true` marks stack unwinding and forces `results_known=false`. Unknown
counts must not be treated as successful zero-result calls. `client_entered`
distinguishes validation failures that returned before Client BatchPut.
`clock_valid=false` invalidates time comparisons for that record.

The new record contains no keys, key hashes, buffer addresses, payload bytes or
exception messages. Existing application logs retain their existing behavior.

Only calls that return or unwind can emit complete records. Process termination,
fatal signals, blocked calls and failed log output can leave missing records.
The final native timestamp precedes log formatting and output, so Python's outer
interval can include this extra observation cost. Enabling logs can affect tail
latency. Default-off and enabled costs should be measured for the intended
workload before drawing performance conclusions.

## Transfer path diagnostics

The Store can also record memory transfer submissions reached through
`TransferSubmitter::submit`, `submit_batch`, `submitRangeRead` and
`submitRangeWrite`. This diagnostic is disabled by default.

```bash
export MC_STORE_TRANSFER_TRACE=1
export MC_STORE_TRANSFER_TRACE_SLOW_US=100000
```

The enable flag accepts `1`, `true` and `on`. The unsigned microsecond threshold
has a default of 100,000. Zero records all published results. Invalid or
nanosecond-overflowing values retain the default. Both variables are read once
at first use. Errors, timeouts and failed submissions bypass the slow threshold.

Each emitted `[STORE-TRANSFER-TRACE]` JSON object has `schema_version=1`.

| Field | Meaning |
| --- | --- |
| `pid`, `task_id`, `parent_task_id` | Process-local task identity and its parent, with zero for no parent |
| `submit_tid` | Original submitting Linux thread ID, preserved through relay fallback |
| `context_tid` | Thread that created this trace scope, which can differ from the worker executing the transfer |
| `api`, `api_call_id` | `BatchGet` call identity, or the enclosing batch-put API and ID when its trace is enabled, otherwise `unknown` and zero |
| `batch_put_id`, `parent_batch_put_id` | IDs copied from the submitting thread's existing batch-put trace, with zero when unavailable |
| `op`, `intent` | `READ` or `WRITE` and the numeric Store transfer intent |
| `path` | `LOCAL_MEMCPY`, `TRANSFER_ENGINE`, `DEVICE_RELAY`, `SPLIT` for an aggregate, or `UNKNOWN` before a path is selected |
| `bytes`, `slice_count`, `transfers` | Requested payload size and slices, grouped by complete source and destination endpoints |
| `submit_ns`, `event_ns` | Start of the Store submission scope and time of the recorded event in `CLOCK_MONOTONIC` nanoseconds |
| `event`, `result_published_ns`, `error_code` | `result_published` with the Store result publication time and numeric error code, or `submission_failed` with both fields null |
| `backend_terminal` | Whether this path observed the backend as terminal, or null when that was not established |
| `timed_out` | Whether Store published its result through a transfer timeout branch |
| `relay_fallback` | Whether the recorded relay task actually entered its Transfer Engine fallback |
| `te_batch_id` | The engine's opaque batch ID, also present in existing engine timeout logs, or null before batch allocation |
| `metadata_valid` | False when diagnostic metadata could not be represented completely |
| `clock_valid` | False when a timestamp is zero or the event precedes its submission, invalidating duration calculations |

Enable `MC_STORE_BATCH_PUT_TRACE` as well to obtain batch-put correlation IDs.
Transfer tracing alone identifies `BatchGet` through a scope in both Client
BatchGet overloads. The overloads share one call ID. IDs from different APIs
must be interpreted with their API and PID. Batch-put IDs and transfer task IDs
use separate counters.

The submitting thread captures the API, endpoint and parent context before
asynchronous work starts. A fallback worker receives an owned copy. It does not
read the submitting thread's thread-local batch-put state. A split batch creates
child tasks, and a relay fallback creates a Transfer Engine child task. These
records overlap in bytes and time. Do not sum an aggregate or relay parent with
its children. Fast successful children can be absent because of threshold
filtering. Several futures sharing one operation produce at most one result
record for that operation.

Endpoint direction follows the transfer opcode. For a read, the remote endpoint
is the source and the submitting endpoint is the destination. Endpoint equality
includes the complete endpoint string. Sharing a host or IP does not establish
that a transfer uses in-process memcpy. The `path` field records the path Store
selected. Requested byte counts do not measure bytes successfully transferred.
The records contain no raw keys, key hashes, buffer addresses or payloads.

### Result publication and backend lifetime

`result_published_ns` marks publication into Store's operation state. It does not
measure DMA completion, callback quiescence, buffer reuse safety or completion
of the enclosing request. A 60-second failure can be returned while engine work
remains busy and cleanup is deferred.

A polling timeout leaves `backend_terminal=null` because that timeout branch
does not query backend status again. An event-driven timeout reports the false
completion predicate it observed. A successful status query over every engine
task, or an observed completed event-driven batch, can report
`backend_terminal=true`. This observation still does not establish that all
backend callbacks have left their cleanup paths. Failed status queries,
relay results and split aggregates leave the field null. Successful local memcpy
reports true after its existing copy synchronization. A local copy error leaves
it null. No synchronization, event insertion, stream flags, placement, transfer
ordering or timeout behavior is changed by this diagnostic.

### Coverage and observation cost

The diagnostic covers the memory paths above. It does not trace scatter, file,
NVMe-oF, metadata RPC or individual relay rounds. Store cannot observe backend
dequeue timing here. Transfer Engine result publication follows the existing
polling or waiting behavior. A never-observed engine future, permanently blocked
operation, process exit or failed logging can leave no result record. There is
no watchdog and no independent observation of eventual DMA termination after a
Store timeout.

Formatting and output occur outside the operation state, memcpy queue and split
collection locks. Output remains synchronous. A workload with many slow keys
can still produce many records and delay a transfer worker or its caller.
Neither disabled nor enabled tracing overhead has been measured for this
candidate. Treat enabled runs as diagnostics and assess observation cost before
using their timings for performance comparisons.

The added shared state changes the native C++ `OperationState` layout. Rebuild
native components together. This local diagnostic does not change the Store
wire protocol.
