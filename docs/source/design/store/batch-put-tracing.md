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
