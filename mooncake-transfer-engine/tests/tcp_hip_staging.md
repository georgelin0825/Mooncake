# TCP HIP staging copy

The HIP build uses a pinned host buffer owned by each TCP session. Each device
used by that session has a nonblocking copy stream and an untimed ordering
event. Before each copy, the event records work already submitted to the device
null stream. The copy stream waits for that event, enqueues `hipMemcpyAsync`,
and synchronizes before socket-buffer reuse or normal terminal publication.

The host-only path continues to use the caller's host buffer directly. It makes
no stream, event, or pinned allocation. Other accelerator implementations retain
their existing copy paths. Wire framing, chunk size, placement, lease settings,
and Store grouping are unchanged.

## Error handling

Failures before device-buffer references are submitted may fail the transfer.
An asynchronous-copy enqueue error is followed by stream synchronization before
reporting failure. A failed synchronization leaves completion unconfirmed.

In that case the session retains itself and its resources, cancels its timers,
and refuses terminal publication through completion, acknowledgment, abort, or
timeout handlers. Client lane shutdown retains the current work and its owning
group after I/O threads have joined. Its TE batch remains busy. This preserves
the existing distinction between a caller's logical timeout and device work
whose completion has not been observed.

This is fail-closed handling for an exceptional device-runtime failure. The
affected process group must be stopped and recreated to reclaim the retained
resources. It provides no indefinite recovery mechanism. The existing remote
failure protocol does not generally establish that an unresponsive peer has
stopped touching registered target memory. This change does not add such a
protocol or make new guarantees about that remote lifetime.

## CPU checks

`tcp_staging_copy_test` injects a fake runtime. It checks allocation reuse and
growth, multiple device ownership, null-stream ordering, stream/event setup
failures, asynchronous-copy failure followed by drain, unconfirmed drain,
resource retention, and runtime-exit cleanup behavior. It needs no GPU runtime.

`tcp_session_quarantine_test` includes the actual session implementation with
accelerator paths disabled. It checks terminal calls, valid and malformed
acknowledgments, cancellation and progress handling after quarantine, the
shutdown retention predicate, and server suppression of further requests and
acknowledgments. It also checks that ordinary terminal publication still occurs
once. These CPU tests do not measure HIP scheduling or prove a performance gain.

With unit tests enabled, build and run the two corresponding CMake targets.
GPU validation remains necessary for the HIP runtime implementation and its
performance under concurrent model execution.
