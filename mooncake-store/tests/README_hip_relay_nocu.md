# Relay NoCU CPU validation

`MC_RELAY_D2D_NOCU` opts relay copies into the HIP NoCU copy kind when
`MC_HIP_MEMCPY_BATCH=0`. Unset, empty, and `0` leave the option disabled.
The option is read once per process. It also requires the HIP header feature
check `MC_HIP_HAS_MEMCPY_D2D_NOCU` to succeed.

Each piece uses the NoCU kind only when both pointer queries report plain
device memory. Host, managed, unrecognized, and failed pointer queries use the
default copy kind. Batching keeps its existing path, including one-piece
submissions and retries of a refused suffix. The same stream, producer event,
source-readiness contract, and completion drain remain in use.

## Trace interpretation

`nocu_attempted_pieces` counts calls submitted with the NoCU kind. It includes
the call that returns an enqueue error. The old `nocu_pieces` label introduced
by the candidate has been renamed to make this explicit.

An enqueue returning `hipSuccess` means the request was accepted. This trace
does not expose a separate accepted-piece count. Completion is established
by the existing stream drain. `ok=0` can also describe a drain that initially
failed and later settled, while the operation retained its buffers throughout.

The counter records API selection. It provides no measurement of physical
DMA engine activity, GPU utilization, transferred bytes, or performance gain.
Pointer-query overhead contributes to total host time and is outside the
reported enqueue phase time.

## CPU test scope

`hip_relay_batch_copy_test` uses a fake runtime to cover copy-kind selection,
unchanged batching and fence behavior, refusal handling, and the trace count.
The refusal test verifies two NoCU attempts, one accepted copy, no third
submission, and a drained prefix.

Imported IPC pointers have no separate classification branch. The actual
attributes reported by the deployed HIP runtime require a device-backed
check. CPU tests can exercise possible attribute values and cannot establish
the attributes of a real IPC mapping or a throughput improvement.
