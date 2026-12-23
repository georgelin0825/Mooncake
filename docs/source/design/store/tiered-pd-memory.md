# Tiered P/D Memory for Prefill Workers

Prefill workers of a P/D deployment can use, through Mooncake Store, more
memory than their own host: the host DRAM of the decode tray, and a slice of
the decode tray's GPU memory (HBM). The Store then holds what the workers'
HBM evicted, in tiers the operator orders. Every hop is a GPU DMA or a
GPU-to-GPU fabric (UALink) transfer; with strict relay mode the network
interface carries no Store data.

This note describes the pieces on the Mooncake side, how to deploy them, and
what is and is not tested. It was written for a P/D deployment on two trays
in one UALink domain (P on one tray, D on the other), but
nothing in it is specific to a model.

## Tiers and Their Paths

A prefill worker (P) names, per `put`, an ordered list of segments
(`ReplicateConfig.preferred_segments`). With strict placement on the master
(below), the replica goes to the first named segment that is mounted and has
room. Where it lands decides how it moves:

| Replica in | Path | Hops | Bound |
|---|---|---|---|
| The worker's own segment (P DRAM) | `LOCAL_MEMCPY`: the worker copies between its HBM and its segment on a non-blocking HIP stream | 1 GPU DMA | the GPU's DMA to host memory |
| A host segment of a D owner (D DRAM), P buffer registered device memory, direct rounds on (opt-in) | Device relay, direct round: P HBM → UALink → D staging slot → D DRAM (D2H by the D owner) | 2 | D's DRAM↔HBM DMA |
| A host segment of a D owner (D DRAM), any other P buffer, or direct rounds off (the default) | Device relay through a slot: P buffer → P staging slot (a copy on P's GPU) → UALink → D staging slot → D DRAM | 3 | D's DRAM↔HBM DMA |
| A device segment of a D owner (D HBM) | Transfer Engine, `hip` transport: P HBM ↔ D HBM through the segment's fabric handle | 1 UALink hop | the UALink |

The initial planning estimates were about 56–60 GB/s per GPU for the
own-DRAM tier, about 50 GB/s for D DRAM through the relay, and about 1 TB/s
per GPU for D HBM. They informed the recommended order below. Measured
development configurations are recorded in the next section.

A batch whose replicas sit in several tiers is cut into one batch per path
(see [Batches](#batches)).

## Measured development configuration

The original bandwidth estimates above are historical planning assumptions.
The December 24 small-pool tests measured about 251.5 GB/s of combined D DRAM
GET and PUT traffic across two P requesters. See
[HIP fabric mapping and Store validation](hip-fabric-mapping-validation.md)
for the tested build, configuration, measurements, contribution history, and
remaining validation scope. These measurements do not establish the HBM
fabric limit or full-capacity model performance.

A subsequent default-off NoCU experiment measured 1978.8 GB/s of combined
remote-HBM GET and PUT traffic across two P requesters, compared with
202.4 and 198.4 GB/s in disabled runs before and after it. See
[HIP NoCU validation for remote HBM](hip-d2d-nocu-validation.md) for the
60-second result, independent content checks, profiling overhead, and the
remaining same-GPU, full-capacity, and model-inference scope.

## Pieces

### Strict ordered placement (master)

`mooncake_master --strict_preferred_segments` (or the key of that name in the
master's config file; `MC_MASTER_STRICT_PREFERRED_SEGMENTS=1`, which earlier
deployments set, still turns it on when neither does). A request that names
preferred segments is placed in those segments only, tried in the order
named:

- a full segment passes the replica on to the next one;
- a named segment that is not mounted (its owner is not up yet, restarted, or
  died) or not serving is passed over in the same way;
- a segment not on the list is never used. Only when no named segment is
  mounted with room does the request fail, with `NO_AVAILABLE_HANDLE`.

Device segments are segments like any other here: the order is the list.
Requests that name no segment are placed as before. Without the variable
nothing changes. `preferred_segments` may now name more segments than
`replica_num` (the Python binding used to require equal lengths): the extra
names are further candidates, in order.

Implementation: `placement/replica_allocator.cpp`, `AllocateWithRanker`
(before the requester tiers and the single-segment shortcut, which would
otherwise place outside the list).

### Device memory through the relay

The device relay (`device_relay.{h,cpp}`) moves host memory between two Store
clients through accelerator memory. Since a24dd2ea the client starting a
transfer may hold its side in device memory, a KV cache in HBM
(`MC_STORE_DEVICE_RELAY_DEVICE_SOURCE`, on by default):

```
get:  D DRAM -> D slot (H2D, by the D owner) -> UALink -> P slot -> P HBM (D2D)
put:  P HBM -> P slot (D2D) -> UALink -> D slot -> D DRAM (D2H, by the D owner)
```

Only the owner's side has to be host memory. A round stages on a slot of the
GPU the buffer is on when one is free, else on the next device in turn, so
the copy into the slot stays on one GPU. With
`MC_STORE_DEVICE_RELAY_DEVICE_SOURCE=0` a device buffer is not relayed. The
relay counts the operations it moved for device memory (`device_source_ops`,
also in the `Device relay stopped: ...` line at shutdown).

The relay never touches a device segment: owners serve only host-memory
regions, and requesters do not relay to a target inside a peer's device
buffer (a buffer published with a share handle), which the device transport
reaches directly.

(direct-rounds)=
### Direct rounds

When the P buffer is device memory registered with the Transfer Engine under
a share handle (a KV cache the engine registered), the P slot is not needed:
the D owner can open the buffer over the fabric as it opens P's slot. Such a
round is sent as a direct request, whose ranges name the buffer itself:

```
get:  D DRAM -> D slot (H2D, by the D owner) -> UALink -> P HBM
put:  P HBM -> UALink -> D slot -> D DRAM (D2H, by the D owner)
```

This saves a device-to-device copy and a slot on P per round. Direct rounds
are opt-in (`MC_STORE_DEVICE_RELAY_DIRECT=1`). The owner checks that every
range lies in a device buffer of the requester it reaches over the device
link (`DeviceRelay::Peer::direct_ranges`, read from the segment descriptors
like the device ranges, looked up afresh once on a miss). When it cannot
open them it answers `direct_failed` without moving anything, which is not
a rejection: P runs the round through its slot, and sends its rounds for
that owner through a slot until what it knows of the owner expires (30 s).

Every reply names the owner's segments as the master knows them (its local
hostname). P sends a direct request only to an owner whose name it has, so
its first round to a new owner goes through a slot.

A direct round is fenced like any other when its reply is lost. If the owner
cannot be fenced, the operation does not end: P's buffer may still be read
or written by the owner, and there is no slot of P's to retire instead (a
get that failed here and whose buffer was reused could be overwritten by a
late write). So P fences again, with backoff (100 ms doubling to 5 s),
until the owner confirms the request is over (the operation then goes on as
after any refusal: fallback, or the strict-mode failure), or the master no
longer counts the owner (no segment of its name mounted, as once its
client's TTL expired), or P's relay stops. Only then does the operation
fail.

### Rounds in flight

An operation is cut into rounds of one slot each, up front. With
`MC_STORE_DEVICE_RELAY_ROUNDS_IN_FLIGHT` above 1 (opt-in; the default is 1),
that many rounds of one operation run at once on the relay's workers, each
in a slot of its own (direct rounds need none on P). Workers take a round of
the oldest operation that may start one, else the next operation. On the
target system several rounds at once gave no steady-state gain (5.6 MiB
objects: 150/127 GB/s put/get with 4 against 147/125 with 1; a 64 MiB put
208 GB/s with 4 against 229 with 1), hence the default.

- The operation ends only once none of its rounds is running: it completes,
  falls back to the Transfer Engine, or fails in strict mode then, never
  while a round could still touch its memory. After a round that did not
  succeed, no other round of it starts; the outcome is the worst of its
  rounds'.
- Each round keeps its own request sequence, so a lost reply is fenced (or
  its slot retired) per round as before.
- Transfers of one operation that write the same bytes (the owner's host
  memory for a `put`, local memory for a `get`) run their rounds one at a
  time, in order, so the last write wins as it would on the Transfer Engine.
- The second shutdown line reports the rounds run, the most of one
  operation at once, and the direct and slot rounds.

### Strict relay

Without more, what the relay does not take goes to the Transfer Engine:
a peer without a relay service, a peer that failed recently, device memory
with `DEVICE_SOURCE=0`, a transfer below `MC_STORE_DEVICE_RELAY_MIN_BYTES`,
and a relayed transfer the relay gave up on (its fallback). For host memory
of another host that means the network, under `protocol="hip"` through the
`tcp` transport.

`MC_STORE_DEVICE_RELAY_STRICT=1` closes that door: host memory of another
host goes through the relay or the transfer fails with
`UNAVAILABLE_IN_CURRENT_MODE` (-1011). The relay decides per transfer
(`DeviceRelay::route`):

| Target | Route |
|---|---|
| This client's own segment | unchanged (`LOCAL_MEMCPY`, or the engine) |
| Device memory of a peer (a device segment) | the Transfer Engine (`hip`, UALink) |
| A peer on the same host, without `SAME_HOST` | the Transfer Engine (loopback) |
| Host memory of another host | the relay, or refused |

A refused part fails its whole batch before any of it moves. Refusals are
counted by reason (`DeviceRelayStats::refused`: relay stopped, no peer relay,
peer suspended, device source, relay failed, other) and logged at most once
per reason every 10 s; the shutdown line gives the total. Strictness holds
even when the relay cannot start (no `hip` transport, no staging memory, a
bad setting): the client then keeps an unstarted relay that only refuses.
`MC_STORE_DEVICE_RELAY_MIN_BYTES` does not apply in strict mode.

### Device segments (D HBM owner)

`MC_STORE_SEGMENT_DEVICE=<ordinal>` on a client with `protocol="hip"` puts its
global segment in device memory of that GPU instead of host memory. The
memory comes from the `hip` transport's allocator
(`HipTransport::allocatePinnedLocalMemory`), which uses a fabric-exportable
VMM allocation when the device supports fabric handles (and
`MC_HIP_ALLOC_FABRIC` is not `0`), plain `hipMalloc` otherwise. Registration
publishes the fabric handle, so the other tray's GPUs open the segment over
UALink. Setup fails, rather than falling back to host memory, when the value
is not an ordinal, the protocol is not `hip`, or the device cannot provide
the memory. A device segment is never page-locked.

Since a segment's name is its client's `local_hostname`, a D tray that lends
both DRAM and HBM runs them as separate clients (separate processes, or
separate `local_hostname`s), so that workers can order them.

(batches)=
### Batches

`TransferSubmitter::submit_batch` used to send a whole batch one way: all
local, or all through the relay, or else all through the Transfer Engine. A
tiered batch (own DRAM, D DRAM and D HBM in one `batch_get_into`) would then
go to the Transfer Engine as a whole, which with `protocol="hip"` cannot
reach a remote host segment. The batch is now cut by path: in-process
replicas are copied locally, relay-eligible ones go through the relay, the
rest through the Transfer Engine; the batch completes once all parts have,
with the first error any part reports. A batch on a single path is
submitted as before.

A cut batch is not atomic. When a part fails, or cannot be submitted, the
parts already running are waited for before the batch reports the failure,
so none of them still reads or writes the caller's memory; what they moved
stays moved (partially filled get buffers, partially written put
replicas). The caller sees the failure: a failed put is revoked as any other,
and the buffers of a failed get hold no defined content. A cut batch reports
its parts' strategy when they agree, else `TRANSFER_ENGINE`. Its replicas
are routed once, when the batch is cut.

### Local copies under HIP

A replica in the worker's own segment is copied in-process (`LOCAL_MEMCPY`)
when `MC_STORE_MEMCPY` allows it. Unset, that used to be the case only for a
TCP-only engine; now it is also the case when the engine has the `hip`
transport, where the in-process copy is a copy on the GPU's copy engines,
the shortest path there is. `MC_STORE_MEMCPY=0` restores the previous
behaviour. The local copy pool keeps one worker by default, so that copy
tasks run in the order they were submitted; `MC_STORE_MEMCPY_WORKERS=2` lets
a `put` and a `get` of one worker overlap on the DMA engines, for callers
that do not rely on that order.

The copies run on a non-blocking stream of the copying thread, which does
not wait for unrelated work on the null stream. Before a copy, that stream
waits for what the device's null stream has queued so far (an event
recorded there), so a buffer a kernel filled on the default stream is
copied only once the kernel is done, as with `hipMemcpy`. The streams and
events of a thread are destroyed when it exits.

### Copies finish before their memory moves on

`hipMemcpy` can return before a device-to-device copy has finished, and
before the DMA of a copy from pageable host memory has. With four
concurrent HBM clients across trays this silently corrupted relayed reads
(fixed for the relay's staging copies in 9db615f1). The rule on every path
here: a slot or buffer is handed off, reused or reported done only after its
copy has finished.

| Path | How the copy is waited for |
|---|---|
| `AcceleratorDevice::Copy` (HIP) | on its per-thread non-blocking stream, after an event wait on the null stream's work so far, then `hipStreamSynchronize` of that stream, also after a failed enqueue; the `hipMemcpy` paths (`MC_HIP_COPY_SYNC=1`, no stream or event) synchronize the null stream (9db615f1) |
| Relay staging (both sides, host or device memory) | HIP batches use a per-thread non-blocking stream with an explicit producer-event wait, retain `hipMemcpyBatchAsync`, and synchronize before returning. Builds without that API keep `copyIn`/`copyOut` through `Copy`. |
| `LOCAL_MEMCPY` (`CopyAsync`) | the task waits for every device it enqueued on (`SynchronizeCopies`) before it completes, also after a failed copy or an exception; a stream counts as pending from before its enqueue |
| Tiered batch split | completes after every part has completed; a part that cannot be submitted waits for the parts already running |
| Relay operations with rounds in flight | complete, fall back or fail after every round has ended |
| Device segments (Transfer Engine, `hip`) | slices complete on a `hipEvent` recorded after the copies (`HipTransport`, unchanged) |

For HIP relay batches, stream creation or event ordering failure returns an
error before copying. A batch-copy failure is reported without a synchronous
per-piece fallback. One-hop copies also report an attempted copy's failure,
while an unavailable one-hop mapping retains the existing two-hop route.

If HIP stream synchronization reports an error, the relay keeps the current
call, worker, staging slot and serving request active while checking the same
stream again. Retries wait with a delay capped at 100 ms. Only a successful
synchronization confirms completion, after which the call reports failure.
If HIP never confirms completion, the operation remains held for external
fault handling. This local-copy rule does not extend the transport's existing
remote-mapping or retired-slot teardown lifetime guarantees.

The producer event covers previously submitted null-stream work. Producers on
other non-blocking streams must satisfy the existing caller-side fence contract
before submission, as ATOM does with `producer_fenced=1`.

`memcpy_worker_test` shows the `LOCAL_MEMCPY` rule on the CPU with an
accelerator whose copies only happen when waited for (the exception case
completed with its copies still pending before the fix);
`DeviceRelayTest.SlotMovesOnOnlyAfterItsCopy` holds relay copies as if
still running and checks that nothing moves on meanwhile.

### Test mode without an accelerator (tests only)

To run the relay without an accelerator, for tests only:

| Variable | Meaning |
|---|---|
| `MC_STORE_DEVICE_RELAY_HOST_STAGING=<n>` | Stage in host memory on `n` simulated devices; the middle hop takes whatever transport the engine has (`tcp`) |
| `MC_STORE_DEVICE_RELAY_SIM_DEVICE=<id>` | Every buffer of the process counts as device memory of device `id`, to run the device-memory path; registered buffers count as ones a peer may open, to run direct rounds |
| `MC_STORE_DEVICE_RELAY_PEERS=<endpoint or host>=<host>:<port>,...` | Relay endpoints of peers, since a host buffer names no relay in the segment descriptors. Keyed by the transfer engine endpoint replicas carry (with `P2PHANDSHAKE` its port is not the `local_hostname` port), or by host |

`MC_STORE_DEVICE_RELAY_PORT=<port>` fixes the port of the relay service, in
or out of the test mode. The test mode is not a transport: the bytes cross
TCP loopback.

## Default Changes

For other users of this branch:

- HIP builds with the `hip` transport installed and `MC_STORE_MEMCPY` unset:
  own-segment transfers take the in-process copy instead of the Transfer
  Engine. The local copy pool keeps one worker.
- HIP copies run on per-thread non-blocking streams, ordered after the
  work already queued on the device's null stream; `MC_HIP_COPY_SYNC=1`
  keeps the blocking `hipMemcpy`.
- Device relay users: a device buffer stages on its own GPU. Rounds in
  flight and direct rounds are opt-in (both off by default). The relay's
  request and response messages gained fields: run one version on all
  clients.
- A batch cut over several paths reports `TRANSFER_ENGINE` as its strategy
  when its parts differ.
- The shutdown line says `(<n> from device memory)` where it said
  `(<n> from device buffers)`.

## Deployment (a P tray and a D tray)

Master:

```bash
mooncake_master --strict_preferred_segments --port=50051 ...
```

D tray, DRAM owner (one process; more if one per NUMA node is wanted):

```bash
MC_STORE_DEVICE_RELAY_SIZE_MB=512      # staging per D GPU
MC_STORE_DEVICE_RELAY_SLOT_MB=16
MC_STORE_DEVICE_RELAY_STRICT=1
# MC_STORE_DEVICE_RELAY_DEVICES unset: stage on every D GPU, taken in turn
```

```python
store.setup("<d-host>:<port>", "P2PHANDSHAKE", dram_bytes, 0, "hip", "", master)
```

Its DRAM segment is page-locked (`hipHostRegister`, aef2902f): the owner's
slot↔DRAM copies run at a few GB/s from pageable memory. With the relay on
and `MC_STORE_PIN_MEMORY_MAX_BYTES` unset, `protocol="hip"` segments are
pinned without a limit; an explicit value bounds it, `0` turns it off. The
same holds for a worker's own segment.

D tray, HBM owner (one process per lending GPU, own port each):

```bash
MC_STORE_SEGMENT_DEVICE=<gpu>          # no relay variables needed, not pinned
```

```python
store.setup("<d-host>:<port_gpu>", "P2PHANDSHAKE", hbm_slice_bytes, 0, "hip", "", master)
```

P tray, each prefill worker:

```bash
# MC_STORE_MEMCPY unset: under hip the own segment is copied in-process
MC_STORE_MEMCPY_WORKERS=2              # optional: a put and a get overlap
MC_STORE_DEVICE_RELAY_SIZE_MB=256
MC_STORE_DEVICE_RELAY_SLOT_MB=16
MC_STORE_DEVICE_RELAY_DEVICES=<this worker's GPU>
MC_STORE_DEVICE_RELAY_STRICT=1
# DEVICE_SOURCE is on by default: a KV cache in HBM is relayed as is.
# MC_STORE_DEVICE_RELAY_DIRECT=1 (opt-in) sends a registered KV cache
# straight to D's slots; ROUNDS_IN_FLIGHT stays 1
```

```python
config = ReplicateConfig()
config.replica_num = 1
config.preferred_segments = [d_hbm_i, own, d_dram]   # see the order below
store.batch_put_from(keys, ptrs, sizes, config)
```

The relay needs the `hip` transport on both sides, fabric sharing in the
build (`MC_HIP_HAS_FABRIC_HANDLE`) and both trays in one fabric domain.

### Recommended order

With the figures above, per worker on GPU *i*:

1. **D HBM, a slice on D's GPU *i***: one UALink hop at ~1 TB/s, about 16x
   either DRAM tier. Pairing P GPU *i* with D GPU *i* spreads the load over
   all of D's links.
2. **The worker's own DRAM**: 56–60 GB/s, and it costs D nothing.
3. **D DRAM through the relay**: ~50 GB/s at best, and it uses D's DMA
   engines, staging slots and UALink.

Strict placement is first fit without migration: the first tier holds what
was spilled first until eviction frees it. If D's decode is sensitive to its
HBM capacity or bandwidth, or the UALink is busy with the P→D KV handoff at
the same time, swap the first two (`[own, d_hbm_i, d_dram]`); the order is
only the list each worker passes.

## Failure Behaviour

- A named segment that is not mounted is passed over (see above), so P may
  start before D's owners, and a D restart does not fail P's puts while P's
  own segment has room.
- A relayed transfer the relay gives up on is redone on the Transfer Engine
  after the owner is fenced and none of its rounds is running, as before;
  device memory changes nothing there. With `MC_STORE_DEVICE_RELAY_STRICT=1`
  it fails instead (`UNAVAILABLE_IN_CURRENT_MODE`), and so does every
  transfer to host memory of another host the relay cannot take. Either way
  the peer is left alone for 30 s after a failure (in strict mode: refused
  for 30 s).
- A requester caches what it knows of a peer for 30 s: a device segment
  mounted by a peer later than that is relayed to (and refused, falling back)
  until the entry expires. D's owners should mount before P's traffic starts.
- An owner that cannot open a direct request's buffers costs that round a
  second request through the slot; P then uses its slot for that owner for
  30 s.
- A direct request whose reply is lost keeps its operation waiting until
  the owner is fenced, or the master no longer counts the owner, or P's
  relay stops (see [Direct rounds](#direct-rounds)).

## Tests

CPU (a container from a ROCm image, without GPU devices):

- `device_relay_test`: device memory (relayed by default, not with
  `device_source` off, mixed host/device pieces, slot on the buffer's
  device, busy device falls back to the turn), a slot moves on only after
  its copy, rounds of one operation at once (they meet at the owner, bytes
  and guards right, a limit of one keeps them serial, transfers writing the
  same bytes keep their order), direct rounds (opt-in; the first round to
  an owner through a slot, then no copy and no slot at the requester; an
  owner that cannot open the buffer, an unregistered buffer and `direct`
  off take the slot; a lost reply waits until the owner is fenced, or fails
  once the master no longer counts the owner), declines that need no peer
  lookup, a cut batch routed once, reporting `TRANSFER_ENGINE`, and waiting
  for its parts when a later one cannot be submitted, host staging with
  peers from the
  options, simulated devices, strict routes and refusals (relay gave up, no
  peer relay, suspended peer, stopped relay, device source; device memory of
  peers still direct; non-strict unchanged), configuration parsing, tiered
  batches (own + relay + device segment in one batch; a device-segment
  replica alone goes to the Transfer Engine; a refused part fails the batch
  before anything moves).
- `memcpy_worker_test`: the worker count (one unless set) and submission
  order, the in-process copy default, and that the local copy path waits
  for its device copies before completing, after success, a failed copy and
  an exception.
- `copy_streams_test`: the per-thread copy streams with a recording runtime:
  one stream and event per device, every copy ordered after the null
  stream, queued copies of a task ordered once, a stream that cannot be
  ordered not used, streams and events destroyed when their thread exits
  and left alone once the runtime is gone.
- `hip_relay_batch_copy_test` uses a fake HIP runtime to check stream and event
  flags, event ordering, batching limits, partial enqueue recovery, deferred
  payload completion, retention during repeated synchronization errors and
  thread cleanup. It needs HIP headers with batch-copy support, but no GPU.
- `replica_allocator_test` also checks that the master's setting overrides
  `MC_MASTER_STRICT_PREFERRED_SEGMENTS`.
- `device_segment_test`: configuration, and a device that does not exist.
- `replica_allocator_test`: strict order, spill, segments not mounted (owner
  not up yet, coming up, going away), excluded and unknown names, the
  single-segment shortcut, non-strict unchanged.
- `mooncake-store/tests/device_relay_cpu_check.py`: master + D owner + a
  peer whose relay is unreachable + a P worker per mode (host buffers;
  device memory, direct; device memory through a slot; device memory with
  `DEVICE_SOURCE=0`; strict), all over TCP loopback: placement order,
  read-back (single and mixed batch), relay counters, rounds at once,
  direct and slot rounds, fallback or refusal.

Not run without a GPU: the HIP copies of the device-memory path, device
segment allocation and fabric export, the UALink hop, direct rounds over the
fabric, the HIP defaults of the local copy path, and the HIP transport tests
(`hip_transport_test`, `hip_stream_pool_test`, the device cases of
`hip_fabric_test`).

## Not Done

- The requester running the fabric hop itself (pull instead of the owner's
  push), which needs a stage/commit RPC with a slot lease and timeout.
- Choosing the owner's staging device by the NUMA node of the host memory it
  copies, and caching pointer attributes for the per-operation device
  lookups.
- Promotion or demotion between tiers.
