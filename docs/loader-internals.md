# InstantTensor Loader Internals

This document describes the tensor pipeline in the current source. Python
resolves configuration, validates safetensors metadata, negotiates resources
and selections, and owns the communication contexts. C++ owns pool allocations,
storage reads, GPU operations, scheduling and completion tracking.

## Tasks and selection

All ranks have identical file layouts and metadata. During preparation,
Python negotiates the transfer backend and policy, checks that all ranks have the same
tensor count, then gathers their selection masks. Masks can differ across
ranks. Each tensor gets a sorted list of target ranks. All ranks plan the same
IO tasks in file-offset order before sizing the pools or assigning work.

A task can fuse adjacent tensors in one file with identical nonempty target
lists. Each member must start at a multiple of 16 bytes relative to the
task's start, so all device views stay aligned without inserting padding.
The first pass accumulates small tensors until the task reaches `chunk_size`.
A second pass joins short remainders to the preceding task when possible,
otherwise to the next one. A neighbor may be a large tensor. Two tasks that
both reach `chunk_size` stay separate.

The fusion limit is `max(largest selected tensor, 3 * chunk_size)` bytes.
Each join must also fit the staging pool with page padding and leave room
in the device pool for all reserved regions and one shared alignment unit.
Explicit pool sizes constrain the plan in place of the default budgets.
Pool sizing counts each selected task once.

Immediately before constructing the native loader, Python checks the page
size, resolved pool sizes, aligned maximum IO task size, IO configuration,
transfer backend, transfer policy and a SHA-256 digest of the tensor file ranges
and task member counts.
With `load_now=False`, this final check runs on context entry.

The internal `distributed_metadata_read` flag defaults to `False`: each rank
reads all metadata in a local thread pool. Enabling it partitions files across
ranks and gathers their metadata.
Read errors are reported to every rank before gathering. `keys()` and
`offset_keys()` enumerate all tensors, independently of the local selection.

The resource budget includes `max_local_world_size`, the largest number of group
members sharing a host or cgroup. Default AIO/URING/CUFILE/FGDS IO depths use
this divisor instead of the global group size.

Rank zero owns the tensor task pool and answers all tensor claims. It
compares two greedy preassignment strategies. The first
considers tasks by descending size. The second sorts by ascending target-rank
count, then descending size. Each assigns the task to its least-loaded target
rank by assigned bytes, breaking load ties by rank ID. The plan with the lower
maximum rank load wins, with the first strategy winning ties. Debug output
reports the selected strategy and both maximum loads.

After selecting a preassignment plan, the task pool groups tasks by exact size
and identical target-rank lists. Within each group, files are ordered by
descending task count and ranks by descending assigned count, breaking ties
by file/rank ID. File blocks are distributed round-robin across these ranks,
removing a rank once its original quota is filled. The cursor continues across
files. This preserves every rank's assigned bytes and per-group task count.

Each rank first consumes its own preassigned list, skipping stolen tasks.
The task pool indexes unclaimed tasks by their position in the global
order. A reverse index from task ID to map iterator lets a claim remove
the task immediately. Each rank resumes stealing at its own numeric position
using `lower_bound`, even if another rank has claimed the next task. Tasks
ineligible for the requester remain available to other ranks.

The task pool interleaves each preassigned list separately and the global
order once, before filtering by requesting rank. Within each descending
power-of-two size bucket `[2^k, 2^(k+1))`, a file with n tasks contributes
them at relative positions `(i + 0.5) / n` for zero-based i. File index breaks
ties. Zero-byte tasks have their own bucket. Each file retains descending
size order and task-ID order for ties.

Each IO thread reports its free staging bytes in the claim request. The
task pool computes the batch budget once per request as
`min(free staging bytes, max(remaining preassigned bytes / 8, 128 MiB))`.
Remaining bytes count unclaimed task payloads on the original owner's
list. A steal reduces that owner's remaining load. Once the list is exhausted,
or when preassignment is disabled, the limit is 128 MiB.

The task pool charges the page-aligned staging footprint of each task
against the budget, including one page for an empty task.
If eligible work remains, the first task is always granted, even with a
zero budget. The batch stops before the next task that would exceed the
budget, preserving the scheduling order. An empty response signals exhaustion.

Each rank has at most one outstanding claim. IO requests the next batch
as soon as it allocates the last task in the current batch, then dequeues
the reply when it needs another task. It reserves staging in claim order
only when it can submit the first chunk. If the next task cannot fit in
a contiguous range, IO keeps submitting chunks for tasks that already
have staging. Empty tasks skip the read and complete on allocation.

For comparisons, `INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY=SIZE` disables
preassignment and uses descending size buckets for eligible tasks.
`TARGET_COUNT` prioritizes ascending target count, then descending size buckets.
Both modes start directly in the shared task map. File rotation in `TARGET_COUNT`
also keeps different target counts separate. Both preserve global claim
exclusivity. Unset or empty uses normal preassignment. Rank zero reads the mode
when constructing the task pool and reports it in debug output.
Preassignment-exhaustion messages apply only to normal preassignment.

`INSTANTTENSOR_EXP_DISABLE_FILE_INTERLEAVE=1` skips both post-assignment owner
redistribution and file rotation in all task lists. Tasks then retain strict size
ordering within each section and target-count priority where applicable.
No file interleaving is performed before or during preassignment.

At the Python/C++ boundary, each `IOTask` carries a file range, target ranks
and the sizes of any fused members. The native scheduler, control messages
and trace events use the task index in their `tensor_id` fields. User delivery
and release use the original tensor IDs.
Control messages use named fields internally. Each TCP record starts with
nine native-endian int64 values, as defined in `pipeline/control.hpp`.
A claim request carries its byte budget. A response sets `tensor_id` to
`-1` and carries the batch count in the header. All task IDs follow as
consecutive int64 values. A zero count ends the stream of claims for that
rank and has no payload. All ranks must use the same message format.

## Threads and ownership

```mermaid
flowchart LR
    Python -->|next / release / close| Loader
    IO -->|claim byte budget| Loader
    Loader -->|batch of task IDs| IO
    IO -->|whole task read| CUDA[CUDA manager]
    CUDA -->|copy job| H2D[H2D / D2D worker]
    IO -->|host registration request| H2D
    H2D -->|staging release| IO
    H2D -->|GPU completion| CUDA
    CUDA -->|send / receive or put / wait| NCCL[NCCL worker]
    NCCL -->|GPU completion| CUDA
    CUDA -->|ready tensor| Python
    CUDA <-->|control records| Loader
    Loader <-->|queues| TCP[TCP control worker]
```

The native loader constructor opens files, starts the TCP worker, initializes
buffers and then starts the pipeline workers. This order lets TCP handle
peer failures during synchronous window registration. Single-rank loading
skips socket setup and the TCP and P2P workers.

Rank zero handles tensor claims and coordinates global completion. Only
two-sided transfers use the last rank in the group (`world_size - 1`) to
assign message sequence numbers (MSNs).
The IO thread alone owns the staging allocator and backend submit/poll calls.
The CUDA manager owns the final-device allocator and tensor forwarding state.
Two additional native workers isolate copy and NCCL submission, which can block
inside the runtime even though their APIs submit asynchronous work.

| Worker loop | Responsibility |
| --- | --- |
| `run_tcp` | Exchange control records with peers on nonblocking sockets |
| `run_coordinator` | Claims, control-message routing, MSN allocation and distributed completion |
| `run_storage_io` | Storage reads and staging allocation/reclamation |
| `run_device_manager` | Final-device allocation, user delivery and forwarding dependencies |
| `run_staging_to_device_copy` | Host staging registration and local H2D or D2D copies |
| `run_p2p_transfer` | NCCL send/receive or put/wait between ranks |

Channels name their producer, consumer and payload, such as
`staging_released_io_buffers` and
`transfer_completion_queue`. `user_ready_tensors` delivers
completed tensors to Python.

### TCP control connections

Python exchanges candidate IPs, host boot IDs and a shared 64-bit magic
generated by group rank 0. The magic also identifies the distributed trace
session. An all-reduce finds the maximum record length and
`all_gather_into_tensor` exchanges the records.

All ranks select one IP per rank in the same address family. Ranks on the
same host may share an IP. Different hosts must use distinct addresses.
If each rank has one eligible IP, the loader uses those addresses directly.

Otherwise, each rank queries Linux Netlink for TCP routes to the distinct
peer IPs in address families available on every rank. Both the route lookup
and the outgoing TCP connection leave source IP selection to Linux.

Local routes score 130 and apply only within a host. Direct links score
129. Routes through a gateway score their matched prefix length (1–32 for
IPv4, 1–128 for IPv6). Default routes score 0. For multipath routes and named
nexthops, the loader resolves the path if needed and keeps the original
prefix length if the gateway remains ambiguous.

One `all_reduce(MIN)` computes the lowest incoming score for each destination
and reports the first rank with a lookup failure. An IP is excluded if any
rank reports it as unreachable (-1). Within each family, every rank picks
the highest-scoring IP for each listener, preserving interface order on ties.
All ranks choose the family with the best minimum score, breaking ties by
rank 0's interface order. Open fails if no family can serve the whole group.

The selection process sends no TCP probes. Python binds a nonblocking socket
to the chosen IP on an ephemeral port and calls `listen()` before exchanging
ports with `all_gather_into_tensor`. A peer can connect while this rank is
still opening files or allocating buffers. If listener setup fails, that
rank reports port zero so all ranks close their sockets and fail together.
The address exchange also provides each rank's host boot ID. Python assigns
consecutive node IDs starting at zero in order of first appearance in the
group. For hosts A, B, A, C, the group-local `node_id_by_rank` is
`[0, 1, 0, 2]`. The native loader derives the group size from this vector.
Python passes it with the listener's file descriptor, magic, endpoints and
abort callback to `_C.Loader` in one call. Python retains the socket and closes it
after native close joins the TCP worker, or immediately if construction fails.

The loader filters listener addresses using `NCCL_SOCKET_IFNAME` and supports prefix,
exact (`=`) and exclusion (`^`) filters. `NCCL_SOCKET_FAMILY` can restrict the
addresses to `AF_INET` or `AF_INET6`. Without an interface filter the preference
order is `ib*`, ordinary interfaces, `docker*`, `lo*`, then `virbr*`. Ties follow
the order returned by `psutil.net_if_addrs()`. Automatic selection skips
link-local addresses. Scoped IPv6 link-local addresses are unsupported.
This selection is independent of the NCCL bootstrap ID.

The native TCP thread borrows the listener and owns the peer sockets. It waits in
`epoll` for socket activity and `eventfd` notifications from the coordinator. The
first outgoing control record for a peer starts a nonblocking connection to
that peer's listener. The source IP may differ from the sender's listener
IP. Both ends check the magic and group rank. The sender
queues records in order while connecting and during partial writes. After the
handshake, control traffic uses the socket in one direction only. The reverse
direction opens independently on first use. When tracing is enabled, the TCP
worker records each control header once in the loader's `Recorder`. Assignment
events record the position of each task in its batch. Version 2 traces
include both data endpoints in coordinator events so that two sends of
one task can be distinguished even when the control recipient is the
same MSN manager. The viewer also reads version 1 traces. The trace viewer
matches requests and responses to batches in assignment order per rank,
so every task in a batch shares the same request and response times.
After the worker joins, `take_trace()` exports the records as JSON
arrays alongside the other pipeline events.

Native scheduling loops poll and yield when idle.
Native calls that wait for progress release the GIL. Descriptor queues do not
block a producer on an unconsumed result, so releases and close can keep moving.

## Offline trace archive

A fused task occupies one row under its first tensor's name with a
`(fused ×N)` suffix. Rank zero records the members' original IDs, names and
byte sizes for the detail view. The index includes every member name for
search. The user interval spans the first delivery through the last release
on each rank. Residency counts tasks, and bandwidth counts each operation once.

`python -m instanttensor.trace` reads version 1 or 2 rank logs. Above 32 MiB
of input it partitions events by task ID in a temporary directory. A claim
can span partitions. Each receives the corresponding control records and
starts its local assignment positions at zero. The same join handles both
the small session and each large-session partition.

The version 1 `.ittrace` prefix is 28 bytes, little-endian `<8sIQQ`.
It contains the magic `ITTRACE\0`, format version, absolute offset and
compressed length of the gzip JSON directory at the end of the file.
Each directory entry identifies an independent gzip stream by absolute
offset, compressed length and decoded length. Page and detail entries also
start with the first dense row index. Task IDs can have gaps.

* The JSON task index holds names, IDs, owners, byte sizes and timing
  bounds. Page blocks contain timeline events and control arrows. Detail
  blocks hold IO, GPU and control records for inspection.
* Rank and operation blocks contain little-endian float64 tuples of row
  index, start, stop and event value. Control markers use signed message
  IDs to distinguish TX and RX. Chunk intervals track IO depth separately.
  Host and window registration lanes store the buffer offset in place of
  the row index and the registered byte count in the value field. These
  calls have no tensor owner and are emitted once per session across batches.
  Bandwidth blocks store contributions to fixed 10 ms windows.
* The offline viewer embeds the worker and rendering code. The worker's
  `TraceStore` reads slices of the selected file, decompresses individual
  blocks and caches them with a 48 MiB estimated LRU budget. The index,
  selected rows and visible lane arrays use additional memory. Rank and
  operation filters may scan all matching lane blocks to recompute first
  event times. Canvas draws the visible overview. The paged rows and
  detail dialog use SVG.

## Independent memory pools

MMAP, AIO and io_uring use a page-aligned host staging pool. The IO worker
starts with the cached registered prefix and tracks the largest staging end
offset requested so far. When a nonempty allocation extends past that end,
IO sends the allocation's end offset to the copy worker before submitting
reads. Reusing space within the requested prefix sends no additional message.

The copy worker compares each requested end with the prefix already registered
by `cudaHostRegister`. One 64 MiB registration can cover several requests.
For a request spanning multiple chunks, the worker registers one chunk per
iteration and checks the current copy task between registrations. It waits
for in-flight copies to finish before starting another registration.
Registration failures propagate through the worker error path.

With `INSTANTTENSOR_EXP_HOST_REGISTER_ON_OPEN=1`, the opening thread pins
the full staging range in the same 64 MiB chunks before IO starts. It skips
any cached prefix, so the IO worker never needs to request more pages.

The optional host buffer cache preserves the registered prefix across opens.
Reusing a larger allocation keeps its original registration boundaries.
The staging allocator and claim budget use the current loader's
`IOContext.staging_size`, even when the cached allocation is larger.
Releasing the allocation unregisters only the chunks that succeeded.
CUFILE and FGDS use GPU staging memory and skip host registration.

The final GPU pool consists of b0, b1, an additional b2 for `NETWORK_FIRST`,
and shared capacity. Each reserved region
fits the largest selected task, rounded up to 16 bytes. Best-fit allocation
splits free ranges and coalesces adjacent releases. Shared space may supplement
any phase. A phase never borrows another phase's reserved capacity.
The aligned value is named `aligned_max_io_task_size` in Python and C++.
`IOContext.staging_size` describes only the staging pool.

Let M be the largest selected task size and Q the byte-weighted 90th-percentile
size. Q is the first size in ascending order whose cumulative bytes reach 90%
of the total. The default staging target is
`max(staging_minimum, min(max(Q, chunk_size) * io_depth, per_rank_cap))`,
rounded up to a page. The per-rank cap is `40 GiB // max_local_world_size`
rounded down to a page. The largest page-aligned task interval determines
the minimum, which can exceed this cap. Explicit sizes can also exceed the
cap. The negotiated staging budget remains a hard limit in both cases.

For nonempty payloads, the reserved capacity is
`R = phase_count * align_up(M, 16)`. The default final device pool size is
`R + min(512 MiB, device_budget - R)`, rounded down to alignment.

For host staging, budgets are negotiated available host and device memory.
CUFILE/FGDS give each pool half the available device budget. The negotiated
`max_free_mem_usage` fraction is already applied and is not applied again.
Defaults respect budgets; explicit sizes are honored and checked for feasibility.
Staging capacity is a positive multiple of the page size; each reserved device
region and shared capacity is a positive multiple of the tensor alignment.
Defaults round budgets down to complete alignment units. Explicit sizes must
satisfy these constraints. Empty payloads default to one staging page and
`phase_count + 1` device alignment units. Allocation rounds each request up to at least one
alignment unit, so every free range starts and ends at an aligned offset.
Empty tasks keep zero read and transfer sizes.

## Storage IO and copies

Each nonempty task receives the full interval from `align_down(file_offset, page_size)`
to `align_up(file_offset + task_bytes, page_size)` in staging. IO splits this
extent into reads of `chunk_size` bytes. A final remainder strictly smaller
than half a chunk joins the preceding read if the result fits within 1 GiB.

Each `Chunk` stores two lengths. `aligned_size` is the page-aligned read
extent. `logical_size` is that
extent clipped at EOF. Both start at the same page-aligned file offset.
AIO, io_uring and FGDS request the aligned extent. MMAP and cuFile use
the logical length. All backends require only `logical_size` bytes to
complete the read.

`io_depth` bounds occupied native read slots, independent of device pool size.
Each slot holds one `Chunk` with both lengths, file index, file offset,
staging offset and read progress. Submissions and completions use
the same `slot_id` through retries. Reusing a slot after a complete logical
read resets its progress to zero.

The IO thread interleaves chunk submissions for up to 8 IO tasks per rank
(`Loader::max_submitting_io_tasks`). Retries take priority. For each free
slot, IO selects the task with the fewest submitted but unfinished chunks.
Ties favor earlier claims. A new task starts at zero and can join when
there is room and no existing candidate has zero outstanding chunks.

Submitting the last chunk frees the task's place in the submission order.
Its reads still occupy slots until completion, so more than 8 tasks can
have reads in flight when `io_depth` allows it.

The IO thread polls for any completion immediately after each submission
so a series of slow submissions cannot starve completions. AIO tracks its
last-page helper tasks separately because a kernel read can complete before
the helper returns. The io_uring worker owns both queues and polls completions
in batches. Worker backends report completion through their executor result
queue.

For MMAP/CUFILE/FGDS, the worker pool also has exactly `io_depth` threads.
There is no independent concurrency parameter or end-to-end task-depth limit;
staging and final-device pool capacities constrain outstanding tensors.
MMAP and buffered AIO/URING default to `max(min(32, avail_cpus - 4), 1)`;
direct AIO/URING to `max(512 // max_local_world_size, 3)`; CUFILE and FGDS to
`max(32 // max_local_world_size, 1)` and `max(16 // max_local_world_size, 1)`.

AIO/io_uring retries resume at the page containing the first unread byte, safely
rereading that page's prefix. No-progress EOF and negative permanent results
become errors. Temporary completion failures retry the same slot. cuFile's
synchronous worker handles partial reads; FGDS similarly retries aligned tails.

The IO worker retains `aligned_staging_offset` for reads and reclamation.
After the whole task is ready, it adds the task's offset within the first
file page and passes the result as `StagingCopyTask::logical_staging_offset`.

The copy worker starts H2D/D2D at that offset and slices the payload into
operations of at most 16 MiB, with up to two in flight. An H2D slice also
ends at the next host registration boundary, even when both sides are pinned.
The worker reports completion to the CUDA manager and returns
staging memory to IO only after a CUDA event confirms the last copy has
finished reading it.

## Forwarding and transfer backends

### Per-task forwarding

Python reads `INSTANTTENSOR_EXP_TRANSFER_POLICY` during preparation and
checks agreement across ranks before sizing the device pool. The default
is `MEMORY_FIRST`. Both Python and C++ use the native
`reserved_buffer_count(policy)` to size the reserved regions.

The device manager derives each task's route from its actual storage reader,
target ranks and the group-wide node mapping. A rank's local index counts
earlier group ranks on its node. Logical rank is
`local_rank * node_count + node_id`. On a single node this gives the
original group-rank ring.

1. Sort the targets by logical rank and rotate to the reader. The first
   target on each node becomes its receiver. Their order defines the
   inter-node path, skipping nodes without targets.
2. Each node sends to the next node from its last target preceding that
   receiver in the rotated list. The last node has no remote send.
3. `MEMORY_FIRST` keeps these receivers. `NETWORK_FIRST` scans the
   inter-node hops from the reader. On the first mismatched hop where the
   receiving node has a target with the sender's local index, it switches
   to that target and stops. All senders and the node order stay fixed.
4. Each node also forwards locally in cyclic local rank order starting at
   its receiver and stopping before returning to it. Only targets participate.
   A sender with two children issues the remote request first and retains its
   allocation until both sends and local consumption have completed.

The reader starts in b0. Each edge to a smaller logical rank increments
the destination's phase. Every path in `MEMORY_FIRST` is a subsequence of
the rotated target list and wraps at most once. Changing one receiver can
add one wrap inside that node's local ring, so `NETWORK_FIRST` needs at
most three phases. Dependencies increase strictly in (phase, logical rank)
order, preventing circular buffer waits.

### Transfer backend selection

Both backends borrow the caller's NCCL communicator exclusively until close.
The metadata collective initializes the communicator. Transfer negotiation
uses its own all-gather to compare the requested backend and policy and exchange host
RMA support. Ranks explicitly requesting two-sided transfers skip the
capability query and still participate in the all-gather.
By default, the group uses one-sided transfers if all ranks support them
and two-sided transfers otherwise. An explicit one-sided request fails if
any rank lacks support.
Query errors fail preparation on every rank. A single-rank loader skips the
query, TCP setup, inter-rank transfers and window registration.

### Two-sided send and receive

Once the source data is ready, the sender issues a `TRANSFER_REQUEST`.
The receiver reserves its target buffer and sends a `TRANSFER_MSN_REQUEST`
to the last rank in the group. That rank atomically assigns
`(global_msn, source_msn, destination_msn)` and sends both endpoints a
`TRANSFER_MSN_GRANT`.

Sends and receives share one local MSN sequence. The device manager queues
every contiguous run of grants and holds later grants until gaps close. The
P2P worker enqueues up to two operations on one CUDA stream in local MSN
order. It checks events in FIFO order and reports each completion separately.
Only then may the manager release a send reference or deliver the members of a received task.

Each rank follows the same global order restricted to its own transfers, so
ordering dependencies cannot form a cycle. Disjoint endpoint pairs may proceed
concurrently. Both buffers and the source data must be ready before numbering,
and every numbered transfer must run.

### One-sided put and wait

The capability check uses `ncclGetVersion` (minimum 2.29.7) and reads
`hostRmaSupport` with `ncclCommQueryProperties`. The query uses the 2.29.7
properties layout and ABI version even on newer runtimes. An unsupported
configuration leaves the borrowed process group usable.

Each rank allocates its final device pool with `ncclMemAlloc`. By default its P2P
worker registers the pool with
`NCCL_WIN_COLL_SYMMETRIC` while the TCP worker handles control messages.
The windows have equal sizes across ranks. Source and destination offsets can
differ. Open returns without waiting for registration, so claims, storage IO
and local tensor delivery can progress during setup.

NCCL 2.29 registers an internal signal window on first RMA use. Each P2P
worker signals itself and consumes that signal on the put stream, including
on ranks with no transfers. Until the CUDA event confirms completion, the
device manager queues incoming transfer requests and defers `RANK_DONE`.
Registration or warmup failures follow the runtime error path, including
communicator abort. Iteration or close reports the error.

With `INSTANTTENSOR_EXP_WINDOW_REGISTER_ON_OPEN=1`, the opening thread
registers the window and completes the same signal warmup on a temporary
stream before starting the pipeline workers. The TCP worker starts first
so it can still abort the communicator on failure. Setup errors surface
during open.

1. The sender issues `TRANSFER_REQUEST` once its tensor is ready.
2. The receiver reserves a slot and replies with `TRANSFER_READY` and its byte offset.
3. The sender queues each put immediately as READY arrives and assigns a
   sequence number per destination in put submission order. Empty tasks use
   `ncclSignal` in place of `ncclPutSignal`. After CUDA event completion the
   sender releases its forwarding reference and sends `TRANSFER_WRITTEN`
   carrying that sequence number.
4. The receiver buffers out-of-order WRITTEN notifications per source so
   waits follow the sender's put order. After
   `ncclWaitSignal` completes on the GPU, it delivers or forwards the task.

One worker submits both directions on separate streams with two operations
in flight per stream. The current NCCL implementation serializes these
operations on the same communicator. Posting waits before the corresponding
puts complete can block a put needed to break a cycle. The two streams allow
independent progress if a future NCCL implementation supports it. Normal close
deregisters the window after global drain and before freeing the pool.

## Delivery, reclamation and close

Ready tensors arrive through DLPack. With `copy=True`, Python clones each tensor
and waits for the clone to complete before releasing its local reference.
With `copy=False`, Python yields a view and waits for the stream current at
delivery when the iterator advances or the context closes. Callers must
finish reads on other streams by then. Writing to the view can corrupt data
being forwarded to other ranks. The native allocator reclaims storage only
after all members have been released and all downstream sends have completed.
A fused task shares one allocation and one transfer per forwarding edge.

`tensors()` yields tasks in readiness order and their members in file order. Key enumeration uses file-offset order
and includes unselected tensors.

Closing early stops user delivery, releases local references to discarded ready
results, and continues all loading and forwarding. The device manager samples
the close flag once per reclamation pass. Once closing, it discards queued user
releases without looking up tensor IDs that may have already been reclaimed.
Forwarding references still protect the allocation. Each rank reports completion
only after its staging allocations and final-device allocations are empty.
After rank zero announces global completion, each sender queues a `SHUTDOWN`
behind the final record on each of its outgoing streams. It opens no additional
connections. The worker drains outgoing writes and waits for a terminal record
on each accepted stream before exiting. Normal close preserves the borrowed
NCCL backend. Empty-selection ranks still participate in claims and completion.

`Loader::close()` requests a drain and joins the coordinator, then the TCP
worker, then the remaining workers before releasing buffers and closing
files. Joining the TCP worker also waits for an in-progress communicator
abort. The Python binding releases the GIL while waiting so the TCP worker
can invoke the borrowed backend's abort callback. A successful abort
invalidates the RMA window handle.
If abort fails, close reports the error and retains the registered allocation
because the window may still be in use.

Local initialization errors propagate directly to the caller. If buffer
setup fails after TCP starts but before the coordinator starts, the constructor
signals failure to the TCP worker and joins it before releasing buffers.
Peers without an established connection may detect a disconnect or timeout.
The borrowed group may become unusable.

Runtime failures propagate over existing connections. The TCP thread marks the
pipeline failed before attempting to abort the borrowed NCCL backend. It does
not wait for the P2P thread, which could be blocked inside NCCL. The P2P
thread checks for failure before each submission, but abort can still race
with a call. Treat the process group as unusable after a runtime failure.
Accepted storage operations are drained before releasing registered memory.
A socket error or EOF before the terminal record fails the loader. Connection
setup has a 10-second timeout. The tensor claim rank expects all initial
connections within 30 seconds. Silent failures on established streams depend
on OS TCP timeouts. The caller retains ownership of the process group.
