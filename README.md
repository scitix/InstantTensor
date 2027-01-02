# InstantTensor

[![PyPI](https://img.shields.io/pypi/v/instanttensor?logo=pypi&logoColor=white&label=PyPI&color=3775A9)](https://pypi.org/project/instanttensor/) 
[![Downloads](https://img.shields.io/pypi/dm/instanttensor?logo=pypi&logoColor=white&label=PyPI&color=3775A9)](https://pypi.org/project/instanttensor/) 
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

For the latest work on asymmetric loading, see the [feat/asymmetric-loading branch](https://github.com/scitix/InstantTensor/tree/feat/asymmetric-loading).

InstantTensor is an **ultra-fast, distributed Safetensors loader** designed to maximize I/O throughput when moving model weights from Safetensors files to GPU memory.

### Model loading benchmark on inference engines

| Model | GPU | Backend | Load Time (s) | Throughput (GB/s) | Speedup |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 1*H200 | Safetensors   | 57.4  | 1.1 | 1x |
| Qwen3-30B-A3B | 1*H200 | InstantTensor | 1.77 | 35  | <span style="color: green">**32.4x**</span> |
| DeepSeek-R1   | 8*H200 | Safetensors   | 160  | 4.3 | 1x |
| DeepSeek-R1   | 8*H200 | InstantTensor | 15.3 | 45  | <span style="color: green">**10.5x**</span> |

See [Benchmark](./docs/benchmark.md) for full benchmarks.

### Quickstart

```python
from instanttensor import safe_open

tensors = {}
with safe_open("model.safetensors", framework="pt", device=0) as f:
    for name, tensor in f.tensors():
        tensors[name] = tensor
```

By default, yielded tensors own their memory (`copy=True`) and arrive in readiness order.

See [Usage](#usage) for multi-file and distributed usage.

### Used by

- **[vLLM](https://github.com/vllm-project/vllm)**: [Loading Model Weights with InstantTensor](https://docs.vllm.ai/en/latest/models/extensions/instanttensor/)
- **[SGLang](https://github.com/sgl-project/sglang)**: [Model Loading](https://lmsysorg.mintlify.app/docs/advanced_features/model_loading)

## Why InstantTensor?

- **Fast:** Pipeline I/O, GPU transfers, and prefetching.
- **Distributed:** Coordinate reads across GPUs with NCCL.
- **Selective:** Load only the tensors you need.
- **Asymmetric [upcoming]:** With model parallelism, each GPU loads a distinct tensor set to avoid redundant I/O.
- **Flexible:** Support Direct I/O, Buffered I/O, MMAP, and GPUDirect Storage.
- **Memory-aware:** Reuse independently sized staging and GPU pools.

## When to Use InstantTensor

- Loading large checkpoints from fast storage.
- Cold starts or model switching with limited host-memory cache.
- Multi-GPU loading from shared checkpoints.
- Loading only part of a checkpoint, such as MTP weights.
- Repeated loading from the page cache or tmpfs.
- Fast CPU loading [upcoming]

Performance depends on your hardware and workload; benchmark before choosing.

## Installation

### Requirements

- GPU platforms: CUDA, ROCm
- Framework: PyTorch
- `URING`/`URING_BUFFERED`: Linux kernel 5.6 or newer; 5.15 or newer is recommended
- `FGDS`: the [fgds](https://github.com/Storage-and-OS-for-AI/fgds) kernel module and `libfgds.so` must be installed (available in the process via `LD_PRELOAD` or on the `LD_LIBRARY_PATH`)


### Method 1: Install from pip
  ```bash
  pip install instanttensor
  ```

### Method 2: Build from source
  ```bash
  git clone https://github.com/scitix/InstantTensor.git
  cd InstantTensor
  ./checkout_submodules.sh
  pip install .
  # For a debug build, set "DEBUG=1" before "pip"
  ```

## Usage

### Distributed loading

InstantTensor can use a `torch.distributed` NCCL process group to coordinate loading and achieve higher throughput compared to running `safe_open` independently on each GPU.

Loading exclusively borrows that group's NCCL communicator until the context
closes. Do not run other communication on the group during loading. Normal close
preserves the group. If initialization fails on one rank, peers may already
be loading and can abort the group. An aborted group cannot be reused.

Control messages use TCP connections opened on demand, one per active
direction. Allow connections on ephemeral ports between workers. With one
eligible IP per rank, the loader uses those addresses directly. Otherwise,
each rank checks Linux routes by destination IP and the group picks addresses
reachable from every rank. `NCCL_SOCKET_IFNAME` and `NCCL_SOCKET_FAMILY` filter
the control channel's listener addresses. Linux selects the source IP for
each outgoing connection.

By default, transfers use one-sided writes when every rank has NCCL 2.29.7
or newer with host RMA support. Otherwise, they use two-sided send/receive.
To require a specific mode, import `TransferBackend` from `instanttensor` and
set `transfer_backend` to `TransferBackend.NCCL_ONE_SIDED` or
`TransferBackend.NCCL_TWO_SIDED` on every rank.

Two-sided transfers use `ncclCommSplit` to create a second communicator
with the same rank order. Each communicator uses its own CUDA stream.
The two streams share a limit of eight in-flight transfers per rank.
The MSN manager chooses a communicator for each transfer and includes
its index in the grant to both endpoints. If any rank lacks `ncclCommSplit`,
`ncclCommDestroy` or `ncclCommAbort`, all ranks use the borrowed communicator
alone and retain the same in-flight limit.

One-sided transfers allow two operations in flight on each of the put and
wait streams. By default, they register a symmetric window in the background.
Registration failures surface during iteration or close, or during open if
synchronous registration is enabled. The loader attempts to abort the borrowed
process group on failure. The storage `backend` is independent of the transfer backend.

Passing all files in a single `safe_open` call lets the backend plan reads across files and typically provides higher throughput than loading each file separately. This applies to both single-GPU and distributed loading.

```python
import torch
import torch.distributed as dist
from instanttensor import safe_open

dist.init_process_group(backend="nccl")
process_group = dist.GroupMember.WORLD

files = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
tensors = {}
with safe_open(files, framework="pt", device=torch.cuda.current_device(), process_group=process_group) as f:
    for name, tensor in f.tensors():
        tensors[name] = tensor
```

> **NOTE:** You can also load weights using a subgroup created via `dist.new_group`, which allows multiple subgroups to load weights independently. For example, if you have TP=8 and PP=2 (i.e., two TP groups), you can create two subgroups and load weights independently on each TP group. In cross-node (multi-machine) scenarios, loading using per-node subgroups can sometimes be faster than loading on the world group. However, for most cases, the world group is a good default choice.

### Selective loading

Use `tensor_filter` to skip tensor payloads before I/O. Buffer sizing and
`total_tensor_size` include only selected tensors; `keys()` and `offset_keys()`
always list all tensors. Reads may include neighboring bytes required for page alignment.

```python
with safe_open(files, framework="pt", device=0,
               tensor_filter=["model.embed_tokens.weight", "model.layers.0.*"]) as f:
    for name, tensor in f.tensors():
        tensors[name] = tensor
```

Each rank may select different tensors from the same files. A tensor is read
from storage once and forwarded only to ranks that need it. All other loading
settings and file metadata must agree across the group.
Use `tensor_name_match_mode` to choose how all entries in the list are interpreted:

| Mode | Example | Matching |
|---|---|---|
| `"glob"` (default) | `"model.layers.*.weight"` | Shell-style wildcards (`*`, `?`, `[abc]`); dots are literal. |
| `"exact"` | `"model.layers.0.weight"` | Literal full names, including any wildcard or regex characters. |
| `"regex"` | `r"model\.layers\.\d+\.weight"` | Full-match regular expressions (`re.fullmatch`). |

Matching is case-sensitive by default and selects a tensor if any pattern matches its
whole name; the mode is never inferred from checkpoint contents. In glob mode,
`*` can span dots, and names containing wildcard characters need escaping or
`tensor_name_match_mode="exact"`. `None` selects all tensors and `[]` selects none.
`tensors()` yields in readiness order; `keys()` retains static file-offset order.

### Buffered I/O

For regular disk files, InstantTensor defaults to Direct I/O to prioritize cold
load performance. This is usually the right choice when a model is loaded once
for a long-running workload.

If the same model is loaded repeatedly within a short period, Buffered I/O can
be faster because later reads may benefit from the page cache. Enable it with
the `backend=BackendPolicy.BUFFERED` argument to `safe_open`, or, when
`backend=None`, by setting the `INSTANTTENSOR_BACKEND=BUFFERED` environment
variable.

### Tensor ownership and early exit

With `copy=True` (default), tensors own their memory and remain valid after the
`with` block. With `copy=False`, consume each view before requesting the next
tensor or leaving the block. Clone the view if you need to keep it.

**Treat `copy=False` views as read-only.** Writing to a view while the loader
forwards it can cause other ranks to receive incorrect data. The loader waits
for reads on the CUDA stream current at delivery. Finish reads on any other
streams before advancing or exiting.

Exiting early discards unconsumed local results, but continues loading and
forwarding until all ranks finish. Every process-group member must participate,
including ranks with an empty selection.

See `tests/test.py` for a benchmark harness with TP/PP grouping and checksums.

### Backend selection

InstantTensor selects an I/O backend automatically by default. You can provide
one or more backend candidates with the `backend` argument to `safe_open`, or
with the `INSTANTTENSOR_BACKEND` environment variable when `backend=None`.
InstantTensor applies its filesystem policy and uses the first candidate that
passes backend availability checks. These checks do not test reads from the
target files; a subsequent open or read failure does not try another candidate.

Supported backend values are `Backend.AIO`, `Backend.AIO_BUFFERED`,
`Backend.URING`, `Backend.URING_BUFFERED`, `Backend.CUFILE`, `Backend.MMAP`,
and `Backend.FGDS`. The `backend` argument accepts a single `Backend` or a
list of `Backend`/`BackendPolicy` values:

```python
from instanttensor import Backend, BackendPolicy, safe_open

safe_open("model.safetensors", framework="pt", device=0, backend=Backend.URING)
safe_open("model.safetensors", framework="pt", device=0, backend=[Backend.URING, Backend.AIO])
safe_open("model.safetensors", framework="pt", device=0, backend=BackendPolicy.BUFFERED)
```

`BackendPolicy.BUFFERED` expands to `[Backend.URING_BUFFERED, Backend.MMAP]`. This is a
good choice when you want Buffered I/O. `AIO_BUFFERED` remains available when selected
explicitly.

`INSTANTTENSOR_BACKEND` accepts comma-separated backend or policy names:

```bash
INSTANTTENSOR_BACKEND=URING,AIO
INSTANTTENSOR_BACKEND=BUFFERED
```

With a process group, all ranks use the first backend in group rank 0's candidate
order that is allowed and available on every rank. CPU-based defaults use the
smallest per-rank CPU allocation across the group, accounting for shared cgroup
limits, host CPUs, and overlapping CPU affinity.

Backends are used in different file-system and I/O scenarios:

- **In-memory file systems** (available backends: `MMAP`, `URING_BUFFERED`,
  `AIO_BUFFERED`): when model files are
  stored on tmpfs or ramfs, `MMAP` provides the best compatibility and
  performance for this case. The other backends are usually slower for
  in-memory files.
- **Regular file systems**: InstantTensor can use either Direct I/O or Buffered
  I/O.
  - **Direct I/O** (available backends: `AIO`, `URING`, `CUFILE`, `FGDS`) is
    best when a model is loaded once for a long-running
    workload. It avoids page-cache cold-start effects and reduces page-cache
    pollution. When choosing manually, `URING` may be faster on newer platforms.
    `AIO` has the broadest platform compatibility. `CUFILE` requires GPUDirect
    Storage support, and its higher throughput can be offset by cuFile
    initialization overhead. `FGDS` is an alternative GPUDirect Storage
    implementation (see [fgds](https://github.com/Storage-and-OS-for-AI/fgds))
    that requires the `libfgds.so` library and the `fgds` kernel module, and
    typically achieves higher throughput than `CUFILE` without extra
    initialization cost.
  - **Buffered I/O** (available backends: `AIO_BUFFERED`, `URING_BUFFERED`,
    `MMAP`) is best when the same model is
    loaded repeatedly within a short period. Later reads can benefit from the
    page cache, though the first read is usually slower than Direct I/O.
    `URING_BUFFERED` is preferred on platforms with io_uring support;
    `AIO_BUFFERED` provides a more compatible option, while `MMAP` is available
    but usually not preferred.

If no backend is specified, InstantTensor tries `[URING, AIO]` for regular disk
files. For tmpfs/ramfs files, it uses `MMAP`. If no candidate is available,
InstantTensor raises an error. Without a process group, the error includes
availability-check rejection reasons for candidates retained by filesystem policy;
with a process group, it reports that no backend is available on every rank.

### Environment variables

Set these variables before the first `safe_open` call. An explicit `safe_open`
argument takes precedence over its corresponding environment variable.

| Variable | Description | Default |
| --- | --- | --- |
| `INSTANTTENSOR_BACKEND` | Comma-separated backend or policy candidates, for example `URING,AIO` or `BUFFERED`. | Automatically select by filesystem type. |
| `INSTANTTENSOR_STAGING_BUFFER_SIZE` | Storage IO pool size in bytes. | Based on fused tensor sizes, chunk size, IO depth and the estimated load per rank. |
| `INSTANTTENSOR_DEVICE_BUFFER_SIZE` | Final GPU pool size in bytes, independent of IO depth. | Policy-dependent reserved capacity plus up to 512 MiB shared capacity. |
| `INSTANTTENSOR_BUFFER_SIZE` | Deprecated alias for the final GPU pool size. | Unset. |
| `INSTANTTENSOR_CHUNK_SIZE` | Target read size in bytes. A final chunk smaller than half the target joins the previous read up to the 1 GiB limit. | Automatically determined for the selected backend. |
| `INSTANTTENSOR_IO_DEPTH` | Maximum number of rank-local I/O operations in flight; also sets the worker count for `MMAP`, `CUFILE`, and `FGDS`. The maximum is 1024. | Automatically determined for the selected backend. |
| `INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY` | Rank 0's experimental task policy. `SIZE` and `TARGET_COUNT` disable preassignment and claim eligible tasks by descending size buckets or by ascending target count followed by descending size buckets. Unset or empty uses normal preassignment. | Empty |
| `INSTANTTENSOR_EXP_DISABLE_FILE_INTERLEAVE` | Set to `1` to disable post-assignment redistribution across files and file interleaving in the preassigned and shared task lists. | `0` |
| `INSTANTTENSOR_EXP_TRANSFER_POLICY` | Set the same forwarding policy on all ranks. `MEMORY_FIRST` visits nodes in logical rank order. `NETWORK_FIRST` reserves a third GPU region to match local ranks on the first eligible cross-node hop. | `MEMORY_FIRST` |
| `INSTANTTENSOR_EXP_HOST_REGISTER_ON_OPEN` | Set to `1` to pin the entire host staging pool during open. By default the H2D worker waits for a copy request, then pins 64 MiB chunks as needed for each copy slice. | `0` |
| `INSTANTTENSOR_EXP_WINDOW_REGISTER_ON_OPEN` | Set to `1` to complete NCCL one-sided window registration and signal warmup during open. By default the P2P worker handles both. | `0` |
| `INSTANTTENSOR_MAX_FREE_MEM_USAGE` | Fraction applied to negotiated host/device memory budgets; both pools are constrained by their respective budgets. | `0.5` |
| `INSTANTTENSOR_CACHE_BUFFER` | Set to `1` to reuse host staging buffers across opens. Registered chunks stay pinned while cached. | `0` |
| `INSTANTTENSOR_TRACE_DIR` | Write one JSON trace per rank into a new session directory on close. | Unset |
| `INSTANTTENSOR_DEBUG` | Set to `1` to print backend selection, buffer sizes, timing, and throughput diagnostics. | `0` |

The default staging pool is capped at the smaller of `40 GiB // max_local_world_size`
and one quarter of the rank's estimated storage reads, rounded down to whole pages.
Each rank must still fit the largest page-padded fused tensor. The estimate uses
the default preassignment before work stealing, including when experimental
assignment policies are enabled. Explicit staging sizes bypass both caps.

Host-staging backends cap staging memory by the negotiated host budget and
final storage by the device budget. CUFILE/FGDS divide the device budget equally
between the two pools. Integrated GPUs first split the scaled host-memory
budget equally between host and device.

Adjacent tensors in one file with identical target ranks can share storage
reads, GPU copies and NCCL transfers. Each fused tensor starts at a 16 B
boundary on the GPU. Its members only need alignment to their own element
sizes. The iterator yields each member separately.

Fusion targets one chunk (2 MiB for MMAP and 8 MiB for other backends
by default). A group can absorb a shorter neighbor on either side up to
`max_tensor_size + 2 * chunk_size`. Each group
must fit both pools, including page padding for IO. The final pool reserves space for two
copies of the largest resulting fused tensor (three with `NETWORK_FIRST`)
plus at least one shared alignment unit.
Staging capacity must be a positive multiple of the page size, and device
capacity a multiple of 16 B. Empty payloads default to one staging page and
one device alignment unit per reserved region plus one shared unit. Explicit
sizes are never silently enlarged or reduced; unusable configurations fail.
`buffer_size` is a deprecated alias for `device_buffer_size`.

For example:

```bash
INSTANTTENSOR_BACKEND=BUFFERED \
INSTANTTENSOR_IO_DEPTH=32 \
INSTANTTENSOR_DEBUG=1 python load_model.py
```

### Loading timelines

Set `INSTANTTENSOR_TRACE_DIR` on every rank to record a load. After the loader
closes, set `SESSION_ID` to the name of the generated subdirectory and pack
the session for offline viewing.

```bash
INSTANTTENSOR_TRACE_DIR=./traces python load_model.py
python -m instanttensor.trace ./traces/"$SESSION_ID" -o model.ittrace
```

Open `viewer.html` in a browser that supports gzip `DecompressionStream`.
Drop `model.ittrace` into the page or click **Choose trace file**. The viewer
works offline and can open other sessions. Without `-o`, both `viewer.html`
and `trace.ittrace` are written to the session directory. An existing
`-o timeline.html` command creates `timeline.html` and `timeline.ittrace`.

Each fused tensor appears once under its first tensor's name with a `(fused ×N)`
suffix. Search by any member name and click the row to inspect all members.
The viewer reads the task index on open and loads event lanes, pages and
details as needed. For large sessions, allow scratch space alongside the
output for temporary event partitions, roughly the size of the input logs.

Each open gets its own session ID. For distributed loads, collect all
`rank_*.json` files in the same directory. Cross-host alignment relies on
synchronized system clocks. The report shows rank-local IO, GPU copies, NCCL,
control messages and user consumption. Tensor claims have a task pool manager
lane. For two-sided transfers the MSN manager grants sequence numbers to
the receiver, which forwards the grant to the sender. One-sided transfers
show READY and WRITTEN messages between peers. Each control lane shows TX above RX.

Select any combination of ranks and operations to compare them on a shared
time axis. On either timeline, swipe horizontally with two fingers to pan,
pinch to zoom around the pointer, or drag to expand a range. Double-click
to reset. The list shows only tensor groups whose first event for the
selected ranks and operations starts in the visible time range. The overview
also includes work already in progress.

Use **Only** to isolate one item, then check others to add them.
The **NCCL** checkbox toggles both directions. Hover over **IO** to see
each rank's in-flight chunk count and configured depth. **In staging** and
**On device** track buffer occupancy from allocation to release. Hover to
see group counts, payload bytes and allocated bytes including padding.
Each group occupies one row showing staging, IO, GPU copies and the union
of device residency intervals across selected ranks. Click a group for
per-rank residency, control messages, NCCL transfers and user consumption.

Hover over an IO, GPU copy or NCCL bar to see effective bandwidth in GB/s.
IO bandwidth uses the payload size and the time from the first submission to
the last completion. GPU bars use the bytes and GPU time of each operation.

**HostRegister** and **WindowRegister** show each rank's CPU time inside
`cudaHostRegister` and `ncclCommWindowRegister`. Hover over a call for its
interval, buffer offset and byte count. Reused pinned memory and NCCL signal
warmup add no registration bars. These lanes follow the rank selection and
remain independent of tensor filters.

The IO overview shows bandwidth, queue depth and event intervals in that
order. GPU copy and NCCL lanes show bandwidth above their intervals. With
multiple ranks selected, the first curve for each operation sums the selected
ranks' bandwidth in each window. The report generator distributes
bytes across fixed 10 ms windows in proportion to the time each operation
spends in each window. Idle time counts as zero, including
the unused part of the last window. NCCL sends and receives appear separately.
For one-sided transfers, only PutSignal carries data.

Tracing adds timing events and retains records until close. Leave it disabled
for throughput benchmarks. Traces include tensor names, sizes, source file
basenames and hostnames, but no tensor contents.

## API reference

See [Build API reference](./docs/build_doc.md)

<!-- ## Benchmark -->

<!-- ## Roadmap
- **Host-device buffer decoupling**: Support larger host buffers and smaller device buffers.
- **Asymmetric loading**: Each GPU loads different tensors.
- **CPU loading**: E.g., for CPU inference.
- **Improved scalability**: E.g., collective loading across 32+ GPUs.
-->

## Thanks

Thanks to the AI Systems and Optimization team at ScitiX AI and the Wenfei Wu Lab at Peking University.
