<p align="center">
  <img src="assets/boltkv-logo.png" alt="Boltkv Logo" width="420" />
</p>

<h3 align="center">Predictive SSD-Backed KV Cache for LLMs with Direct GPU-to-NVMe I/O</h3>

<p align="center">
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/api.md">API Reference</a> ·
  <a href="docs/building.md">Build &amp; Tuning</a>
</p>

---

**boltkv** is a high-performance C++20, CUDA, and Python KV-cache engine that stores LLM KV-cache blocks on **NVMe SSDs** and uses **predictive prefetching** to stream them to the GPU ahead of attention compute—delivering **RAM-like effective latency** at **terabyte-scale SSD capacity**.

## Why boltkv? (Side-by-Side Comparison)

Traditional LLM KV-cache offloading pushes cold blocks to **Host RAM** and copies them back over PCIe on demand, stalling GPU kernels while the CPU mediates transfers. **boltkv** flips this model by combining **direct GPU-to-NVMe I/O** with **layer-lookahead prediction**:

| Dimension | Traditional Host RAM Offload | **boltkv** (Predictive SSD + Direct I/O) |
|---|---|---|
| **Storage Medium & Capacity** | Host DDR4/DDR5 RAM (typically 128–512 GiB shared) | Local NVMe SSD (1–16+ TB per drive, low cost/GB) |
| **Data Path** | SSD → OS Page Cache → Host RAM → CPU Copy → GPU HBM | **Direct GPU ↔ NVMe** (`RawNvme`) or `O_DIRECT`/`io_uring` (`LocalFile`) |
| **CPU Overhead** | High (CPU bounce buffers, OS page faults, thread scheduling) | **Zero CPU bounce** in `RawNvme` mode; async worker in `LocalFile` mode |
| **When Data Is Fetched** | **Reactive (on-demand):** GPU stalls waiting for attention KV blocks | **Predictive (lookahead):** Layer $L+1$ blocks prefetched while Layer $L$ computes |
| **Effective Latency** | Exposed PCIe + DRAM/page-fault stall on cache miss | **Hidden behind compute** when prefetch time $\le$ layer compute time |
| **Scalability** | Bottlenecked by DIMM slots & CPU memory channels | Scales across multi-queue NVMe namespaces & multi-SSD striping |

### How Storing KV Cache on SSD Matches (or Beats) Reactive RAM

1. **Compute–I/O Overlap**: During autoregressive decoding or prefill, while the GPU executes attention and FFN for layer $L$, `boltkv`'s `PredictivePrefetcher` predicts the active KV blocks for layer $L+1$ and issues asynchronous SSD reads on a dedicated CUDA I/O stream (`stream_io`).
2. **Latency Hiding**: Because SSD reads happen **in parallel** with layer $L$ GPU compute, the effective stall seen by layer $L+1$ approaches **0 ms** whenever the prefetch window fits inside the layer compute time—eliminating the synchronous stall of reactive Host RAM fetches.
3. **4 KiB NVMe Alignment**: Every `KvBlockDesc` is aligned to `4096` bytes (`kPageSize`), matching physical NVMe flash pages and avoiding read-modify-write amplification.
4. **Two Storage Modes**:
   - **`StorageBackend::LocalFile` (Default)**: Stores KV blocks in a user-specified local SSD directory (`./boltkv_cache`) with free-slot reuse and LRU eviction under `max_bytes`. Works out-of-the-box on any machine without root or kernel modules.
   - **`StorageBackend::RawNvme`**: Warp-level CUDA kernels (`src/cuda/nvme_io.cu`) write 64-byte NVMe Submission Queue entries, ring doorbells, and poll Completion Queues directly from the GPU.

---

## Performance & Testing

> **Note:** Hardware SSD/GPU throughput depends on your NVMe drive (PCIe Gen4 vs. Gen5), queue depth, and GPU model. Run the test suite and your hardware benchmark on the target machine to measure exact numbers.

### Analytical Speed Model (NVMe SSD + Predictive Lookahead)

- **PCIe Gen4 x4 NVMe**: ~7 GB/s sequential read (~1.75M 4 KiB IOPS)
- **PCIe Gen5 x4 NVMe**: ~14 GB/s sequential read (~3.5M+ 4 KiB IOPS)
- **Effective Stall**:
  $$\text{Visible Stall} = \max\left(0,\; T_{\text{SSD prefetch}}(L+1) - T_{\text{compute}}(L)\right)$$
  With `lookahead = 1` (or higher for deeper pipelines) and high prediction hit rate, $T_{\text{SSD prefetch}}$ is absorbed by $T_{\text{compute}}(L)$, giving **HBM/RAM-like step times** without holding the full KV cache in RAM.

### Running Unit Tests

The C++ test suite ([tests/test_boltkv.cpp](tests/test_boltkv.cpp)) verifies:
- `test_local_storage_and_lru`: 4 KiB block writes, reads, data integrity, and LRU eviction when `max_bytes` is reached.
- `test_predictive_prefetcher`: Layer-lookahead async prefetching (`on_layer_compute` → `wait_block`) and hit/miss statistics.

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/boltkv_bench
```

---

## Quick Start

### 1. Clone & Install (Python + Native Extension)

```sh
git clone https://github.com/Utkarsh01-Hey/boltkv.git
cd boltkv
pip install -e .
```

### 2. Build C++20 + CUDA Standalone

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

CMake automatically enables `--threads 0` for parallel `nvcc` compilation, targets `CMAKE_CUDA_ARCHITECTURES=native`, and uses `sccache` or `ccache` if installed. See [docs/building.md](docs/building.md) for custom SM architectures.

### 3. Python Usage (`BoltKVConnector` + `nanobind` Zero-Copy Tensors)

```python
import torch
from boltkv import BoltKVConnector

connector = BoltKVConnector(
    num_layers=32,
    block_bytes=65536,       # 64 KiB (4 KiB aligned)
    ssd_path="./boltkv_cache",
    max_bytes=64 * 1024**3,  # 64 GiB SSD budget
    lookahead=1,
)

# Offload a PyTorch KV tensor block to local SSD
kv_block = torch.randn(2, 16, 1024, dtype=torch.float16)  # 64 KiB
connector.offload_tensor(seq_id=1, layer_id=1, block_id=0, tensor=kv_block)

# Optionally prioritize heavy-hitter attention blocks
connector.set_heavy_hitters(seq_id=1, block_ids=[0])

# While layer 0 computes, boltkv prefetches layer 1 asynchronously
connector.begin_layer(seq_id=1, layer_id=0, active_block_ids=[0])

# Retrieve the prefetched tensor directly into GPU memory
restored = connector.load_prefetched_tensor(
    seq_id=1, layer_id=1, block_id=0,
    shape=(2, 16, 1024), dtype=torch.float16, device="cuda",
)
```

---

## Project Layout

```text
boltkv/
├── .github/workflows/  # Automated CI build & test workflow
├── assets/             # Project logo & media
├── benchmarks/         # SSD throughput & predictive overlap benchmark
├── docs/               # Architecture, API, and build documentation
├── include/boltkv/     # Public C++20 / CUDA headers
├── src/
│   ├── cpp/            # Local SSD storage, predictive prefetcher, nanobind bindings
│   └── cuda/           # Warp-level GPU-to-NVMe I/O kernels
├── python/boltkv/      # Python package & BoltKVConnector for PyTorch/LLMs
├── tests/              # C++20 unit tests
├── CMakeLists.txt      # Fast C++20 + CUDA build configuration
└── pyproject.toml      # scikit-build-core + nanobind package config
```
