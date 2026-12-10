# boltkv Architecture

`boltkv` offloads LLM KV caches to NVMe SSDs while keeping effective latency close to RAM/HBM by overlapping **predictive prefetching** with GPU compute.

## 1. Memory Hierarchy

| Tier | Medium | Role |
|---|---|---|
| **Hot** | GPU HBM | Active attention KV blocks + double-buffered prefetch staging slots |
| **Warm (Optional)** | Host DRAM | Pinned staging / overflow buffer for `LocalFile` mode |
| **Cold** | NVMe SSD | Persistent / high-capacity KV-cache store (4 KiB aligned blocks) |

## 2. Predictive Prefetching Pipeline

During autoregressive decode or prefill:
1. **Layer $L$ Compute**: The GPU executes attention and FFN for layer $L$ using KV blocks already in HBM.
2. **Prediction (`src/cpp/prefetcher.cpp`)**: In parallel, the prefetcher predicts which KV blocks will be needed for layer $L+1$ (or upcoming decode steps) based on:
   - Sequential layer-by-layer progression (`layer_id + lookahead`)
   - Attention-score / heavy-hitter block prioritization (`set_heavy_hitters`)
   - Active sequence block tracking
3. **Async Issue**: The prefetcher enqueues `KvBlockDesc` reads on a dedicated **I/O CUDA stream** (`stream_io`).
4. **Compute–I/O Overlap**: While layer $L$ finishes, the SSD transfers layer $L+1$ blocks into HBM staging slots. A lightweight CUDA event synchronizes `stream_io` with `stream_compute` right before layer $L+1$ attention reads them.

## 3. Storage Backends

### `StorageBackend::LocalFile` (Default)
- Stores KV blocks in a user-specified local SSD directory (`StorageConfig::ssd_path`, default `./boltkv_cache`).
- Uses `O_DIRECT` / `io_uring` to bypass OS page-cache double-buffering.
- **Pros**: Works out-of-the-box on any user machine without root/kernel-module setup or unbinding the OS NVMe driver.

### `StorageBackend::RawNvme`
- Direct GPU-to-NVMe queue pair submission and completion (`src/cuda/nvme_io.cu`), inspired by `MFlashKV`.
- Warps write NVMe Submission Queue (SQ) entries and ring doorbells directly, polling Completion Queue (CQ) entries without CPU bounce.
- **Pros**: Lowest possible latency and highest IOPS; requires dedicated NVMe controller/queue ownership.

## 4. Block Layout & Alignment

- All transfers are **4 KiB aligned** (`KvBlockDesc::num_bytes` is a multiple of 4096) to match NVMe physical block boundaries.
- `StorageConfig::max_bytes` caps total SSD usage (default 64 GiB) with LRU/FIFO eviction when full.
