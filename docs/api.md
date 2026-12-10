# boltkv API Reference

## C++20 / CUDA (`include/boltkv/kv_cache.hpp`)

### `StorageBackend`

```cpp
enum class StorageBackend : uint8_t {
    LocalFile, // Store KV blocks in a local user SSD directory (O_DIRECT / io_uring)
    RawNvme,   // Direct GPU-to-NVMe queue pair (zero-CPU bounce)
};
```

### `StorageConfig`

```cpp
struct StorageConfig {
    StorageBackend backend   = StorageBackend::LocalFile;
    std::string    ssd_path  = "./boltkv_cache";
    uint64_t       max_bytes = 64ULL << 30; // 64 GiB default
};
```

### `KvBlockDesc`

```cpp
struct KvBlockDesc {
    uint64_t lba;       // Logical block address / byte offset on SSD
    void*    gpu_ptr;   // Destination/source pointer in GPU HBM
    uint32_t num_bytes; // Transfer size (4 KiB aligned)
    IoStatus status;    // Pending, Success, or IoError
};
```

## Python API (`boltkv`)

- **`BoltKVEngine`**: Low-level `nanobind` engine supporting both `bytes` (`put_block`, `get_block`, `take_prefetched`) and zero-copy `ndarray` buffers (`put_tensor`, `get_tensor_into`, `take_prefetched_into`, `set_heavy_hitters`).
- **`BoltKVConnector`** (`python/boltkv/connector.py`): High-level PyTorch wrapper with `offload_tensor`, `set_heavy_hitters`, `begin_layer`, and `load_prefetched_tensor` (using pinned memory + non-blocking GPU transfer).
