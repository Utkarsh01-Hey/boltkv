#pragma once

#include <cstdint>
#include <string>

namespace boltkv {

inline constexpr uint32_t kPageSize = 4096;

enum class StorageBackend : uint8_t {
    LocalFile, // Store KV blocks in a local user SSD directory (O_DIRECT / io_uring / pread)
    RawNvme,   // Direct GPU-to-NVMe queue pair (zero-CPU bounce)
};

enum class IoStatus : uint8_t {
    Pending = 0,
    Success = 1,
    IoError = 2,
};

struct StorageConfig {
    StorageBackend backend   = StorageBackend::LocalFile;
    std::string    ssd_path  = "./boltkv_cache"; // Local SSD directory for LocalFile mode
    uint64_t       max_bytes = 64ULL << 30;      // Max SSD cache capacity (default 64 GiB)
    uint32_t       block_bytes = 16 * kPageSize; // KV block size (default 64 KiB, 4 KiB aligned)
};

/// Unique key identifying a KV-cache block in an LLM.
struct KvBlockKey {
    uint64_t seq_id   = 0;
    uint32_t layer_id = 0;
    uint32_t block_id = 0;

    bool operator==(const KvBlockKey& o) const noexcept {
        return seq_id == o.seq_id && layer_id == o.layer_id && block_id == o.block_id;
    }
};

struct KvBlockKeyHash {
    size_t operator()(const KvBlockKey& k) const noexcept {
        uint64_t h = k.seq_id * 0x9e3779b97f4a7c15ULL;
        h ^= (static_cast<uint64_t>(k.layer_id) << 32) | k.block_id;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

struct KvBlockDesc {
    uint64_t lba       = 0;       // Logical block address / byte offset on SSD
    void*    gpu_ptr   = nullptr; // Destination/source pointer in GPU HBM (or host buffer)
    uint32_t num_bytes = 0;       // Transfer size (4 KiB aligned)
    IoStatus status    = IoStatus::Pending;
};

} // namespace boltkv
