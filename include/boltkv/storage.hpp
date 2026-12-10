#pragma once

#include "boltkv/kv_cache.hpp"
#include <cstdint>
#include <memory>
#include <vector>

namespace boltkv {

/// Abstract SSD storage backend for reading and writing 4 KiB-aligned KV blocks.
class IStorageBackend {
public:
    virtual ~IStorageBackend() = default;

    /// Write a KV block from `src` (size `num_bytes`) to the given `key`.
    virtual bool write_block(const KvBlockKey& key, const void* src, uint32_t num_bytes) = 0;

    /// Read a KV block for `key` into `dst` (capacity `num_bytes`).
    virtual bool read_block(const KvBlockKey& key, void* dst, uint32_t num_bytes) = 0;

    /// Check if `key` is currently stored on SSD.
    virtual bool contains(const KvBlockKey& key) const = 0;

    /// Remove `key` from SSD storage.
    virtual bool evict(const KvBlockKey& key) = 0;

    /// Current bytes stored on SSD.
    virtual uint64_t used_bytes() const noexcept = 0;
};

/// Create a local user-SSD file-backed storage engine (works without root/kernel modules).
std::unique_ptr<IStorageBackend> create_local_storage(const StorageConfig& config);

} // namespace boltkv
