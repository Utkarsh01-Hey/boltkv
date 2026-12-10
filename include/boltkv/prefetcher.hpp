#pragma once

#include "boltkv/kv_cache.hpp"
#include "boltkv/storage.hpp"
#include <cstdint>
#include <functional>
#include <vector>

namespace boltkv {

struct PrefetchStats {
    uint64_t requests_issued = 0;
    uint64_t hits            = 0;
    uint64_t misses          = 0;
    uint64_t evictions       = 0;
};

/// Predicts upcoming KV blocks (layer L+1, heavy-hitter attention blocks, and prefix hits)
/// and overlaps SSD reads with active GPU compute.
class PredictivePrefetcher {
public:
    explicit PredictivePrefetcher(IStorageBackend& storage, uint32_t num_layers, uint32_t lookahead = 1);
    ~PredictivePrefetcher();

    PredictivePrefetcher(const PredictivePrefetcher&) = delete;
    PredictivePrefetcher& operator=(const PredictivePrefetcher&) = delete;

    using BufferProvider = std::function<void*(const KvBlockKey& key, uint32_t num_bytes)>;

    /// Register high-importance ("heavy-hitter") block IDs for a sequence so they are
    /// prioritized during layer-lookahead prefetching.
    void set_heavy_hitters(uint64_t seq_id, const std::vector<uint32_t>& block_ids);

    /// Notify the prefetcher that layer `layer_id` for `seq_id` is currently computing.
    /// Automatically schedules async prefetch of `layer_id + lookahead` blocks into `dst_fn`.
    void on_layer_compute(uint64_t seq_id,
                          uint32_t layer_id,
                          const std::vector<uint32_t>& active_block_ids,
                          uint32_t block_bytes,
                          const BufferProvider& dst_fn);

    /// Explicitly enqueue a batch of predicted blocks for async prefetch.
    void enqueue_prefetch(const std::vector<KvBlockKey>& keys,
                          uint32_t block_bytes,
                          const BufferProvider& dst_fn);

    /// Wait until all in-flight prefetch reads for `key` (or all pending) complete.
    bool wait_block(const KvBlockKey& key);
    void flush();

    PrefetchStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace boltkv
