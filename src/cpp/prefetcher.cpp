#include "boltkv/prefetcher.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace boltkv {

namespace {

enum class TaskState : uint8_t {
    Queued,
    Ready,
    Failed,
};

struct PrefetchTask {
    KvBlockKey key;
    void*      dst       = nullptr;
    uint32_t   num_bytes = 0;
};

} // namespace

struct PredictivePrefetcher::Impl {
    Impl(IStorageBackend& storage, uint32_t num_layers, uint32_t lookahead)
        : storage_(storage)
        , num_layers_(num_layers)
        , lookahead_(lookahead)
        , worker_(&Impl::worker_loop, this) {}

    ~Impl() {
        {
            std::lock_guard lock(mu_);
            stopping_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    void enqueue(const std::vector<KvBlockKey>& keys,
                 uint32_t block_bytes,
                 const BufferProvider& dst_fn) {
        if (keys.empty() || !dst_fn) {
            return;
        }

        std::lock_guard lock(mu_);
        for (const auto& key : keys) {
            if (states_.find(key) != states_.end()) {
                continue; // Already queued or ready
            }
            if (!storage_.contains(key)) {
                misses_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            void* dst = dst_fn(key, block_bytes);
            if (!dst) {
                continue;
            }
            states_[key] = TaskState::Queued;
            queue_.push_back(PrefetchTask{key, dst, block_bytes});
            requests_issued_.fetch_add(1, std::memory_order_relaxed);
        }
        cv_.notify_one();
    }

    bool wait_block(const KvBlockKey& key) {
        std::unique_lock lock(mu_);
        auto it = states_.find(key);
        if (it == states_.end()) {
            return false;
        }
        cv_done_.wait(lock, [&] {
            auto cur = states_.find(key);
            return cur == states_.end() || cur->second != TaskState::Queued;
        });
        auto cur = states_.find(key);
        if (cur == states_.end()) {
            return false;
        }
        const bool ok = (cur->second == TaskState::Ready);
        states_.erase(cur);
        return ok;
    }

    void flush() {
        std::unique_lock lock(mu_);
        cv_done_.wait(lock, [&] { return queue_.empty() && active_count_ == 0; });
    }

    PrefetchStats stats() const noexcept {
        return PrefetchStats{
            requests_issued_.load(std::memory_order_relaxed),
            hits_.load(std::memory_order_relaxed),
            misses_.load(std::memory_order_relaxed),
            0,
        };
    }

    void worker_loop() {
        while (true) {
            PrefetchTask task;
            {
                std::unique_lock lock(mu_);
                cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
                if (stopping_ && queue_.empty()) {
                    return;
                }
                task = queue_.front();
                queue_.pop_front();
                ++active_count_;
            }

            const bool ok = storage_.read_block(task.key, task.dst, task.num_bytes);
            if (ok) {
                hits_.fetch_add(1, std::memory_order_relaxed);
            } else {
                misses_.fetch_add(1, std::memory_order_relaxed);
            }

            {
                std::lock_guard lock(mu_);
                if (auto it = states_.find(task.key); it != states_.end()) {
                    it->second = ok ? TaskState::Ready : TaskState::Failed;
                }
                --active_count_;
            }
            cv_done_.notify_all();
        }
    }

    void set_heavy_hitters(uint64_t seq_id, const std::vector<uint32_t>& block_ids) {
        std::lock_guard lock(mu_);
        heavy_hitters_[seq_id] = block_ids;
    }

    std::vector<uint32_t> get_heavy_hitters(uint64_t seq_id) {
        std::lock_guard lock(mu_);
        auto it = heavy_hitters_.find(seq_id);
        return it != heavy_hitters_.end() ? it->second : std::vector<uint32_t>{};
    }

    IStorageBackend& storage_;
    uint32_t num_layers_;
    uint32_t lookahead_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::deque<PrefetchTask> queue_;
    std::unordered_map<KvBlockKey, TaskState, KvBlockKeyHash> states_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> heavy_hitters_;
    size_t active_count_ = 0;
    bool stopping_       = false;

    std::atomic<uint64_t> requests_issued_{0};
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};

    std::thread worker_;
};

PredictivePrefetcher::PredictivePrefetcher(IStorageBackend& storage,
                                           uint32_t num_layers,
                                           uint32_t lookahead)
    : impl_(std::make_unique<Impl>(storage, num_layers, lookahead)) {}

PredictivePrefetcher::~PredictivePrefetcher() = default;

void PredictivePrefetcher::set_heavy_hitters(uint64_t seq_id,
                                             const std::vector<uint32_t>& block_ids) {
    impl_->set_heavy_hitters(seq_id, block_ids);
}

void PredictivePrefetcher::on_layer_compute(uint64_t seq_id,
                                            uint32_t layer_id,
                                            const std::vector<uint32_t>& active_block_ids,
                                            uint32_t block_bytes,
                                            const BufferProvider& dst_fn) {
    const uint32_t target_layer = layer_id + impl_->lookahead_;
    if (target_layer >= impl_->num_layers_) {
        return;
    }

    const auto heavy = impl_->get_heavy_hitters(seq_id);
    if (active_block_ids.empty() && heavy.empty()) {
        return;
    }

    std::vector<KvBlockKey> predicted;
    predicted.reserve(heavy.size() + active_block_ids.size());
    for (uint32_t bid : heavy) {
        predicted.push_back(KvBlockKey{seq_id, target_layer, bid});
    }
    for (uint32_t bid : active_block_ids) {
        predicted.push_back(KvBlockKey{seq_id, target_layer, bid});
    }
    impl_->enqueue(predicted, block_bytes, dst_fn);
}

void PredictivePrefetcher::enqueue_prefetch(const std::vector<KvBlockKey>& keys,
                                            uint32_t block_bytes,
                                            const BufferProvider& dst_fn) {
    impl_->enqueue(keys, block_bytes, dst_fn);
}

bool PredictivePrefetcher::wait_block(const KvBlockKey& key) {
    return impl_->wait_block(key);
}

void PredictivePrefetcher::flush() {
    impl_->flush();
}

PrefetchStats PredictivePrefetcher::stats() const noexcept {
    return impl_->stats();
}

} // namespace boltkv
