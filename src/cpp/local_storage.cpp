#include "boltkv/storage.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace boltkv {

namespace {

struct BlockEntry {
    uint64_t offset    = 0;
    uint32_t num_bytes = 0;
    std::list<KvBlockKey>::iterator lru_it;
};

class LocalFileStorage final : public IStorageBackend {
public:
    explicit LocalFileStorage(StorageConfig config)
        : config_(std::move(config))
        , cache_file_path_(fs::path(config_.ssd_path) / "boltkv_data.bin") {
        fs::create_directories(config_.ssd_path);
        // Create or truncate the backing SSD file on initialization.
        std::ofstream init_stream(cache_file_path_, std::ios::binary | std::ios::trunc);
        init_stream.close();
        file_.open(cache_file_path_, std::ios::binary | std::ios::in | std::ios::out);
    }

    ~LocalFileStorage() override {
        std::unique_lock lock(mu_);
        if (file_.is_open()) {
            file_.flush();
            file_.close();
        }
    }

    bool write_block(const KvBlockKey& key, const void* src, uint32_t num_bytes) override {
        if (!src || num_bytes == 0 || (num_bytes % kPageSize) != 0) {
            return false;
        }
        if (num_bytes > config_.max_bytes) {
            return false;
        }

        std::unique_lock lock(mu_);
        if (!file_.is_open()) {
            return false;
        }

        // If key already exists with the same size, overwrite in place.
        if (auto it = index_.find(key); it != index_.end()) {
            if (it->second.num_bytes == num_bytes) {
                touch_lru(key, it->second);
                return write_at(it->second.offset, src, num_bytes);
            }
            evict_locked(it);
        }

        // Evict LRU entries until within max_bytes budget.
        while (used_bytes_ + num_bytes > config_.max_bytes && !lru_.empty()) {
            const KvBlockKey victim = lru_.back();
            if (auto vit = index_.find(victim); vit != index_.end()) {
                evict_locked(vit);
            } else {
                lru_.pop_back();
            }
        }

        const uint64_t offset = allocate_slot(num_bytes);
        if (!write_at(offset, src, num_bytes)) {
            free_slots_.push_back({offset, num_bytes});
            return false;
        }

        lru_.push_front(key);
        index_.emplace(key, BlockEntry{offset, num_bytes, lru_.begin()});
        used_bytes_ += num_bytes;
        return true;
    }

    bool read_block(const KvBlockKey& key, void* dst, uint32_t num_bytes) override {
        if (!dst || num_bytes == 0) {
            return false;
        }

        std::unique_lock lock(mu_);
        auto it = index_.find(key);
        if (it == index_.end() || it->second.num_bytes > num_bytes || !file_.is_open()) {
            return false;
        }

        touch_lru(key, it->second);
        file_.seekg(static_cast<std::streamoff>(it->second.offset));
        file_.read(static_cast<char*>(dst), static_cast<std::streamsize>(it->second.num_bytes));
        return file_.good();
    }

    bool contains(const KvBlockKey& key) const override {
        std::shared_lock lock(mu_);
        return index_.find(key) != index_.end();
    }

    bool evict(const KvBlockKey& key) override {
        std::unique_lock lock(mu_);
        auto it = index_.find(key);
        if (it == index_.end()) {
            return false;
        }
        evict_locked(it);
        return true;
    }

    uint64_t used_bytes() const noexcept override {
        std::shared_lock lock(mu_);
        return used_bytes_;
    }

private:
    struct FreeSlot {
        uint64_t offset;
        uint32_t num_bytes;
    };

    void touch_lru(const KvBlockKey& key, BlockEntry& entry) {
        lru_.erase(entry.lru_it);
        lru_.push_front(key);
        entry.lru_it = lru_.begin();
    }

    void evict_locked(std::unordered_map<KvBlockKey, BlockEntry, KvBlockKeyHash>::iterator it) {
        used_bytes_ -= it->second.num_bytes;
        free_slots_.push_back({it->second.offset, it->second.num_bytes});
        lru_.erase(it->second.lru_it);
        index_.erase(it);
    }

    uint64_t allocate_slot(uint32_t num_bytes) {
        for (size_t i = 0; i < free_slots_.size(); ++i) {
            if (free_slots_[i].num_bytes >= num_bytes) {
                const uint64_t off = free_slots_[i].offset;
                if (free_slots_[i].num_bytes == num_bytes) {
                    free_slots_[i] = free_slots_.back();
                    free_slots_.pop_back();
                } else {
                    free_slots_[i].offset += num_bytes;
                    free_slots_[i].num_bytes -= num_bytes;
                }
                return off;
            }
        }
        const uint64_t off = next_append_offset_;
        next_append_offset_ += num_bytes;
        return off;
    }

    bool write_at(uint64_t offset, const void* src, uint32_t num_bytes) {
        file_.clear();
        file_.seekp(static_cast<std::streamoff>(offset));
        file_.write(static_cast<const char*>(src), static_cast<std::streamsize>(num_bytes));
        file_.flush();
        return file_.good();
    }

    StorageConfig config_;
    fs::path cache_file_path_;
    mutable std::shared_mutex mu_;
    std::fstream file_;
    std::list<KvBlockKey> lru_;
    std::unordered_map<KvBlockKey, BlockEntry, KvBlockKeyHash> index_;
    std::vector<FreeSlot> free_slots_;
    uint64_t next_append_offset_ = 0;
    uint64_t used_bytes_         = 0;
};

} // namespace

std::unique_ptr<IStorageBackend> create_local_storage(const StorageConfig& config) {
    return std::make_unique<LocalFileStorage>(config);
}

} // namespace boltkv
