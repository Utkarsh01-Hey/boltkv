#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "boltkv/kv_cache.hpp"
#include "boltkv/prefetcher.hpp"
#include "boltkv/storage.hpp"

#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace nb = nanobind;

namespace {

class BoltKVEngine {
public:
    BoltKVEngine(const boltkv::StorageConfig& cfg, uint32_t num_layers, uint32_t lookahead)
        : block_bytes_(cfg.block_bytes)
        , storage_(boltkv::create_local_storage(cfg))
        , prefetcher_(*storage_, num_layers, lookahead) {}

    bool put_block(uint64_t seq_id, uint32_t layer_id, uint32_t block_id, nb::bytes data) {
        if (data.size() != block_bytes_) {
            return false;
        }
        return storage_->write_block({seq_id, layer_id, block_id}, data.c_str(), block_bytes_);
    }

    nb::bytes get_block(uint64_t seq_id, uint32_t layer_id, uint32_t block_id) {
        std::vector<char> buf(block_bytes_);
        if (!storage_->read_block({seq_id, layer_id, block_id}, buf.data(), block_bytes_)) {
            return nb::bytes("", 0);
        }
        return nb::bytes(buf.data(), buf.size());
    }

    void on_layer_compute(uint64_t seq_id, uint32_t layer_id, const std::vector<uint32_t>& block_ids) {
        prefetcher_.on_layer_compute(
            seq_id,
            layer_id,
            block_ids,
            block_bytes_,
            [this](const boltkv::KvBlockKey& key, uint32_t n) -> void* {
                std::lock_guard lock(staging_mu_);
                auto& buf = staging_[key];
                buf.resize(n);
                return buf.data();
            });
    }

    nb::bytes take_prefetched(uint64_t seq_id, uint32_t layer_id, uint32_t block_id) {
        const boltkv::KvBlockKey key{seq_id, layer_id, block_id};
        if (!prefetcher_.wait_block(key)) {
            return nb::bytes("", 0);
        }
        std::lock_guard lock(staging_mu_);
        auto it = staging_.find(key);
        if (it == staging_.end()) {
            return nb::bytes("", 0);
        }
        nb::bytes out(it->second.data(), it->second.size());
        staging_.erase(it);
        return out;
    }

    void flush() { prefetcher_.flush(); }
    uint64_t used_bytes() const { return storage_->used_bytes(); }
    boltkv::PrefetchStats stats() const { return prefetcher_.stats(); }

private:
    uint32_t block_bytes_;
    std::unique_ptr<boltkv::IStorageBackend> storage_;
    boltkv::PredictivePrefetcher prefetcher_;
    std::mutex staging_mu_;
    std::unordered_map<boltkv::KvBlockKey, std::vector<char>, boltkv::KvBlockKeyHash> staging_;
};

} // namespace

NB_MODULE(_boltkv, m) {
    m.doc() = "boltkv native C++20/CUDA KV-cache engine";

    nb::enum_<boltkv::StorageBackend>(m, "StorageBackend")
        .value("LocalFile", boltkv::StorageBackend::LocalFile)
        .value("RawNvme", boltkv::StorageBackend::RawNvme);

    nb::class_<boltkv::StorageConfig>(m, "StorageConfig")
        .def(nb::init<>())
        .def_rw("backend", &boltkv::StorageConfig::backend)
        .def_rw("ssd_path", &boltkv::StorageConfig::ssd_path)
        .def_rw("max_bytes", &boltkv::StorageConfig::max_bytes)
        .def_rw("block_bytes", &boltkv::StorageConfig::block_bytes);

    nb::class_<boltkv::PrefetchStats>(m, "PrefetchStats")
        .def_ro("requests_issued", &boltkv::PrefetchStats::requests_issued)
        .def_ro("hits", &boltkv::PrefetchStats::hits)
        .def_ro("misses", &boltkv::PrefetchStats::misses);

    nb::class_<BoltKVEngine>(m, "BoltKVEngine")
        .def(nb::init<const boltkv::StorageConfig&, uint32_t, uint32_t>(),
             nb::arg("config"),
             nb::arg("num_layers"),
             nb::arg("lookahead") = 1)
        .def("put_block", &BoltKVEngine::put_block)
        .def("get_block", &BoltKVEngine::get_block)
        .def("on_layer_compute", &BoltKVEngine::on_layer_compute)
        .def("take_prefetched", &BoltKVEngine::take_prefetched)
        .def("flush", &BoltKVEngine::flush)
        .def("used_bytes", &BoltKVEngine::used_bytes)
        .def("stats", &BoltKVEngine::stats);
}
