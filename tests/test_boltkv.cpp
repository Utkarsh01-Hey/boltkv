#include "boltkv/kv_cache.hpp"
#include "boltkv/prefetcher.hpp"
#include "boltkv/storage.hpp"

#include <cassert>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

static void test_local_storage_and_lru() {
    const fs::path tmp_dir = fs::temp_directory_path() / "boltkv_test_storage";
    fs::remove_all(tmp_dir);

    boltkv::StorageConfig cfg;
    cfg.backend     = boltkv::StorageBackend::LocalFile;
    cfg.ssd_path    = tmp_dir.string();
    cfg.block_bytes = 4096;
    cfg.max_bytes   = 8192; // Only 2 blocks fit before LRU eviction

    auto storage = boltkv::create_local_storage(cfg);

    std::vector<uint8_t> b0(4096, 0xAA);
    std::vector<uint8_t> b1(4096, 0xBB);
    std::vector<uint8_t> b2(4096, 0xCC);
    std::vector<uint8_t> out(4096, 0x00);

    assert(storage->write_block({1, 0, 0}, b0.data(), 4096));
    assert(storage->write_block({1, 0, 1}, b1.data(), 4096));
    assert(storage->used_bytes() == 8192);

    // Writing a 3rd block should evict {1, 0, 0} (least recently used)
    assert(storage->write_block({1, 0, 2}, b2.data(), 4096));
    assert(storage->used_bytes() == 8192);
    assert(!storage->contains({1, 0, 0}));
    assert(storage->contains({1, 0, 1}));
    assert(storage->contains({1, 0, 2}));

    assert(storage->read_block({1, 0, 2}, out.data(), 4096));
    assert(std::memcmp(out.data(), b2.data(), 4096) == 0);

    storage.reset();
    fs::remove_all(tmp_dir);
    std::cout << "[PASS] test_local_storage_and_lru\n";
}

static void test_predictive_prefetcher() {
    const fs::path tmp_dir = fs::temp_directory_path() / "boltkv_test_prefetch";
    fs::remove_all(tmp_dir);

    boltkv::StorageConfig cfg;
    cfg.ssd_path    = tmp_dir.string();
    cfg.block_bytes = 4096;
    cfg.max_bytes   = 1024 * 1024;

    auto storage = boltkv::create_local_storage(cfg);

    std::vector<uint8_t> layer1_data(4096, 0x5A);
    assert(storage->write_block({42, 1, 7}, layer1_data.data(), 4096));

    boltkv::PredictivePrefetcher prefetcher(*storage, /*num_layers=*/4, /*lookahead=*/1);
    std::unordered_map<boltkv::KvBlockKey, std::vector<uint8_t>, boltkv::KvBlockKeyHash> staging;

    // Layer 0 compute triggers prefetch for Layer 1
    prefetcher.on_layer_compute(
        42,
        0,
        {7},
        4096,
        [&](const boltkv::KvBlockKey& key, uint32_t n) -> void* {
            auto& buf = staging[key];
            buf.resize(n);
            return buf.data();
        });

    assert(prefetcher.wait_block({42, 1, 7}));
    assert(std::memcmp(staging[{42, 1, 7}].data(), layer1_data.data(), 4096) == 0);

    auto st = prefetcher.stats();
    assert(st.requests_issued == 1);
    assert(st.hits == 1);
    assert(st.misses == 0);

    prefetcher.flush();
    storage.reset();
    fs::remove_all(tmp_dir);
    std::cout << "[PASS] test_predictive_prefetcher\n";
}

int main() {
    test_local_storage_and_lru();
    test_predictive_prefetcher();
    return 0;
}
