#include "boltkv/kv_cache.hpp"
#include "boltkv/prefetcher.hpp"
#include "boltkv/storage.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

int main() {
    constexpr uint32_t kNumLayers   = 16;
    constexpr uint32_t kBlocksLayer = 8;
    constexpr uint32_t kBlockBytes  = 64 * 1024; // 64 KiB
    const uint64_t total_bytes =
        static_cast<uint64_t>(kNumLayers) * kBlocksLayer * kBlockBytes;

    const fs::path bench_dir = fs::temp_directory_path() / "boltkv_bench";
    fs::remove_all(bench_dir);

    boltkv::StorageConfig cfg;
    cfg.backend     = boltkv::StorageBackend::LocalFile;
    cfg.ssd_path    = bench_dir.string();
    cfg.block_bytes = kBlockBytes;
    cfg.max_bytes   = 512ULL << 20;

    auto storage = boltkv::create_local_storage(cfg);
    std::vector<uint8_t> payload(kBlockBytes, 0x3C);

    // 1. Write throughput
    const auto w0 = Clock::now();
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        for (uint32_t b = 0; b < kBlocksLayer; ++b) {
            storage->write_block({1, l, b}, payload.data(), kBlockBytes);
        }
    }
    const auto w1 = Clock::now();
    const double w_sec = std::chrono::duration<double>(w1 - w0).count();

    // 2. Reactive read throughput
    std::vector<uint8_t> dst(kBlockBytes);
    const auto r0 = Clock::now();
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        for (uint32_t b = 0; b < kBlocksLayer; ++b) {
            storage->read_block({1, l, b}, dst.data(), kBlockBytes);
        }
    }
    const auto r1 = Clock::now();
    const double r_sec = std::chrono::duration<double>(r1 - r0).count();

    // 3. Predictive lookahead overlapped with simulated 500 us layer compute
    boltkv::PredictivePrefetcher prefetcher(*storage, kNumLayers, /*lookahead=*/1);
    std::unordered_map<boltkv::KvBlockKey, std::vector<uint8_t>, boltkv::KvBlockKeyHash> staging;
    std::vector<uint32_t> active_ids;
    for (uint32_t b = 0; b < kBlocksLayer; ++b) {
        active_ids.push_back(b);
    }

    const auto p0 = Clock::now();
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        prefetcher.on_layer_compute(
            1,
            l,
            active_ids,
            kBlockBytes,
            [&](const boltkv::KvBlockKey& k, uint32_t n) -> void* {
                auto& buf = staging[k];
                buf.resize(n);
                return buf.data();
            });
        // Simulated GPU layer compute window
        std::this_thread::sleep_for(std::chrono::microseconds(500));
        if (l + 1 < kNumLayers) {
            for (uint32_t b = 0; b < kBlocksLayer; ++b) {
                prefetcher.wait_block({1, l + 1, b});
            }
        }
    }
    const auto p1 = Clock::now();
    const double p_sec = std::chrono::duration<double>(p1 - p0).count();
    const auto st = prefetcher.stats();

    const double mb = static_cast<double>(total_bytes) / (1024.0 * 1024.0);
    std::cout << "boltkv SSD benchmark (" << mb << " MiB, " << kBlockBytes << " B blocks)\n";
    std::cout << "  Write:            " << (mb / w_sec) << " MiB/s (" << (w_sec * 1e3) << " ms)\n";
    std::cout << "  Reactive Read:    " << (mb / r_sec) << " MiB/s (" << (r_sec * 1e3) << " ms)\n";
    std::cout << "  Predictive Total: " << (p_sec * 1e3) << " ms (hits=" << st.hits
              << ", misses=" << st.misses << ")\n";

    prefetcher.flush();
    storage.reset();
    fs::remove_all(bench_dir);
    return 0;
}
