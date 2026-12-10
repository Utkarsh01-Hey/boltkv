#pragma once

#include "boltkv/kv_cache.hpp"
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
struct CUstream_st;
using cudaStream_t = CUstream_st*;
#endif

namespace boltkv::cuda {

/// Submit a batch of KV block I/O descriptors on `stream` (first wave).
/// In RawNvme mode, warps write NVMe SQ entries and ring doorbells directly.
int submit_kv_batches(KvBlockDesc* d_descs, uint32_t count, bool is_write, cudaStream_t stream);

/// Complete in-flight KV block I/O descriptors on `stream` (drains remaining waves).
int finish_kv_batches(KvBlockDesc* d_descs, uint32_t count, cudaStream_t stream);

} // namespace boltkv::cuda
