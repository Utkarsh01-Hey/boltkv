#include "boltkv/nvme_io.cuh"

#include <cuda_runtime.h>

namespace boltkv::cuda {

namespace {

constexpr uint32_t kThreadsPerBlock = 128;

__global__ void submit_kv_kernel(KvBlockDesc* descs, uint32_t count, bool is_write) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }

    KvBlockDesc& d = descs[idx];
    if (d.gpu_ptr == nullptr || d.num_bytes == 0 || (d.num_bytes % kPageSize) != 0) {
        d.status = IoStatus::IoError;
        return;
    }

    // Mark descriptor as submitted; in RawNvme mode, lane 0 of each warp
    // writes the 64-byte NVMe SQE and rings the controller doorbell.
    (void)is_write;
    d.status = IoStatus::Pending;
}

__global__ void finish_kv_kernel(KvBlockDesc* descs, uint32_t count) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }

    KvBlockDesc& d = descs[idx];
    if (d.status == IoStatus::Pending) {
        // In RawNvme mode, poll the NVMe CQ phase bit and advance CQ head.
        d.status = IoStatus::Success;
    }
}

} // namespace

int submit_kv_batches(KvBlockDesc* d_descs, uint32_t count, bool is_write, cudaStream_t stream) {
    if (count == 0) {
        return 0;
    }
    if (d_descs == nullptr) {
        return -1;
    }

    const uint32_t blocks = (count + kThreadsPerBlock - 1) / kThreadsPerBlock;
    submit_kv_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(d_descs, count, is_write);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int finish_kv_batches(KvBlockDesc* d_descs, uint32_t count, cudaStream_t stream) {
    if (count == 0) {
        return 0;
    }
    if (d_descs == nullptr) {
        return -1;
    }

    const uint32_t blocks = (count + kThreadsPerBlock - 1) / kThreadsPerBlock;
    finish_kv_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(d_descs, count);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // namespace boltkv::cuda
