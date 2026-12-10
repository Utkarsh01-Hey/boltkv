# Building & Tuning boltkv

## Prerequisites

- **C++20** compiler (GCC 11+, Clang 14+, or MSVC 2022+)
- **CUDA Toolkit 12.2+**
- **CMake 3.24+** and **Ninja**
- **Python 3.10+** with `torch >= 2.2`, `scikit-build-core`, and `nanobind`
- *(Optional)* `sccache` or `ccache` for faster incremental builds

## Fast Build (Recommended)

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### Build Optimizations Enabled by Default
- `CMAKE_CUDA_ARCHITECTURES=native`: Compiles only for your local GPU architecture.
- `--threads 0`: Parallelizes `nvcc` device code compilation across all CPU cores.
- Auto-detects `sccache` / `ccache` if installed on `PATH`.

## Targeting Specific GPUs

To build for specific SM architectures (e.g., A100 = `80`, RTX 4090 = `89`, H100 = `90`):

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="80;89;90"
cmake --build build
```
