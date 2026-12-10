cmake_minimum_required(VERSION 3.24)
project(boltkv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BOLTKV_ENABLE_CUDA "Build CUDA NVMe I/O kernels" ON)
option(BOLTKV_BUILD_PYTHON "Build nanobind Python extension" OFF)
option(BOLTKV_BUILD_TESTS "Build C++ unit tests" ON)
option(BOLTKV_BUILD_BENCHMARKS "Build SSD benchmark harness" ON)

# Use ccache or sccache automatically if available
find_program(CCACHE_PROGRAM NAMES sccache ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

add_library(boltkv_host STATIC
    src/cpp/local_storage.cpp
    src/cpp/prefetcher.cpp
)

target_include_directories(boltkv_host PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(BOLTKV_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES native)
        endif()
        string(APPEND CMAKE_CUDA_FLAGS " --threads 0")

        add_library(boltkv_cuda STATIC src/cuda/nvme_io.cu)
        target_link_libraries(boltkv_cuda PUBLIC boltkv_host)
    endif()
endif()

if(BOLTKV_BUILD_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(nanobind CONFIG REQUIRED)
    nanobind_add_module(_boltkv src/cpp/bindings.cpp)
    target_link_libraries(_boltkv PRIVATE boltkv_host)
    install(TARGETS _boltkv LIBRARY DESTINATION boltkv)
endif()

if(BOLTKV_BUILD_TESTS)
    enable_testing()
    add_executable(boltkv_tests tests/test_boltkv.cpp)
    target_link_libraries(boltkv_tests PRIVATE boltkv_host)
    add_test(NAME boltkv_tests COMMAND boltkv_tests)
endif()

if(BOLTKV_BUILD_BENCHMARKS)
    add_executable(boltkv_bench benchmarks/bench_ssd_kv.cpp)
    target_link_libraries(boltkv_bench PRIVATE boltkv_host)
endif()
