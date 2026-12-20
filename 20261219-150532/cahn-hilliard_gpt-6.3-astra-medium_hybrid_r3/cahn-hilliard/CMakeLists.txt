cmake_minimum_required(VERSION 3.24)

# Prefer the active toolkit over a potentially older distribution nvcc.
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX}
   AND EXISTS "/usr/local/cuda/bin/nvcc" AND NOT CMAKE_TOOLCHAIN_FILE)
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(select_gpu_arch ON)
    set(CMAKE_CUDA_ARCHITECTURES all-major)
endif()
project(cahn_hilliard_benchmark LANGUAGES CXX CUDA)
# Login nodes may have a toolkit but no visible accelerator.
if(select_gpu_arch AND CMAKE_CUDA_ARCHITECTURES_NATIVE MATCHES "^[0-9]")
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set_source_files_properties(cahn_hilliard.cpp PROPERTIES LANGUAGE CUDA)
add_executable(cahn_hilliard cahn_hilliard.cpp)
target_compile_features(cahn_hilliard PRIVATE cuda_std_17)
target_compile_definitions(cahn_hilliard PRIVATE OMPI_SKIP_MPICXX MPICH_SKIP_MPICXX)
target_compile_options(cahn_hilliard PRIVATE -O3 -Xcompiler=${OpenMP_CXX_FLAGS})
target_link_libraries(cahn_hilliard PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX m)
