cmake_minimum_required(VERSION 3.18)
project(spmv_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES native)

# Hybrid MPI + OpenMP + CUDA is mandatory (no fallback path).
find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Compile spmv.cpp as a CUDA translation unit so kernels, MPI and
# OpenMP host code live in the single existing source file.
set_source_files_properties(spmv.cpp PROPERTIES LANGUAGE CUDA)

add_executable(spmv spmv.cpp)

target_compile_options(spmv PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra ${OpenMP_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler -fopenmp -Xcompiler -Wall>
)
target_link_options(spmv PRIVATE ${OpenMP_CXX_FLAGS})
target_link_libraries(spmv PRIVATE MPI::MPI_CXX CUDA::cudart m)
