cmake_minimum_required(VERSION 3.18)
project(matmul_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Cover the common data-center / workstation GPU generations; the PTX for
# the newest listed arch also JITs on newer devices.
set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

# matmul.cpp is a CUDA translation unit (host MPI/OpenMP code + __global__
# kernels in one file, as no new source files may be added).
set_source_files_properties(matmul.cpp PROPERTIES LANGUAGE CUDA)

add_executable(matmul matmul.cpp)

# Enable optimizations
target_compile_options(matmul PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--expt-relaxed-constexpr;-Xcompiler=-fopenmp>)

# Link MPI, OpenMP and the CUDA runtime (part of the CUDA toolkit used to
# build the kernels; no additional external libraries).
target_link_libraries(matmul PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX cudart m)
