cmake_minimum_required(VERSION 3.21)
project(nbody_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Hybrid MPI + OpenMP + CUDA, all required and unconditional.
find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Compile the (single) existing source file as a CUDA source so the
# force kernel lives in nbody.cpp; no new files are introduced.
set_source_files_properties(nbody.cpp PROPERTIES LANGUAGE CUDA)

add_executable(nbody nbody.cpp)

# Detect the target GPU architecture when possible.
set_target_properties(nbody PROPERTIES CUDA_ARCHITECTURES native)

# Enable optimizations.  No --use_fast_math: the serial code's precise
# sqrt/division semantics are preserved.
target_compile_options(nbody PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=-O3;-Xcompiler=-fopenmp;-Xcompiler=-march=native>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra>)

target_link_libraries(nbody PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX CUDA::cudart)
