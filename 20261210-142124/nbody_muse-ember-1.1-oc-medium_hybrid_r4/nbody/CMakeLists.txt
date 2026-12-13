cmake_minimum_required(VERSION 3.18)
project(nbody_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Hybrid MPI + OpenMP + CUDA: all three are required, unconditionally.
find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CUDA_ARCHITECTURES native)

add_executable(nbody nbody.cpp)

# Compile the single translation unit as CUDA (nvcc supplies the device
# kernels and drives the host compiler, incl. MPI and OpenMP flags).
set_source_files_properties(nbody.cpp PROPERTIES LANGUAGE CUDA)
set_target_properties(nbody PROPERTIES LINKER_LANGUAGE CUDA)

target_include_directories(nbody PRIVATE ${MPI_CXX_INCLUDE_DIRS})

# No --use_fast_math: keep IEEE double sqrt/division semantics of the
# original code.
target_compile_options(nbody PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;-Xcompiler;-fopenmp;-Xcompiler;-Wall;-Xcompiler;-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra>)

target_link_libraries(nbody PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX CUDA::cudart m)
