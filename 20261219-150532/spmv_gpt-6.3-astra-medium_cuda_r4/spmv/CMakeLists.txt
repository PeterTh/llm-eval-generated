cmake_minimum_required(VERSION 3.20)
project(spmv_benchmark LANGUAGES CUDA)

set_source_files_properties(spmv.cpp PROPERTIES LANGUAGE CUDA)
add_executable(spmv spmv.cpp)
target_compile_features(spmv PRIVATE cuda_std_17)
target_compile_options(spmv PRIVATE -O3 -Xcompiler=-march=native,-Wall,-Wextra)
target_link_libraries(spmv PRIVATE m)
