cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(qtclustering LANGUAGES CUDA)

set_source_files_properties(qtclustering.cpp PROPERTIES LANGUAGE CUDA)
add_executable(qtclustering qtclustering.cpp)
target_compile_features(qtclustering PRIVATE cuda_std_17)
target_compile_options(qtclustering PRIVATE -O3 -Xcompiler=-march=native,-Wall,-Wextra)
target_link_libraries(qtclustering PRIVATE m)
