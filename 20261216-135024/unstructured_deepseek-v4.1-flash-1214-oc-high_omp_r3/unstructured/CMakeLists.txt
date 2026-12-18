cmake_minimum_required(VERSION 3.10)
project(unstructured_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(unstructured unstructured.cpp)

# Enable optimizations and OpenMP
target_compile_options(unstructured PRIVATE -O3 -march=native -Wall -Wextra)
target_link_libraries(unstructured PRIVATE OpenMP::OpenMP_CXX)

# Link math library
target_link_libraries(unstructured PRIVATE m)
