cmake_minimum_required(VERSION 3.10)
project(roomsim_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(roomsim roomsim.cpp)

# OpenMP is required: the parallel code paths are always compiled in.
find_package(OpenMP REQUIRED)

# Enable optimizations and warnings
target_compile_options(roomsim PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

# Link OpenMP runtime and math library
target_link_libraries(roomsim PRIVATE OpenMP::OpenMP_CXX m)
