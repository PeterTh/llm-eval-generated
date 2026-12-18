cmake_minimum_required(VERSION 3.10)
project(roomsim_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(roomsim roomsim.cpp)

# Enable optimizations and warnings
target_compile_options(roomsim PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

# Link OpenMP for multicore shared-memory parallelism
target_link_libraries(roomsim PRIVATE OpenMP::OpenMP_CXX)

# Link math library
target_link_libraries(roomsim PRIVATE m)
