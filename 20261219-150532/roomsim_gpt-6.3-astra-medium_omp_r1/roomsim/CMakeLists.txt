cmake_minimum_required(VERSION 3.10)
project(roomsim_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(roomsim roomsim.cpp)

# Enable optimizations and warnings
target_compile_options(roomsim PRIVATE -O3 -march=native -fno-math-errno -fno-trapping-math -Wall -Wextra -Wpedantic)

find_package(OpenMP REQUIRED COMPONENTS CXX)
target_link_libraries(roomsim PRIVATE OpenMP::OpenMP_CXX m)
