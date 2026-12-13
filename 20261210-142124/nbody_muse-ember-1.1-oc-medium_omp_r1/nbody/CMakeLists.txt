cmake_minimum_required(VERSION 3.10)
project(nbody_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(nbody nbody.cpp)

# Enable optimizations. -fno-math-errno/-fno-trapping-math only drop errno and
# trap handling around sqrt for (always positive) distSqr; they do not weaken
# IEEE arithmetic, keeping results identical to the scalar semantics.
target_compile_options(nbody PRIVATE -O3 -march=native -fno-math-errno -fno-trapping-math -Wall -Wextra)

# Link OpenMP (unconditional) and math library
target_link_libraries(nbody PRIVATE OpenMP::OpenMP_CXX m)
