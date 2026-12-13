cmake_minimum_required(VERSION 3.10)
project(nbody_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(nbody nbody.cpp)

# Enable optimizations. -fno-math-errno only lets the compiler vectorise
# sqrt() (distSqr is always > 0 thanks to SOFTENING, so no errno case can
# occur); no fast-math style reassociation or approximations are enabled
# beyond the explicit, per-body SIMD reduction in the source.
target_compile_options(nbody PRIVATE -O3 -march=native -fno-math-errno -Wall -Wextra)
target_link_libraries(nbody PRIVATE OpenMP::OpenMP_CXX m)
