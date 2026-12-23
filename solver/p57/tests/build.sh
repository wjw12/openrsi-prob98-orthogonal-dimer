#!/bin/sh
# usage: build.sh <source without .cpp> <include folder> <output>
cd "$(dirname "$0")" && nice clang++ -O3 -std=c++20 -mcpu=native -pthread -DUSE_GPU $DEF -I "$2" ../gpu.o -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 "$1.cpp" -o "$3" 2>&1 | grep -E "error|assert" -A3 | head -40
