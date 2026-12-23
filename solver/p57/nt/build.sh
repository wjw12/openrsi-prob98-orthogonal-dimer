#!/bin/sh
# usage: build.sh <source without .cpp> <output>
cd "$(dirname "$0")" && nice clang++ -O3 -std=c++20 -mcpu=native -pthread -DUSE_GPU ../gpu.o -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 $1.cpp -o $2 2>&1 | grep -E "error|assert" -A3 | head -30
