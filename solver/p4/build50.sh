#!/bin/sh
cd "$(dirname "$0")" && nice clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase50.cpp -o phase50
