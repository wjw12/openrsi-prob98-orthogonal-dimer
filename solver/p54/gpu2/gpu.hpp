// Block products and Chebyshev filters in single precision on the GPU (Metal).
#pragma once
#include <vector>
struct GpuBlock { int op, M, na, np, ne; size_t at; };                          // slots at .. at + na * ne of a term, multiplied by block M of operator op
struct GpuTerm { std::vector<GpuBlock> blocks; std::vector<int> state, out; };   // state read and state written by every slot (out empty: the same)
struct GpuSource { int prep; std::vector<GpuTerm> terms; std::vector<int> ptr, col; }; // prep 0: v, 1: product basis, 2+d: v averaged with its image under flip[d]
struct Gpu {
    struct Impl; Impl* q; Gpu();
    // basis: two stages of the transformation to the product basis, then two stages back
    int add_sector(int n, const std::vector<GpuSource>& src, const std::vector<std::vector<int>>& flip, const std::vector<GpuTerm>& basis);
    void set_block(int op, int M, bool odd, const float* D, int m);
    void set_csr(int sec, int src, const std::vector<float>& val);
    // deg = 0: Y = H X; otherwise Y = scaled Chebyshev polynomial of degree deg applied to X. Arrays n x k, row-major.
    void run(int sec, const float* X, float* Y, int k, int deg, double c, double h, double s0);
    double busy = 0;
};
