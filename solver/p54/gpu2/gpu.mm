#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "gpu.hpp"
#include <cassert>
#include <chrono>
#include <map>
#include <mutex>
#include <tuple>
static NSString* src = @R"(
#include <metal_stdlib>
using namespace metal;
constant float r2 = 0.70710678118654752f;
// value of slot a: x[a] if a is alone, otherwise the normalised sum or difference with its mirror partner b (b < 0: ~b is the first member)
static float val(device const float* x, int a, int b, uint k, uint j) { float u = x[(uint)a * k + j]; return b == a ? u : (b >= 0 ? r2 * (u + x[(uint)b * k + j]) : r2 * (x[(uint)(~b) * k + j] - u)); }
kernel void gather(device const float* x [[buffer(0)]], device float* g [[buffer(1)]], device const int* ia [[buffer(2)]], device const int* ib [[buffer(3)]], constant uint& k [[buffer(4)]], uint2 p [[thread_position_in_grid]]) { g[p.y * k + p.x] = val(x, ia[p.y], ib[p.y], k, p.x); }
kernel void add(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], device const int* ia [[buffer(2)]], device const int* ib [[buffer(3)]], constant uint& k [[buffer(4)]], uint2 p [[thread_position_in_grid]]) { int a = ia[p.y]; if (a >= 0) y[p.y * k + p.x] += val(x, a, ib[p.y], k, p.x); }
kernel void csr(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], device const int* ptr [[buffer(2)]], device const int* col [[buffer(3)]], constant uint& k [[buffer(4)]], device const float* v [[buffer(5)]], uint2 p [[thread_position_in_grid]]) { float s = 0; for (int q = ptr[p.y]; q < ptr[p.y + 1]; ++q) s += v[q] * x[(uint)col[q] * k + p.x]; y[p.y * k + p.x] += s; }
kernel void flip(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], device const int* f [[buffer(2)]], constant uint& k [[buffer(4)]], uint2 p [[thread_position_in_grid]]) { int a = f[p.y]; float u = x[p.y * k + p.x]; y[p.y * k + p.x] = a < 0 ? u : 0.5f * (u + x[(uint)a * k + p.x]); }
kernel void step(device float* a [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]], constant float4& f [[buffer(3)]], uint i [[thread_position_in_grid]]) { a[i] = f.x * (w[i] - f.y * b[i]) - f.z * a[i]; }
)";
using Buf = id<MTLBuffer>;
struct TermG { std::vector<GpuBlock> blocks; Buf ia, ib, ja, jb; size_t slots; };
struct SrcG { int prep; std::vector<TermG> t; Buf ptr, col, val; };
struct SecG { int n; std::vector<SrcG> src; std::vector<Buf> flip; std::vector<TermG> basis; };
struct Gpu::Impl {
    id<MTLDevice> dev; id<MTLCommandQueue> que; id<MTLComputePipelineState> gather, add, csr, step, flip; std::vector<SecG> sec; std::map<std::tuple<int, int, bool>, std::pair<Buf, int>> D; std::map<std::tuple<int, int>, MPSMatrixMultiplication*> mul; std::mutex mu; Buf G, R, W, A, B, XT, XC, YC, T;
    Buf buf(size_t bytes) { return [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared]; }
    Buf ints(const std::vector<int>& v) { Buf b = buf(v.size() * 4); memcpy(b.contents, v.data(), v.size() * 4); return b; }
    void need(Buf __strong& b, size_t bytes) { if (!b || b.length < bytes) b = buf(bytes); }
};
Gpu::Gpu() { q = new Impl; q->dev = MTLCreateSystemDefaultDevice(); q->que = [q->dev newCommandQueue]; NSError* e = nil; id<MTLLibrary> lib = [q->dev newLibraryWithSource:src options:nil error:&e]; if (!lib) { NSLog(@"%@", e); abort(); }
    auto mk = [&](NSString* s) { return [q->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:s] error:nil]; }; q->gather = mk(@"gather"); q->add = mk(@"add"); q->csr = mk(@"csr"); q->step = mk(@"step"); q->flip = mk(@"flip"); }
int Gpu::add_sector(int n, const std::vector<GpuSource>& src, const std::vector<std::vector<int>>& flip, const std::vector<GpuTerm>& basis) {
    auto term = [&](const GpuTerm& t) { TermG g; g.blocks = t.blocks; g.slots = t.state.size(); std::vector<int> ib(t.state), ja(n, -1), jb(n, -1); const std::vector<int>& out = t.out.empty() ? t.state : t.out;
        for (const auto& b : t.blocks) for (int a = 0; a < b.na; ++a) for (int e = 0; e < b.ne; ++e) { int i = (int)b.at + a * b.ne + e, nv = b.na - b.np, r = a < b.np ? a + nv : (a >= nv ? a - nv : a), m = (int)b.at + r * b.ne + e; bool odd = a >= nv; ib[i] = odd ? ~t.state[m] : t.state[m]; ja[out[i]] = i; jb[out[i]] = odd ? ~m : m; }
        g.ia = q->ints(t.state); g.ib = q->ints(ib); g.ja = q->ints(ja); g.jb = q->ints(jb); return g; };
    SecG s; s.n = n; for (const auto& u : src) { SrcG v; v.prep = u.prep; for (const auto& t : u.terms) v.t.push_back(term(t)); if (!u.col.empty()) { v.ptr = q->ints(u.ptr); v.col = q->ints(u.col); v.val = q->buf(u.col.size() * 4); } s.src.push_back(v); }
    for (const auto& f : flip) s.flip.push_back(q->ints(f)); for (const auto& t : basis) s.basis.push_back(term(t));
    q->sec.push_back(s); return (int)q->sec.size() - 1;
}
void Gpu::set_block(int op, int M, bool odd, const float* D, int m) { auto& b = q->D[{op, M, odd}]; if (!b.first) b = {q->buf((size_t)m * m * 4), m}; memcpy(b.first.contents, D, (size_t)m * m * 4); }
void Gpu::set_csr(int s, int u, const std::vector<float>& v) { memcpy(q->sec[s].src[u].val.contents, v.data(), v.size() * 4); }
void Gpu::run(int is, const float* X, float* Y, int k, int deg, double c, double h, double s0) {
    std::lock_guard<std::mutex> lock(q->mu); auto t0 = std::chrono::steady_clock::now(); const SecG& s = q->sec[is]; const size_t z = (size_t)s.n * k; size_t sl = 0; for (auto& u : s.src) for (auto& t : u.t) sl = std::max(sl, t.slots); if (!s.basis.empty()) { sl = std::max(sl, (size_t)s.n); q->need(q->XC, z * 4); q->need(q->YC, z * 4); q->need(q->T, z * 4); } if (!s.flip.empty()) q->need(q->XT, z * 4);
    q->need(q->G, sl * k * 4); q->need(q->R, sl * k * 4); q->need(q->W, z * 4); q->need(q->A, z * 4); q->need(q->B, z * 4); memcpy(q->A.contents, X, z * 4); uint32_t kk = k; id<MTLCommandBuffer> cb = nil;
    auto run2 = [&](id<MTLComputePipelineState> p, std::initializer_list<Buf> bs, size_t rows, Buf extra) { id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setComputePipelineState:p]; int i = 0; for (Buf b : bs) [e setBuffer:b offset:0 atIndex:i++]; [e setBytes:&kk length:4 atIndex:4]; if (extra) [e setBuffer:extra offset:0 atIndex:5]; [e dispatchThreads:MTLSizeMake(k, rows, 1) threadsPerThreadgroup:MTLSizeMake(std::min(k, 64), std::max(1, 512 / std::min(k, 64)), 1)]; [e endEncoding]; };
    auto gemm = [&](Buf D, int m, size_t at, int cols) { if (!m) return; auto& f = q->mul[{m, cols}]; if (!f) f = [[MPSMatrixMultiplication alloc] initWithDevice:q->dev resultRows:m resultColumns:cols interiorColumns:m];
        MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:m rowBytes:(size_t)m * 4 dataType:MPSDataTypeFloat32], *g = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:cols rowBytes:(size_t)cols * 4 dataType:MPSDataTypeFloat32];
        [f encodeToCommandBuffer:cb leftMatrix:[[MPSMatrix alloc] initWithBuffer:D descriptor:d] rightMatrix:[[MPSMatrix alloc] initWithBuffer:q->G offset:at * k * 4 descriptor:g] resultMatrix:[[MPSMatrix alloc] initWithBuffer:q->R offset:at * k * 4 descriptor:g]]; };
    auto zero = [&](Buf y) { id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder]; [e fillBuffer:y range:NSMakeRange(0, z * 4) value:0]; [e endEncoding]; };
    auto term = [&](const TermG& t, Buf x, Buf y) { run2(q->gather, {x, q->G, t.ia, t.ib}, t.slots, nil); for (auto& b : t.blocks) { int nv = b.na - b.np; gemm(q->D.at({b.op, b.M, false}).first, nv, b.at, b.ne * k); if (b.np) gemm(q->D.at({b.op, b.M, true}).first, b.np, b.at + (size_t)nv * b.ne, b.ne * k); } run2(q->add, {q->R, y, t.ja, t.jb}, s.n, nil); };
    auto apply = [&](Buf x) { zero(q->W); bool pb = !s.basis.empty(); if (pb) { zero(q->YC); zero(q->T); zero(q->XC); term(s.basis[0], x, q->T); term(s.basis[1], q->T, q->XC); }
        for (auto& u : s.src) { Buf v = u.prep == 0 ? x : u.prep == 1 ? q->XC : q->XT, y = u.prep == 1 ? q->YC : q->W; if (u.prep > 1) run2(q->flip, {x, q->XT, s.flip[u.prep - 2]}, s.n, nil); if (u.ptr) run2(q->csr, {v, y, u.ptr, u.col}, s.n, u.val); for (auto& t : u.t) term(t, v, y); }
        if (pb) { zero(q->T); term(s.basis[2], q->YC, q->T); term(s.basis[3], q->T, q->W); } };
    auto step = [&](Buf a, Buf b, float f1, float f2, float f3) { float f[4] = {f1, f2, f3, 0}; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setComputePipelineState:q->step]; [e setBuffer:a offset:0 atIndex:0]; [e setBuffer:q->W offset:0 atIndex:1]; [e setBuffer:b offset:0 atIndex:2]; [e setBytes:f length:16 atIndex:3]; [e dispatchThreads:MTLSizeMake(z, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)]; [e endEncoding]; };
    auto finish = [&] { [cb commit]; [cb waitUntilCompleted]; if (cb.error) { NSLog(@"%@", cb.error); abort(); } };
    if (deg == 0) { @autoreleasepool { cb = [q->que commandBuffer]; apply(q->A); finish(); } memcpy(Y, q->W.contents, z * 4); }
    else { Buf P = q->A, Q = q->B; double sig = s0; memset(Q.contents, 0, z * 4); // Q <- (W - c P) s0 / h, then three-term recurrence
        @autoreleasepool { cb = [q->que commandBuffer]; apply(P); step(Q, P, (float)(s0 / h), (float)c, 0); finish(); }
        for (int d = 2; d <= deg;) { @autoreleasepool { cb = [q->que commandBuffer]; for (int r = 0; r < 4 && d <= deg; ++r, ++d) { double s2 = 1 / (2 / s0 - sig); apply(Q); step(P, Q, (float)(2 * s2 / h), (float)c, (float)(sig * s2)); std::swap(P, Q); sig = s2; } finish(); } }
        memcpy(Y, Q.contents, z * 4); }
    busy += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
