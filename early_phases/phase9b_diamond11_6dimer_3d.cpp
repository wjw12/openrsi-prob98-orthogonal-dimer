// Problem 98 Phase 9B: 3D Diamond11_3D (11 dimers = 22 spins, dim_Sz0 = 705,432)
// with BOTH warm-started 4-dimer O4 AND FULL ~110,000-dim 6-dimer (2x3) gauge O6 + vertical gauge cv!
// Uses Apple Accelerate BLAS (cblas_dgemm) for blazingly fast matvec & partial trace!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase9b_diamond11_6dimer_3d.cpp -o phase9b_diamond11_6dimer_3d
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>

using Mat256 = std::array<std::array<double, 256>, 256>;
using Mat16  = std::array<std::array<double, 16>, 16>;

static Mat256 mat256_zero() { Mat256 M{}; for (auto& r : M) r.fill(0.0); return M; }
static Mat16  mat16_zero()  { Mat16  M{}; for (auto& r : M) r.fill(0.0); return M; }
static Mat256 mat256_sdot(int u, int v) {
    Mat256 M = mat256_zero();
    int mu = 1 << u, mv = 1 << v, muv = mu | mv;
    for (int s = 0; s < 256; ++s) {
        bool bu = (s & mu) != 0, bv = (s & mv) != 0;
        if (bu == bv) M[s][s] = 0.25;
        else { M[s][s] = -0.25; M[s ^ muv][s] = 0.5; }
    }
    return M;
}
static Mat16 mat16_sdot(int u, int v) {
    Mat16 M = mat16_zero();
    int mu = 1 << u, mv = 1 << v, muv = mu | mv;
    for (int s = 0; s < 16; ++s) {
        bool bu = (s & mu) != 0, bv = (s & mv) != 0;
        if (bu == bv) M[s][s] = 0.25;
        else { M[s][s] = -0.25; M[s ^ muv][s] = 0.5; }
    }
    return M;
}

struct PopTable {
    int n_bits;
    std::vector<std::vector<int>> states_by_pc;
    explicit PopTable(int nb) : n_bits(nb), states_by_pc(nb + 1) {
        for (int s = 0; s < (1 << nb); ++s) states_by_pc[__builtin_popcount(s)].push_back(s);
    }
};

struct Op12 {
    std::array<std::vector<double>, 13> blk;
    std::array<int, 13> dim{};
    void init(const PopTable& pt12) {
        for (int pc = 0; pc <= 12; ++pc) {
            dim[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
            blk[pc].assign(dim[pc] * dim[pc], 0.0);
        }
    }
    void zero() { for (int pc = 0; pc <= 12; ++pc) std::fill(blk[pc].begin(), blk[pc].end(), 0.0); }
    double norm2() const {
        double s = 0.0;
        for (int pc = 0; pc <= 12; ++pc) for (double v : blk[pc]) s += v * v;
        return s;
    }
};

struct SU2Projector12 {
    std::array<int, 7> mults = {132, 297, 275, 154, 54, 11, 1};
    std::array<std::vector<std::vector<double>>, 7> U;
    std::array<int, 13> dim_pc{};
    void load(const std::string& path, const PopTable& pt12) {
        for (int pc = 0; pc <= 12; ++pc) dim_pc[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
        std::ifstream fin(path, std::ios::binary);
        assert(fin.good());
        for (int S = 0; S <= 6; ++S) {
            U[S].resize(2 * S + 1);
            for (int M = -S; M <= S; ++M) {
                int cols = dim_pc[M + 6];
                U[S][M + S].resize(mults[S] * cols);
                fin.read(reinterpret_cast<char*>(U[S][M + S].data()), mults[S] * cols * sizeof(double));
            }
        }
        assert(fin.good());
    }
    void project_su2(Op12& op) const {
        for (int pc = 0; pc <= 12; ++pc) {
            int d = dim_pc[pc];
            auto& B = op.blk[pc];
            for (int i = 0; i < d; ++i)
                for (int j = i + 1; j < d; ++j) {
                    double v = 0.5 * (B[i * d + j] + B[j * d + i]);
                    B[i * d + j] = B[j * d + i] = v;
                }
        }
        std::array<std::vector<double>, 13> out;
        for (int pc = 0; pc <= 12; ++pc) out[pc].assign(dim_pc[pc] * dim_pc[pc], 0.0);
        std::vector<double> tmp, OS;
        for (int S = 0; S <= 6; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
            OS.assign(mult * mult, 0.0);
            for (int M = -S; M <= S; ++M) {
                int pc = M + 6, d = dim_pc[pc];
                const double* Usm = U[S][M + S].data();
                tmp.resize(mult * d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, d, 1.0, Usm, d, op.blk[pc].data(), d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d, 1.0 / nM, tmp.data(), d, Usm, d, 1.0, OS.data(), mult);
            }
            for (int i = 0; i < mult; ++i)
                for (int j = i + 1; j < mult; ++j) {
                    double v = 0.5 * (OS[i * mult + j] + OS[j * mult + i]);
                    OS[i * mult + j] = OS[j * mult + i] = v;
                }
            if (S == 0) for (int i = 0; i < mult; ++i) OS[i] = OS[i * mult] = 0.0;
            for (int M = -S; M <= S; ++M) {
                int pc = M + 6, d = dim_pc[pc];
                const double* Usm = U[S][M + S].data();
                tmp.resize(mult * d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, mult, 1.0, OS.data(), mult, Usm, d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, mult, 1.0, Usm, d, tmp.data(), d, 1.0, out[pc].data(), d);
            }
        }
        op.blk = std::move(out);
    }
};

struct Sz0Space {
    int n_spins;
    std::vector<uint32_t> states;
    std::vector<int> state_to_idx;
    std::vector<double> phi_d;
    explicit Sz0Space(int n) : n_spins(n), state_to_idx(1u << n, -1) {
        int half = n / 2;
        states.reserve(705432);
        for (uint32_t s = 0; s < (1u << n); ++s) {
            if (__builtin_popcount(s) == half) {
                state_to_idx[s] = static_cast<int>(states.size());
                states.push_back(s);
            }
        }
        int dim = static_cast<int>(states.size());
        phi_d.assign(dim, 0.0);
        int nd = n / 2;
        double inv_norm = std::pow(2.0, -0.5 * nd);
        for (int k = 0; k < dim; ++k) {
            uint32_t s = states[k];
            bool ok = true; int sign = 1;
            for (int a = 0; a < nd; ++a) {
                int b1 = (s >> (2*a)) & 1, b2 = (s >> (2*a+1)) & 1;
                if (b1 == b2) { ok = false; break; }
                if (b1 == 0) sign = -sign;
            }
            if (ok) phi_d[k] = sign * inv_norm;
        }
    }
};

struct Rect6Map22 {
    double sign = 1.0;
    std::array<std::vector<int>, 13> idx_table;
    std::array<int, 13> n_act{}, n_env{};
    void init(const Sz0Space& sp22, const PopTable& pt12, const PopTable& pt10,
              const std::array<std::pair<int, int>, 6>& rect, double sgn) {
        sign = sgn;
        std::array<int, 12> act_bits{};
        std::array<bool, 22> used{}; used.fill(false);
        for (int d = 0; d < 6; ++d) {
            int id = rect[d].first, fl = rect[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0);
            act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::array<int, 10> env_bits{};
        int ep = 0;
        for (int b = 0; b < 22; ++b) if (!used[b]) env_bits[ep++] = b;
        assert(ep == 10);
        for (int pc = 1; pc <= 11; ++pc) {
            int epc = 11 - pc;
            n_act[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
            n_env[pc] = static_cast<int>(pt10.states_by_pc[epc].size());
            idx_table[pc].resize(n_act[pc] * n_env[pc]);
            for (int a = 0; a < n_act[pc]; ++a) {
                int as = pt12.states_by_pc[pc][a];
                uint32_t base_a = 0;
                for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                for (int e = 0; e < n_env[pc]; ++e) {
                    int es = pt10.states_by_pc[epc][e];
                    uint32_t s22 = base_a;
                    for (int b = 0; b < 10; ++b) if ((es >> b) & 1) s22 |= (1u << env_bits[b]);
                    idx_table[pc][a * n_env[pc] + e] = sp22.state_to_idx[s22];
                }
            }
        }
    }
};

struct SquareEmbed {
    std::array<int, 8> bit_pos{};
    uint32_t mask_clear = 0;
    std::array<uint32_t, 256> scatter{};
    void init(const std::array<std::pair<int, int>, 4>& sq) {
        uint32_t m = 0;
        for (int d = 0; d < 4; ++d) {
            int id = sq[d].first, fl = sq[d].second;
            bit_pos[2*d] = 2*id + (fl ? 1 : 0);
            bit_pos[2*d+1] = 2*id + (fl ? 0 : 1);
            m |= (1u << bit_pos[2*d]) | (1u << bit_pos[2*d+1]);
        }
        mask_clear = ~m;
        for (int p = 0; p < 256; ++p) {
            uint32_t v = 0;
            for (int b = 0; b < 8; ++b) if ((p >> b) & 1) v |= (1u << bit_pos[b]);
            scatter[p] = v;
        }
    }
    inline int extract(uint32_t s) const {
        int p = 0; for (int b = 0; b < 8; ++b) p |= (((s >> bit_pos[b]) & 1) << b); return p;
    }
};
struct BondEmbed2 {
    std::array<int, 4> bit_pos{};
    uint32_t mask_clear = 0;
    std::array<uint32_t, 16> scatter{};
    void init(int d0, int d1) {
        bit_pos = {2*d0, 2*d0+1, 2*d1, 2*d1+1};
        uint32_t m = 0; for (int b : bit_pos) m |= (1u << b);
        mask_clear = ~m;
        for (int p = 0; p < 16; ++p) {
            uint32_t v = 0;
            for (int b = 0; b < 4; ++b) if ((p >> b) & 1) v |= (1u << bit_pos[b]);
            scatter[p] = v;
        }
    }
    inline int extract(uint32_t s) const {
        int p = 0; for (int b = 0; b < 4; ++b) p |= (((s >> bit_pos[b]) & 1) << b); return p;
    }
};
struct SparseMat256 {
    std::array<std::vector<std::pair<int, double>>, 256> rows;
    static SparseMat256 from_dense(const Mat256& M) {
        SparseMat256 sm;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            if (std::abs(M[i][j]) > 1e-13) sm.rows[i].emplace_back(j, M[i][j]);
        return sm;
    }
};
struct SparseMat16 {
    std::array<std::vector<std::pair<int, double>>, 16> rows;
    static SparseMat16 from_dense(const Mat16& M) {
        SparseMat16 sm;
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j)
            if (std::abs(M[i][j]) > 1e-13) sm.rows[i].emplace_back(j, M[i][j]);
        return sm;
    }
};

static void apply_3d_6(const Sz0Space& sp22, const std::array<SquareEmbed, 4>& sqs, const SparseMat256& sm_sq,
                       const std::array<BondEmbed2, 2>& vbonds, const SparseMat16& sm_v,
                       const std::array<Rect6Map22, 4>& rects, const Op12& O6,
                       const std::vector<double>& x, std::vector<double>& y, int n_threads = 12) {
    const int dim = static_cast<int>(sp22.states.size());
    y.assign(dim, 0.0);
    std::vector<std::thread> ts;
    int chunk = (dim + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int lo = t * chunk, hi = std::min(dim, lo + chunk);
        if (lo >= hi) break;
        ts.emplace_back([&, lo, hi]() {
            for (int k = lo; k < hi; ++k) {
                uint32_t s = sp22.states[k];
                double acc = 0.0;
                for (int q = 0; q < 4; ++q) {
                    int p = sqs[q].extract(s);
                    uint32_t base = s & sqs[q].mask_clear;
                    for (const auto& [col, val] : sm_sq.rows[p])
                        acc += val * x[sp22.state_to_idx[base | sqs[q].scatter[col]]];
                }
                for (int b = 0; b < 2; ++b) {
                    int p = vbonds[b].extract(s);
                    uint32_t base = s & vbonds[b].mask_clear;
                    for (const auto& [col, val] : sm_v.rows[p])
                        acc += val * x[sp22.state_to_idx[base | vbonds[b].scatter[col]]];
                }
                y[k] = acc;
            }
        });
    }
    for (auto& th : ts) th.join();

    std::vector<double> Xbuf, Ybuf;
    for (int r = 0; r < 4; ++r) {
        double sgn = rects[r].sign;
        for (int pc = 1; pc <= 11; ++pc) {
            int na = rects[r].n_act[pc], ne = rects[r].n_env[pc];
            const auto& tab = rects[r].idx_table[pc];
            Xbuf.resize(na * ne); Ybuf.resize(na * ne);
            for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        na, ne, na, sgn, O6.blk[pc].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
            for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
        }
    }
}

static void partial_trace_3d_6(const Sz0Space& sp22, const std::array<BondEmbed2, 2>& vbonds,
                               const std::array<Rect6Map22, 4>& rects, const std::vector<double>& v,
                               double weight, Op12& G6, Mat16& Gv) {
    std::vector<double> Vbuf;
    for (int r = 0; r < 4; ++r) {
        double w = weight * rects[r].sign;
        for (int pc = 1; pc <= 11; ++pc) {
            int na = rects[r].n_act[pc], ne = rects[r].n_env[pc];
            const auto& tab = rects[r].idx_table[pc];
            Vbuf.resize(na * ne);
            for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        na, na, ne, w, Vbuf.data(), ne, Vbuf.data(), ne, 1.0, G6.blk[pc].data(), na);
        }
    }
    static std::array<std::vector<int>, 5> pop4;
    static bool inited = false;
    if (!inited) { for (int p = 0; p < 16; ++p) pop4[__builtin_popcount(p)].push_back(p); inited = true; }
    const int dim = static_cast<int>(sp22.states.size());
    for (int k = 0; k < dim; ++k) {
        double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
        uint32_t s = sp22.states[k];
        for (int b = 0; b < 2; ++b) {
            int p = vbonds[b].extract(s), pc = __builtin_popcount(p);
            uint32_t base = s & vbonds[b].mask_clear;
            for (int p2 : pop4[pc]) Gv[p][p2] += weight * vk * v[sp22.state_to_idx[base | vbonds[b].scatter[p2]]];
        }
    }
}

static void jacobi_eigh(std::vector<std::vector<double>> A, std::vector<double>& evals,
                        std::vector<std::vector<double>>& evecs) {
    int n = static_cast<int>(A.size());
    evecs.assign(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) evecs[i][i] = 1.0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n; ++p) for (int q = p + 1; q < n; ++q) max_off = std::max(max_off, std::abs(A[p][q]));
        if (max_off < 1e-13) break;
        for (int p = 0; p < n; ++p) for (int q = p + 1; q < n; ++q) {
            double apq = A[p][q]; if (std::abs(apq) < 1e-15) continue;
            double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
            double t = (tau >= 0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
            double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
            A[p][p] -= t * apq; A[q][q] += t * apq; A[p][q] = A[q][p] = 0.0;
            for (int r = 0; r < n; ++r) {
                if (r == p || r == q) continue;
                double arp = A[r][p], arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq; A[r][q] = A[q][r] = s * arp + c * arq;
            }
            for (int r = 0; r < n; ++r) {
                double vrp = evecs[r][p], vrq = evecs[r][q];
                evecs[r][p] = c * vrp - s * vrq; evecs[r][q] = s * vrp + c * vrq;
            }
        }
    }
    evals.resize(n); for (int i = 0; i < n; ++i) evals[i] = A[i][i];
}

struct RitzResult { double lam_min; std::vector<double> evals; std::vector<std::vector<double>> vecs; };

static RitzResult lanczos_3d_6(const Sz0Space& sp22, const std::array<SquareEmbed, 4>& sqs, const SparseMat256& sm_sq,
                               const std::array<BondEmbed2, 2>& vbonds, const SparseMat16& sm_v,
                               const std::array<Rect6Map22, 4>& rects, const Op12& O6,
                               int max_iter = 45, int n_keep = 6,
                               const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
    const int dim = static_cast<int>(sp22.states.size());
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
    };
    std::vector<double> q0(dim);
    uint64_t rng = seed;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.04 * q0[i];
    }
    double ov0 = dot(q0, sp22.phi_d);
    cblas_daxpy(dim, -ov0, sp22.phi_d.data(), 1, q0.data(), 1);
    double n0 = std::sqrt(dot(q0, q0));
    cblas_dscal(dim, 1.0 / n0, q0.data(), 1);

    std::vector<std::vector<double>> qs; qs.reserve(max_iter + 1); qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);
    for (int it = 0; it < max_iter; ++it) {
        apply_3d_6(sp22, sqs, sm_sq, vbonds, sm_v, rects, O6, qs.back(), w, 12);
        double ovd = dot(w, sp22.phi_d);
        cblas_daxpy(dim, -ovd, sp22.phi_d.data(), 1, w.data(), 1);
        double a = dot(qs.back(), w); alphas.push_back(a);
        cblas_daxpy(dim, -a, qs.back().data(), 1, w.data(), 1);
        if (it > 0) cblas_daxpy(dim, -betas.back(), qs[it-1].data(), 1, w.data(), 1);
        for (const auto& qv : qs) { double c = dot(qv, w); cblas_daxpy(dim, -c, qv.data(), 1, w.data(), 1); }
        double b = std::sqrt(dot(w, w)); if (b < 1e-11) break;
        betas.push_back(b); cblas_dscal(dim, 1.0 / b, w.data(), 1); qs.push_back(w);
    }
    int m = static_cast<int>(alphas.size());
    std::vector<std::vector<double>> T(m, std::vector<double>(m, 0.0));
    for (int i = 0; i < m; ++i) { T[i][i] = alphas[i]; if (i+1 < m) T[i][i+1] = T[i+1][i] = betas[i]; }
    std::vector<double> ev; std::vector<std::vector<double>> ec;
    jacobi_eigh(T, ev, ec);
    std::vector<int> idx(m); std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return ev[a] < ev[b]; });
    int keep = std::min(n_keep, m);
    RitzResult res; res.lam_min = ev[idx[0]];
    for (int r = 0; r < keep; ++r) {
        int col = idx[r]; res.evals.push_back(ev[col]);
        std::vector<double> v(dim, 0.0);
        for (int j = 0; j < m; ++j) cblas_daxpy(dim, ec[j][col], qs[j].data(), 1, v.data(), 1);
        res.vecs.push_back(std::move(v));
    }
    return res;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    PopTable pt12(12), pt10(10);
    SU2Projector12 proj12;
    proj12.load("su2_12spin.bin", pt12);
    Sz0Space sp22(22);

    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    std::array<BondEmbed2, 2> vbonds;
    vbonds[0].init(0, 9); vbonds[1].init(0, 10);

    std::array<Rect6Map22, 4> rects;
    rects[0].init(sp22, pt12, pt10, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
    rects[1].init(sp22, pt12, pt10, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
    rects[2].init(sp22, pt12, pt10, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
    rects[3].init(sp22, pt12, pt10, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);
    std::cout << "Initialized Diamond11_3D + Rect6Map22 in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s" << std::endl;

    Mat256 H_pt_sq = mat256_sdot(0, 1);
    for (int i = 0; i < 256; ++i) H_pt_sq[i][i] += 0.75;
    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_pt_sq[i][j] *= 0.25;

    Mat256 H_tri_sq = mat256_zero();
    auto add_sdot = [&](int u, int v, double c) {
        Mat256 m = mat256_sdot(u, v);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_tri_sq[i][j] += c * m[i][j];
    };
    add_sdot(1, 2, 0.125); add_sdot(1, 3, 0.125);
    add_sdot(3, 4, 0.125); add_sdot(3, 5, 0.125);
    add_sdot(4, 6, 0.125); add_sdot(4, 7, 0.125);
    add_sdot(6, 0, 0.125); add_sdot(6, 1, 0.125);

    const double h_val = 0.09;
    Mat16 H_vert_base = mat16_zero();
    for (int a = 0; a < 2; ++a) for (int b = 2; b < 4; ++b) {
        Mat16 m = mat16_sdot(a, b);
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) H_vert_base[i][j] += 0.5 * h_val * m[i][j];
    }
    Mat16 vg_b0 = mat16_zero();
    {
        Mat16 pt0 = mat16_sdot(0, 1), pt1 = mat16_sdot(2, 3);
        double n2 = 0.0;
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) { vg_b0[i][j] = pt1[i][j] - pt0[i][j]; n2 += vg_b0[i][j]*vg_b0[i][j]; }
        double n0 = std::sqrt(n2);
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) vg_b0[i][j] /= n0;
    }

    // Warm-start O4 and cv from diamond11_best_O.bin (already positive at g=0.6000, h=0.09!)
    Mat256 O4 = mat256_zero();
    double cv = 0.0;
    {
        std::ifstream fin("diamond11_best_O.bin", std::ios::binary);
        assert(fin.good());
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        fin.read(reinterpret_cast<char*>(&cv), sizeof(double));
    }
    Op12 O6; O6.init(pt12);

    for (double g_test : {0.605, 0.610, 0.615, 0.620, 0.625, 0.630}) {
        std::cout << "\n=== PHASE 9B (3D Diamond11_3D + FULL O6, h=0.09) g = " << g_test << " ===" << std::endl;
        Mat256 M_sq = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            M_sq[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + O4[i][j];
        SparseMat256 sm_sq = SparseMat256::from_dense(M_sq);

        Op12 vel = O6; vel.zero();
        Op12 best_O6 = O6;
        double vel_cv = 0.0, best_cv = cv;
        std::vector<double> warm_v0;
        double best_lam = -1e9;
        double step_scale = 0.5;
        int no_imp = 0;

        for (int step = 1; step <= 70; ++step) {
            Mat16 Mv = H_vert_base;
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) Mv[i][j] += cv * vg_b0[i][j];
            SparseMat16 sm_v = SparseMat16::from_dense(Mv);

            auto ritz = lanczos_3d_6(sp22, sqs, sm_sq, vbonds, sm_v, rects, O6, 45, 6, warm_v0.empty() ? nullptr : &warm_v0);
            warm_v0 = ritz.vecs[0];
            bool new_best = false;
            if (ritz.lam_min > best_lam + 1e-7) { best_lam = ritz.lam_min; best_O6 = O6; best_cv = cv; no_imp = 0; new_best = true; }
            else no_imp++;

            if (step == 1 || step % 10 == 0 || ritz.lam_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  step " << std::setw(2) << step << ": lam45=" << std::scientific << ritz.lam_min
                          << " (best=" << best_lam << ")" << std::fixed
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (new_best && best_lam > 4e-4) {
                auto ver = lanczos_3d_6(sp22, sqs, sm_sq, vbonds, sm_v, rects, best_O6, 75, 2, nullptr, 987654321ULL);
                std::cout << "  >>> COLD-75 VERIFY at g=" << g_test << ", h=0.09: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
                if (ver.lam_min > 1e-4) {
                    std::cout << "  >>> CONFIRMED 3D Diamond11+O6 COLD-75 POSITIVE AT g=" << g_test << ", h=0.09!! <<<" << std::endl;
                    O6 = best_O6; cv = best_cv;
                    // Save checkpoint!
                    std::ofstream fout("diamond11_O6_best.bin", std::ios::binary);
                    fout.write(reinterpret_cast<const char*>(&g_test), sizeof(double));
                    fout.write(reinterpret_cast<const char*>(&cv), sizeof(double));
                    for (int pc = 0; pc <= 12; ++pc)
                        fout.write(reinterpret_cast<const char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
                    break;
                }
            }

            double beta = std::min(500.0, std::max(80.0, 2.0 / std::max(1e-3, -ritz.lam_min)));
            std::vector<double> w(ritz.evals.size());
            double sw = 0.0;
            for (size_t r = 0; r < ritz.evals.size(); ++r) {
                double d = ritz.evals[r] - ritz.lam_min;
                w[r] = (d * beta < 30.0) ? std::exp(-beta * d) : 0.0; sw += w[r];
            }
            for (double& wi : w) wi /= sw;

            Op12 G6; G6.init(pt12);
            Mat16 Gv = mat16_zero();
            for (size_t r = 0; r < w.size(); ++r) if (w[r] > 1e-4)
                partial_trace_3d_6(sp22, vbonds, rects, ritz.vecs[r], w[r], G6, Gv);
            proj12.project_su2(G6);
            double gv = 0.0;
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) gv += Gv[i][j] * vg_b0[i][j];

            double gn2 = G6.norm2() + gv * gv;
            if (gn2 < 1e-18) break;
            double target = std::max(2e-3, best_lam + 2e-3);
            double polyak = step_scale * (target - ritz.lam_min) / gn2;
            double gn = std::sqrt(gn2);
            double max_d = std::max(0.01, 1.5 * std::abs(ritz.lam_min));
            if (polyak * gn > max_d) polyak = max_d / gn;

            for (int pc = 0; pc <= 12; ++pc) {
                int n = static_cast<int>(O6.blk[pc].size());
                for (int i = 0; i < n; ++i) {
                    vel.blk[pc][i] = 0.45 * vel.blk[pc][i] + polyak * G6.blk[pc][i];
                    O6.blk[pc][i] += vel.blk[pc][i];
                }
            }
            vel_cv = 0.45 * vel_cv + polyak * gv;
            cv += vel_cv;

            if (no_imp >= 12) {
                step_scale *= 0.6; O6 = best_O6; cv = best_cv; vel.zero(); vel_cv = 0.0; no_imp = 0;
                if (step_scale < 0.02) break;
            }
        }
        Mat16 Mv = H_vert_base;
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) Mv[i][j] += best_cv * vg_b0[i][j];
        auto ver = lanczos_3d_6(sp22, sqs, sm_sq, vbonds, SparseMat16::from_dense(Mv), rects, best_O6, 75, 2, nullptr, 987654321ULL);
        std::cout << "  END g=" << g_test << ", h=0.09 COLD-75: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
        O6 = best_O6; cv = best_cv;
        if (ver.lam_min < 0) break;
    }
    return 0;
}
