// Problem 98 Phase 9C: 3D Diamond11_3D (11 dimers = 22 spins, dim_Sz0 = 705,432)
// JOINTLY optimizing UNFROZEN O4 + FULL O6 + FULL 2-dimer antisymmetric vertical gauge Vv!
// Warm-starts from diamond11_best_O.bin (O4) + diamond11_O6_best.bin (O6, cv) at g=0.605.
// Also prints X-ray eigenvector diagnostics (<PT0>, <PT9+PT10>, <H_vert>, <H_2D>)!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase9c_diamond11_joint_3d.cpp -o phase9c_diamond11_joint_3d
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
static double mat256_norm2(const Mat256& A) {
    double s = 0.0;
    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) s += A[i][j] * A[i][j];
    return s;
}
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

struct SU2Projector8 {
    std::vector<double> U;
    std::array<int, 5> mults = {14, 28, 20, 7, 1};
    std::array<int, 5> offsets{};
    std::array<int, 256> r90{}, r180{}, r270{};
    void load(const std::string& path) {
        U.resize(256 * 256);
        std::ifstream fin(path, std::ios::binary); assert(fin.good());
        fin.read(reinterpret_cast<char*>(U.data()), 256 * 256 * sizeof(double));
        int pos = 0;
        for (int S = 0; S < 5; ++S) { offsets[S] = pos; pos += (2 * S + 1) * mults[S]; }
        int src_slot[4] = {1, 2, 3, 0}, src_flip[4] = {0, 1, 0, 1};
        for (int s = 0; s < 256; ++s) {
            int ns = 0;
            for (int d = 0; d < 4; ++d) {
                int od = src_slot[d], b0 = (s >> (2*od)) & 1, b1 = (s >> (2*od+1)) & 1;
                if (src_flip[d]) std::swap(b0, b1);
                if (b0) ns |= (1 << (2*d));
                if (b1) ns |= (1 << (2*d+1));
            }
            r90[s] = ns;
        }
        for (int s = 0; s < 256; ++s) r180[s] = r90[r90[s]];
        for (int s = 0; s < 256; ++s) r270[s] = r90[r180[s]];
    }
    Mat256 project_c4_traceless(const Mat256& Min) const {
        std::vector<double> M(256 * 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            M[i * 256 + j] = 0.5 * (Min[i][j] + Min[j][i]);
        std::vector<double> tmp(256 * 256, 0.0), Mout(256 * 256, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, U.data(), 256, M.data(), 256, 0.0, tmp.data(), 256);
        for (int S = 0; S < 5; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
            std::vector<double> OS(mult * mult, 0.0), B(mult * 256, 0.0);
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, 256, 1.0 / nM, &tmp[r0 * 256], 256, &U[r0 * 256], 256, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a; b < mult; ++b)
                OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, 256, mult, 1.0, OS.data(), mult, &U[r0 * 256], 256, 0.0, B.data(), 256);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, mult, 1.0, &U[r0 * 256], 256, B.data(), 256, 1.0, Mout.data(), 256);
            }
        }
        Mat256 out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i][j] = Mout[i * 256 + j] - 0.25 * (Mout[i * 256 + j] + Mout[r90[i] * 256 + r90[j]] + Mout[r180[i] * 256 + r180[j]] + Mout[r270[i] * 256 + r270[j]]);
        return out;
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
        std::ifstream fin(path, std::ios::binary); assert(fin.good());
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
            int d = dim_pc[pc]; auto& B = op.blk[pc];
            for (int i = 0; i < d; ++i) for (int j = i + 1; j < d; ++j) {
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
            for (int i = 0; i < mult; ++i) for (int j = i + 1; j < mult; ++j) {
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

// Build orthonormal basis for ALL antisymmetric SU(2)-invariant 2-dimer operators (annihilating |ss>)
static std::vector<Mat16> build_vert_gauge_basis() {
    // Basis of 16 states: bits 0,1 = dimer 0; bits 2,3 = dimer 1
    // Singlets and triplets:
    // |s> = (|01> - |10>)/sqrt(2), |t+>=|11>, |t0>=(|01>+|10>)/sqrt(2), |t->=|00>
    std::array<std::array<double, 4>, 4> D = {{{{0, 1/std::sqrt(2.0), -1/std::sqrt(2.0), 0}},
                                               {{0, 0, 0, 1}},
                                               {{0, 1/std::sqrt(2.0),  1/std::sqrt(2.0), 0}},
                                               {{1, 0, 0, 0}}}};
    auto ket = [&](int a, int b) {
        std::array<double, 16> v{}; v.fill(0.0);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) v[i + 4 * j] = D[a][i] * D[b][j];
        return v;
    };
    // S=1 states for M = +1, 0, -1:
    // |st, M>, |ts, M>, |tt_1, M>
    // M=+1: |st+>, |t+s>, (|t+t0> - |t0t+>)/sqrt(2)
    // M=0:  |st0>, |t0s>, (|t+t-> - |t-t+>)/sqrt(2)
    // M=-1: |st->, |t-s>, (|t0t-> - |t-t0>)/sqrt(2)
    std::array<std::array<double, 16>, 3> st, ts, tt1;
    st[0] = ket(0, 1); ts[0] = ket(1, 0);
    st[1] = ket(0, 2); ts[1] = ket(2, 0);
    st[2] = ket(0, 3); ts[2] = ket(3, 0);
    auto sub = [](const std::array<double, 16>& a, const std::array<double, 16>& b) {
        std::array<double, 16> c{};
        for (int i = 0; i < 16; ++i) c[i] = (a[i] - b[i]) / std::sqrt(2.0);
        return c;
    };
    tt1[0] = sub(ket(1, 2), ket(2, 1));
    tt1[1] = sub(ket(1, 3), ket(3, 1));
    tt1[2] = sub(ket(2, 3), ket(3, 2));

    // Op 0: sum_M (|st,M><st,M| - |ts,M><ts,M|) = PT_1 - PT_0
    // Op 1: sum_M ((|st,M> + |ts,M>)<tt1,M| + h.c.)
    Mat16 B0 = mat16_zero(), B1 = mat16_zero();
    for (int m = 0; m < 3; ++m) {
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) {
            B0[i][j] += st[m][i] * st[m][j] - ts[m][i] * ts[m][j];
            double sym = (st[m][i] + ts[m][i]) / std::sqrt(2.0);
            double symj = (st[m][j] + ts[m][j]) / std::sqrt(2.0);
            B1[i][j] += sym * tt1[m][j] + tt1[m][i] * symj;
        }
    }
    auto norm_mat = [](Mat16& M) {
        double n2 = 0.0;
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) n2 += M[i][j] * M[i][j];
        double n = std::sqrt(n2);
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) M[i][j] /= n;
    };
    norm_mat(B0); norm_mat(B1);
    return {B0, B1};
}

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

static void partial_trace_all(const Sz0Space& sp22, const std::array<SquareEmbed, 4>& sqs,
                              const std::array<BondEmbed2, 2>& vbonds,
                              const std::array<Rect6Map22, 4>& rects, const std::vector<double>& v,
                              double weight, Mat256& G4, Op12& G6, Mat16& Gv, int n_threads = 12) {
    // O6 partial trace via BLAS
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
    // O4 and Vv partial trace in parallel
    static std::array<std::vector<int>, 9> pop8;
    static std::array<std::vector<int>, 5> pop4;
    static bool inited = false;
    if (!inited) {
        for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p);
        for (int p = 0; p < 16; ++p) pop4[__builtin_popcount(p)].push_back(p);
        inited = true;
    }
    const int dim = static_cast<int>(sp22.states.size());
    std::vector<Mat256> loc4(n_threads, mat256_zero());
    std::vector<Mat16> locv(n_threads, mat16_zero());
    std::vector<std::thread> ts;
    int chunk = (dim + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int lo = t * chunk, hi = std::min(dim, lo + chunk);
        if (lo >= hi) break;
        ts.emplace_back([&, t, lo, hi]() {
            auto& R4 = loc4[t]; auto& Rv = locv[t];
            for (int k = lo; k < hi; ++k) {
                double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                uint32_t s = sp22.states[k];
                for (int q = 0; q < 4; ++q) {
                    int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                    uint32_t base = s & sqs[q].mask_clear;
                    for (int p2 : pop8[pc]) R4[p][p2] += weight * vk * v[sp22.state_to_idx[base | sqs[q].scatter[p2]]];
                }
                for (int b = 0; b < 2; ++b) {
                    int p = vbonds[b].extract(s), pc = __builtin_popcount(p);
                    uint32_t base = s & vbonds[b].mask_clear;
                    for (int p2 : pop4[pc]) Rv[p][p2] += weight * vk * v[sp22.state_to_idx[base | vbonds[b].scatter[p2]]];
                }
            }
        });
    }
    for (auto& th : ts) th.join();
    for (int t = 0; t < n_threads; ++t) {
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) G4[i][j] += loc4[t][i][j];
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) Gv[i][j] += locv[t][i][j];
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

static void print_diagnostics(const Sz0Space& sp22, const std::array<BondEmbed2, 2>& vbonds,
                              const Mat16& H_vert_base, const std::vector<double>& v) {
    const int dim = static_cast<int>(sp22.states.size());
    auto pt_exp = [&](int d) {
        int b0 = 2*d, b1 = 2*d+1, m01 = (1<<b0)|(1<<b1);
        double e = 0.0;
        for (int k = 0; k < dim; ++k) {
            uint32_t s = sp22.states[k];
            bool u0 = (s >> b0) & 1, u1 = (s >> b1) & 1;
            if (u0 == u1) e += v[k] * v[k];
            else e += 0.5 * v[k] * (v[k] + v[sp22.state_to_idx[s ^ m01]]);
        }
        return e;
    };
    double pt0 = pt_exp(0), pt9 = pt_exp(9), pt10 = pt_exp(10);
    SparseMat16 smv = SparseMat16::from_dense(H_vert_base);
    double hv = 0.0;
    for (int k = 0; k < dim; ++k) {
        double vk = v[k]; uint32_t s = sp22.states[k];
        for (int b = 0; b < 2; ++b) {
            int p = vbonds[b].extract(s);
            uint32_t base = s & vbonds[b].mask_clear;
            for (const auto& [col, val] : smv.rows[p])
                hv += vk * val * v[sp22.state_to_idx[base | vbonds[b].scatter[col]]];
        }
    }
    std::cout << "    [X-ray] <PT0>=" << std::setprecision(4) << pt0
              << " <PT9>=" << pt9 << " <PT10>=" << pt10
              << " <H_vert_raw>=" << hv << std::setprecision(6) << std::endl;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    PopTable pt12(12), pt10(10);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);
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
    auto vg_basis = build_vert_gauge_basis(); // 2 orthonormal antisymmetric SU(2)-inv matrices!

    // Load warm-start O4 from diamond11_best_O.bin and O6, cv from diamond11_O6_best.bin
    Mat256 O4 = mat256_zero();
    {
        std::ifstream fin("diamond11_best_O.bin", std::ios::binary); assert(fin.good());
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        O4 = proj8.project_c4_traceless(O4);
    }
    Op12 O6; O6.init(pt12);
    std::array<double, 2> cv = {0.0, 0.0};
    {
        std::ifstream fin("diamond11_O6_best.bin", std::ios::binary); assert(fin.good());
        double g_saved = 0.0;
        fin.read(reinterpret_cast<char*>(&g_saved), sizeof(double));
        fin.read(reinterpret_cast<char*>(&cv[0]), sizeof(double));
        for (int pc = 0; pc <= 12; ++pc)
            fin.read(reinterpret_cast<char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
        std::cout << "Loaded warm-start from g=" << g_saved << ", cv0=" << cv[0] << std::endl;
    }

    for (double g_test : {0.610, 0.615, 0.620, 0.625, 0.630}) {
        std::cout << "\n=== PHASE 9C (3D Diamond11_3D JOINT UNFROZEN O4+O6+Vv2, h=0.09) g = " << g_test << " ===" << std::endl;
        Mat256 vel4 = mat256_zero(), best_O4 = O4;
        Op12 vel6 = O6; vel6.zero();
        Op12 best_O6 = O6;
        std::array<double, 2> vel_cv = {0.0, 0.0}, best_cv = cv;
        std::vector<double> warm_v0;
        double best_lam = -1e9, step_scale = 0.5;
        int no_imp = 0;

        for (int step = 1; step <= 80; ++step) {
            Mat256 M_sq = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M_sq[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + O4[i][j];
            SparseMat256 sm_sq = SparseMat256::from_dense(M_sq);

            Mat16 Mv = H_vert_base;
            for (int m = 0; m < 2; ++m)
                for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) Mv[i][j] += cv[m] * vg_basis[m][i][j];
            SparseMat16 sm_v = SparseMat16::from_dense(Mv);

            auto ritz = lanczos_3d_6(sp22, sqs, sm_sq, vbonds, sm_v, rects, O6, 45, 6, warm_v0.empty() ? nullptr : &warm_v0);
            warm_v0 = ritz.vecs[0];
            bool new_best = false;
            if (ritz.lam_min > best_lam + 1e-7) {
                best_lam = ritz.lam_min; best_O4 = O4; best_O6 = O6; best_cv = cv; no_imp = 0; new_best = true;
            } else no_imp++;

            if (step == 1 || step % 15 == 0 || ritz.lam_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  step " << std::setw(2) << step << ": lam45=" << std::scientific << ritz.lam_min
                          << " (best=" << best_lam << ")" << std::fixed
                          << " cv=(" << cv[0] << "," << cv[1] << ")"
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
                if (step == 1 || step == 75) print_diagnostics(sp22, vbonds, H_vert_base, ritz.vecs[0]);
            }
            if (new_best && best_lam > 4e-4) {
                auto ver = lanczos_3d_6(sp22, sqs, sm_sq, vbonds, sm_v, rects, best_O6, 75, 2, nullptr, 987654321ULL);
                std::cout << "  >>> COLD-75 VERIFY at g=" << g_test << ", h=0.09: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
                if (ver.lam_min > 1e-4) {
                    std::cout << "  >>> CONFIRMED 3D Diamond11 JOINT COLD-75 POSITIVE AT g=" << g_test << ", h=0.09!! <<<" << std::endl;
                    O4 = best_O4; O6 = best_O6; cv = best_cv;
                    std::ofstream fout("diamond11_joint_best.bin", std::ios::binary);
                    fout.write(reinterpret_cast<const char*>(&g_test), sizeof(double));
                    fout.write(reinterpret_cast<const char*>(cv.data()), 2 * sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(O4[i].data()), 256 * sizeof(double));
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

            Mat256 G4 = mat256_zero();
            Op12 G6; G6.init(pt12);
            Mat16 Gv = mat16_zero();
            for (size_t r = 0; r < w.size(); ++r) if (w[r] > 1e-4)
                partial_trace_all(sp22, sqs, vbonds, rects, ritz.vecs[r], w[r], G4, G6, Gv, 12);
            G4 = proj8.project_c4_traceless(G4);
            proj12.project_su2(G6);
            std::array<double, 2> gcv = {0.0, 0.0};
            for (int m = 0; m < 2; ++m)
                for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) gcv[m] += Gv[i][j] * vg_basis[m][i][j];

            double gn2 = mat256_norm2(G4) + G6.norm2() + gcv[0]*gcv[0] + gcv[1]*gcv[1];
            if (gn2 < 1e-18) break;
            double target = std::max(2e-3, best_lam + 2e-3);
            double polyak = step_scale * (target - ritz.lam_min) / gn2;
            double gn = std::sqrt(gn2);
            double max_d = std::max(0.01, 1.5 * std::abs(ritz.lam_min));
            if (polyak * gn > max_d) polyak = max_d / gn;

            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                vel4[i][j] = 0.45 * vel4[i][j] + polyak * G4[i][j];
                O4[i][j] += vel4[i][j];
            }
            for (int pc = 0; pc <= 12; ++pc) {
                int n = static_cast<int>(O6.blk[pc].size());
                for (int i = 0; i < n; ++i) {
                    vel6.blk[pc][i] = 0.45 * vel6.blk[pc][i] + polyak * G6.blk[pc][i];
                    O6.blk[pc][i] += vel6.blk[pc][i];
                }
            }
            for (int m = 0; m < 2; ++m) {
                vel_cv[m] = 0.45 * vel_cv[m] + polyak * gcv[m];
                cv[m] += vel_cv[m];
            }

            if (no_imp >= 14) {
                step_scale *= 0.6; O4 = best_O4; O6 = best_O6; cv = best_cv;
                vel4 = mat256_zero(); vel6.zero(); vel_cv = {0.0, 0.0}; no_imp = 0;
                if (step_scale < 0.02) break;
            }
        }
        Mat256 M_sq = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            M_sq[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + best_O4[i][j];
        Mat16 Mv = H_vert_base;
        for (int m = 0; m < 2; ++m)
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) Mv[i][j] += best_cv[m] * vg_basis[m][i][j];
        auto ver = lanczos_3d_6(sp22, sqs, SparseMat256::from_dense(M_sq), vbonds, SparseMat16::from_dense(Mv), rects, best_O6, 75, 2, nullptr, 987654321ULL);
        std::cout << "  END g=" << g_test << ", h=0.09 COLD-75: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
        print_diagnostics(sp22, vbonds, H_vert_base, ver.vecs[0]);
        O4 = best_O4; O6 = best_O6; cv = best_cv;
        if (ver.lam_min < 0) break;
    }
    return 0;
}
