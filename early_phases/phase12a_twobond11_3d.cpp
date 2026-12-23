// Problem 98 Phase 12A: 3D TwoBond11_3D (11 dimers = 22 spins, dim_Sz0 = 705,432)
// C_diamond9 on z=0 (dimers 0..8) + adjacent pair 9=(0,0,+1), 10=(1,0,+1) on z=+1!
// Eliminates the -3 spin-1 trimer of Diamond11_3D AND enables:
//   1) Joint unfrozen 4-dimer C4-traceless gauge O4
//   2) Full 6-dimer 2x3 gauge O6 (+1,+1,-1,-1)
//   3) Full 2-dimer vertical gauge Vv(0,9) - Vv(1,10) + 1-dimer c9*(PT9-PT0) + c10*(PT10-PT0)
//   4) Full 2-dimer interlayer 2D-triangle transfer gauge W2(10->9) - W2(0->1)
// Exact zero-sum over all (x,y,z) and +/-x (+/-y) reflections on every even periodic box >= (6,6,4)!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase12a_twobond11_3d.cpp -o phase12a_twobond11_3d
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
static double mat16_norm2(const Mat16& A) {
    double s = 0.0;
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) s += A[i][j] * A[i][j];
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
static Mat16 mat16_mul(const Mat16& A, const Mat16& B) {
    Mat16 C = mat16_zero();
    for (int i = 0; i < 16; ++i)
        for (int k = 0; k < 16; ++k) if (std::abs(A[i][k]) > 1e-16)
            for (int j = 0; j < 16; ++j) C[i][j] += A[i][k] * B[k][j];
    return C;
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

struct SU2Projector8 {
    Mat256 U{};
    std::array<int, 5> mults = {14, 28, 20, 7, 1};
    std::array<int, 5> offsets{};
    std::array<int, 256> r90{}, r180{}, r270{};

    void load(const std::string& path) {
        std::ifstream fin(path, std::ios::binary);
        assert(fin.good());
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(U[i].data()), 256 * sizeof(double));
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

    Mat256 project_su2(const Mat256& Min) const {
        Mat256 M = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) M[i][j] = 0.5*(Min[i][j] + Min[j][i]);
        Mat256 tmp = mat256_zero();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, &U[0][0], 256, &M[0][0], 256, 0.0, &tmp[0][0], 256);
        Mat256 Mout = mat256_zero();
        for (int S = 0; S < 5; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
            std::vector<double> OS(mult * mult, 0.0), B(mult * 256, 0.0);
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, 256, 1.0 / nM, &tmp[r0][0], 256, &U[r0][0], 256, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a)
                for (int b = a; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, 256, mult, 1.0, OS.data(), mult, &U[r0][0], 256, 0.0, B.data(), 256);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, mult, 1.0, &U[r0][0], 256, B.data(), 256, 1.0, &Mout[0][0], 256);
            }
        }
        return Mout;
    }

    Mat256 project_c4_traceless(const Mat256& Min) const {
        Mat256 M = project_su2(Min);
        Mat256 A = mat256_zero();
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j)
                A[i][j] = 0.25 * (M[i][j] + M[r90[i]][r90[j]] + M[r180[i]][r180[j]] + M[r270[i]][r270[j]]);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) M[i][j] -= A[i][j];
        return M;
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

// Build orthonormal basis of SU(2)-invariant 2-dimer operators annihilating |Phi_D>_2
// For vertical bonds (symmetric under spin swap on EACH dimer): 4 basis ops:
//   PT0, PT1, PT0*PT1, T0.T1, (T0.T1)^2 -> wait: PT0*PT1 is spanned by {1, T0.T1, (T0.T1)^2} on S0=S1=1!
//   Actually on 2 dimers, dim(SU2-inv symmetric, annihilating |s,s>) with dimer spin-swap symmetry is 5:
//   |t,s><t,s|, |s,t><s,t|, P_{tt,S=0}, P_{tt,S=1}, P_{tt,S=2}!
// For 2D triangle pairs (a -> b, spin a1 connected to b0,b1; symmetric under b0<->b1):
//   We include ALL 10 SU(2)-invariant symmetric operators on 4 spins annihilating |s,s>
//   (actually 4 spins has SU(2) mults: S=0: 2, S=1: 3, S=2: 1 -> 3+6+1 = 10 symmetric ops,
//    minus 2 for annihilating |s,s> in S=0 => 8 basis ops!).
struct Basis16 {
    std::vector<Mat16> ops;
    void add_gs(Mat16 M) {
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) M[i][j] = 0.5*(M[i][j] + M[j][i]);
        for (const auto& B : ops) {
            double c = 0.0;
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) c += M[i][j] * B[i][j];
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) M[i][j] -= c * B[i][j];
        }
        double n = std::sqrt(mat16_norm2(M));
        if (n > 1e-8) {
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) M[i][j] /= n;
            ops.push_back(M);
        }
    }
    Mat16 project(const Mat16& M) const {
        Mat16 out = mat16_zero();
        for (const auto& B : ops) {
            double c = 0.0;
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) c += M[i][j] * B[i][j];
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) out[i][j] += c * B[i][j];
        }
        return out;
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
    void init(int d0, int fl0, int d1, int fl1) {
        bit_pos = {2*d0 + (fl0?1:0), 2*d0 + (fl0?0:1), 2*d1 + (fl1?1:0), 2*d1 + (fl1?0:1)};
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

static void apply_twobond11(const Sz0Space& sp22,
                            const std::array<SquareEmbed, 4>& sqs, const SparseMat256& sm_sq,
                            const std::array<BondEmbed2, 4>& bonds, const std::array<SparseMat16, 4>& sm_b,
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
                for (int b = 0; b < 4; ++b) {
                    int p = bonds[b].extract(s);
                    uint32_t base = s & bonds[b].mask_clear;
                    for (const auto& [col, val] : sm_b[b].rows[p])
                        acc += val * x[sp22.state_to_idx[base | bonds[b].scatter[col]]];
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

static void partial_trace_all(const Sz0Space& sp22,
                              const std::array<SquareEmbed, 4>& sqs,
                              const std::array<BondEmbed2, 4>& bonds,
                              const std::array<Rect6Map22, 4>& rects,
                              const std::vector<double>& v, double weight,
                              Mat256& G4, Op12& G6, std::array<Mat16, 4>& Gb, int n_threads = 12) {
    // 6-dimer BLAS partial trace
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
    static std::array<std::vector<int>, 9> pop8;
    static std::array<std::vector<int>, 5> pop4;
    static bool inited = false;
    if (!inited) {
        for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p);
        for (int p = 0; p < 16; ++p)  pop4[__builtin_popcount(p)].push_back(p);
        inited = true;
    }
    const int dim = static_cast<int>(sp22.states.size());
    std::vector<Mat256> loc4(n_threads, mat256_zero());
    std::vector<std::array<Mat16, 4>> locb(n_threads);
    for (int t = 0; t < n_threads; ++t) for (int b = 0; b < 4; ++b) locb[t][b] = mat16_zero();
    std::vector<std::thread> ts;
    int chunk = (dim + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int lo = t * chunk, hi = std::min(dim, lo + chunk);
        if (lo >= hi) break;
        ts.emplace_back([&, t, lo, hi]() {
            auto& R4 = loc4[t];
            auto& Rb = locb[t];
            for (int k = lo; k < hi; ++k) {
                double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                double wvk = weight * vk;
                uint32_t s = sp22.states[k];
                for (int q = 0; q < 4; ++q) {
                    int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                    uint32_t base = s & sqs[q].mask_clear;
                    for (int p2 : pop8[pc]) R4[p][p2] += wvk * v[sp22.state_to_idx[base | sqs[q].scatter[p2]]];
                }
                for (int b = 0; b < 4; ++b) {
                    int p = bonds[b].extract(s), pc = __builtin_popcount(p);
                    uint32_t base = s & bonds[b].mask_clear;
                    for (int p2 : pop4[pc]) Rb[b][p][p2] += wvk * v[sp22.state_to_idx[base | bonds[b].scatter[p2]]];
                }
            }
        });
    }
    for (auto& th : ts) th.join();
    for (int t = 0; t < n_threads; ++t) {
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) G4[i][j] += loc4[t][i][j];
        for (int b = 0; b < 4; ++b)
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) Gb[b][i][j] += locb[t][b][i][j];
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

static RitzResult lanczos_tb11(const Sz0Space& sp22,
                               const std::array<SquareEmbed, 4>& sqs, const SparseMat256& sm_sq,
                               const std::array<BondEmbed2, 4>& bonds, const std::array<SparseMat16, 4>& sm_b,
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
        apply_twobond11(sp22, sqs, sm_sq, bonds, sm_b, rects, O6, qs.back(), w, 12);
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
    SU2Projector8 proj8;   proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);
    Sz0Space sp22(22);

    // 4 squares of C_diamond9 on z=0
    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    // 4 bond embeddings for TwoBond11_3D:
    //   bonds[0]: vertical (0, 9)   [carries 0.5*h*T0.T9 + Vv + c9*(PT9 - PT0)]
    //   bonds[1]: vertical (1, 10)  [carries 0.5*h*T1.T10 - Vv + c10*(PT10 - PT1)]
    //   bonds[2]: 2D triangle (0 -> 1): spin 1 of dimer 0 connects to dimer 1 -> (-W2)
    //   bonds[3]: 2D triangle (10 -> 9): spin 0 of dimer 10 (flipped so it's spin 1 in local frame!) connects to dimer 9 -> (+W2)
    std::array<BondEmbed2, 4> bonds;
    bonds[0].init(0, 0, 9, 0);
    bonds[1].init(1, 0, 10, 0);
    bonds[2].init(0, 0, 1, 0);   // local (0,1) -> (2,3), triangle is S_1 . (S_2 + S_3)
    bonds[3].init(10, 1, 9, 0);  // flipped 10 so spin 0 of 10 is local spin 1 -> S_{10,0} . T_9!

    // 4 rectangles of C_diamond9 on z=0
    std::array<Rect6Map22, 4> rects;
    rects[0].init(sp22, pt12, pt10, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
    rects[1].init(sp22, pt12, pt10, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
    rects[2].init(sp22, pt12, pt10, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
    rects[3].init(sp22, pt12, pt10, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);

    // Build orthonormal bases for vertical gauge Vv and 2D triangle transfer gauge W2!
    Mat16 pt0 = mat16_sdot(0, 1), pt1 = mat16_sdot(2, 3);
    for (int i = 0; i < 16; ++i) { pt0[i][i] += 0.75; pt1[i][i] += 0.75; }
    Mat16 tdot = mat16_zero();
    for (int a = 0; a < 2; ++a) for (int b = 2; b < 4; ++b) {
        Mat16 m = mat16_sdot(a, b);
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) tdot[i][j] += m[i][j];
    }
    Mat16 pt0pt1 = mat16_mul(pt0, pt1);
    Mat16 tdot2 = mat16_mul(tdot, tdot);

    // Vertical bond gauge Vv: symmetric under spin swap on dimer 0 and spin swap on dimer 1, annihilates |s,s>
    Basis16 basis_Vv;
    basis_Vv.add_gs(pt0);
    basis_Vv.add_gs(pt1);
    basis_Vv.add_gs(pt0pt1);
    basis_Vv.add_gs(tdot);
    basis_Vv.add_gs(tdot2);
    // 2D triangle transfer gauge W2: symmetric under spin swap on dimer 1 (b0<->b1), SU(2)-invariant, annihilates |s,s>
    // Also includes S_1.T_1 and S_0.T_1 and products with PT0, PT1!
    Mat16 s1_t1 = mat16_zero(), s0_t1 = mat16_zero();
    for (int b = 2; b < 4; ++b) {
        Mat16 m1 = mat16_sdot(1, b), m0 = mat16_sdot(0, b);
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) { s1_t1[i][j] += m1[i][j]; s0_t1[i][j] += m0[i][j]; }
    }
    Basis16 basis_W2;
    basis_W2.add_gs(pt0);
    basis_W2.add_gs(pt1);
    basis_W2.add_gs(pt0pt1);
    basis_W2.add_gs(tdot);
    basis_W2.add_gs(tdot2);
    basis_W2.add_gs(s1_t1);
    basis_W2.add_gs(mat16_mul(pt0, s1_t1));
    basis_W2.add_gs(mat16_mul(s1_t1, pt0));
    basis_W2.add_gs(mat16_mul(s1_t1, s1_t1));
    std::cout << "Initialized TwoBond11_3D (dim Vv=" << basis_Vv.ops.size()
              << ", dim W2=" << basis_W2.ops.size() << ") in "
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
    Mat16 H_v_base = mat16_zero();
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) H_v_base[i][j] = 0.5 * h_val * tdot[i][j];

    Mat16 pt1_minus_pt0 = mat16_zero();
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) pt1_minus_pt0[i][j] = pt1[i][j] - pt0[i][j];

    // Warm-start O4 from c_diamond9_best_O.bin
    Mat256 O4 = mat256_zero();
    {
        std::ifstream fin("c_diamond9_best_O.bin", std::ios::binary);
        assert(fin.good());
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        O4 = proj8.project_c4_traceless(O4);
    }
    Op12 O6; O6.init(pt12);
    Mat16 Vv = mat16_zero(), W2 = mat16_zero();
    double c9 = 0.09, c10 = 0.09; // initial PT shift to dimers 9 and 10

    for (double g_test : {0.610, 0.615, 0.620, 0.625, 0.630}) {
        std::cout << "\n=== PHASE 12A (3D TwoBond11_3D + Joint O4+O6+Vv+W2, h=0.09) g = " << g_test << " ===" << std::endl;
        Mat256 vel4 = mat256_zero(), best_O4 = O4;
        Op12   vel6 = O6; vel6.zero(); Op12 best_O6 = O6;
        Mat16  velV = mat16_zero(), best_Vv = Vv;
        Mat16  velW = mat16_zero(), best_W2 = W2;
        double vel_c9 = 0.0, vel_c10 = 0.0, best_c9 = c9, best_c10 = c10;

        std::vector<double> warm_v0;
        double best_lam = -1e9, step_scale = 0.5;
        int no_imp = 0;

        auto build_ops = [&](const Mat256& curO4, const Mat16& curVv, const Mat16& curW2, double cur_c9, double cur_c10,
                             SparseMat256& sm_sq, std::array<SparseMat16, 4>& sm_b) {
            Mat256 M_sq = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M_sq[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + curO4[i][j];
            sm_sq = SparseMat256::from_dense(M_sq);
            Mat16 B0 = H_v_base, B1 = H_v_base, B2 = mat16_zero(), B3 = mat16_zero();
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) {
                B0[i][j] += curVv[i][j] + cur_c9 * pt1_minus_pt0[i][j];
                B1[i][j] += -curVv[i][j] + cur_c10 * pt1_minus_pt0[i][j];
                B2[i][j] = -curW2[i][j];
                B3[i][j] = +curW2[i][j];
            }
            sm_b[0] = SparseMat16::from_dense(B0);
            sm_b[1] = SparseMat16::from_dense(B1);
            sm_b[2] = SparseMat16::from_dense(B2);
            sm_b[3] = SparseMat16::from_dense(B3);
        };

        for (int step = 1; step <= 80; ++step) {
            SparseMat256 sm_sq; std::array<SparseMat16, 4> sm_b;
            build_ops(O4, Vv, W2, c9, c10, sm_sq, sm_b);
            auto ritz = lanczos_tb11(sp22, sqs, sm_sq, bonds, sm_b, rects, O6, 45, 6, warm_v0.empty() ? nullptr : &warm_v0);
            warm_v0 = ritz.vecs[0];
            bool new_best = false;
            if (ritz.lam_min > best_lam + 1e-7) {
                best_lam = ritz.lam_min; best_O4 = O4; best_O6 = O6; best_Vv = Vv; best_W2 = W2;
                best_c9 = c9; best_c10 = c10; no_imp = 0; new_best = true;
            } else no_imp++;

            if (step == 1 || step % 10 == 0 || ritz.lam_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  step " << std::setw(2) << step << ": lam45=" << std::scientific << ritz.lam_min
                          << " (best=" << best_lam << ")" << std::fixed
                          << " c9=" << std::setprecision(4) << c9 << " c10=" << c10
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (new_best && best_lam > 4e-4) {
                build_ops(best_O4, best_Vv, best_W2, best_c9, best_c10, sm_sq, sm_b);
                auto ver = lanczos_tb11(sp22, sqs, sm_sq, bonds, sm_b, rects, best_O6, 75, 2, nullptr, 987654321ULL);
                std::cout << "  >>> COLD-75 VERIFY at g=" << g_test << ", h=0.09: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
                if (ver.lam_min > 1e-4) {
                    std::cout << "  >>> CONFIRMED 3D TwoBond11_3D COLD-75 POSITIVE AT g=" << g_test << ", h=0.09!! <<<" << std::endl;
                    O4 = best_O4; O6 = best_O6; Vv = best_Vv; W2 = best_W2; c9 = best_c9; c10 = best_c10;
                    std::ofstream fout("twobond11_best.bin", std::ios::binary);
                    fout.write(reinterpret_cast<const char*>(&g_test), sizeof(double));
                    fout.write(reinterpret_cast<const char*>(&c9), sizeof(double));
                    fout.write(reinterpret_cast<const char*>(&c10), sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(O4[i].data()), 256 * sizeof(double));
                    for (int i = 0; i < 16; ++i)  fout.write(reinterpret_cast<const char*>(Vv[i].data()), 16 * sizeof(double));
                    for (int i = 0; i < 16; ++i)  fout.write(reinterpret_cast<const char*>(W2[i].data()), 16 * sizeof(double));
                    for (int pc = 0; pc <= 12; ++pc)
                        fout.write(reinterpret_cast<const char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
                    break;
                }
            }

            double beta = std::min(500.0, std::max(80.0, 2.0 / std::max(1e-3, -ritz.lam_min)));
            std::vector<double> w(ritz.evals.size()); double sw = 0.0;
            for (size_t r = 0; r < ritz.evals.size(); ++r) {
                double d = ritz.evals[r] - ritz.lam_min;
                w[r] = (d * beta < 30.0) ? std::exp(-beta * d) : 0.0; sw += w[r];
            }
            for (double& wi : w) wi /= sw;

            Mat256 G4 = mat256_zero();
            Op12 G6; G6.init(pt12);
            std::array<Mat16, 4> Gb; for (int b = 0; b < 4; ++b) Gb[b] = mat16_zero();
            for (size_t r = 0; r < w.size(); ++r) if (w[r] > 1e-4)
                partial_trace_all(sp22, sqs, bonds, rects, ritz.vecs[r], w[r], G4, G6, Gb, 12);

            G4 = proj8.project_c4_traceless(G4);
            proj12.project_su2(G6);

            Mat16 GV_raw = mat16_zero(), GW_raw = mat16_zero();
            double gc9 = 0.0, gc10 = 0.0;
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) {
                GV_raw[i][j] = Gb[0][i][j] - Gb[1][i][j];
                GW_raw[i][j] = Gb[3][i][j] - Gb[2][i][j];
                gc9  += Gb[0][i][j] * pt1_minus_pt0[i][j];
                gc10 += Gb[1][i][j] * pt1_minus_pt0[i][j];
            }
            Mat16 GV = basis_Vv.project(GV_raw);
            Mat16 GW = basis_W2.project(GW_raw);

            double gn2 = mat256_norm2(G4) + G6.norm2() + mat16_norm2(GV) + mat16_norm2(GW) + gc9*gc9 + gc10*gc10;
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
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) {
                velV[i][j] = 0.45 * velV[i][j] + polyak * GV[i][j]; Vv[i][j] += velV[i][j];
                velW[i][j] = 0.45 * velW[i][j] + polyak * GW[i][j]; W2[i][j] += velW[i][j];
            }
            vel_c9  = 0.45 * vel_c9  + polyak * gc9;  c9  += vel_c9;
            vel_c10 = 0.45 * vel_c10 + polyak * gc10; c10 += vel_c10;

            if (no_imp >= 12) {
                step_scale *= 0.6;
                O4 = best_O4; O6 = best_O6; Vv = best_Vv; W2 = best_W2; c9 = best_c9; c10 = best_c10;
                vel4 = mat256_zero(); vel6.zero(); velV = mat16_zero(); velW = mat16_zero(); vel_c9 = vel_c10 = 0.0;
                no_imp = 0;
                if (step_scale < 0.02) break;
            }
        }
        SparseMat256 sm_sq; std::array<SparseMat16, 4> sm_b;
        build_ops(best_O4, best_Vv, best_W2, best_c9, best_c10, sm_sq, sm_b);
        auto ver = lanczos_tb11(sp22, sqs, sm_sq, bonds, sm_b, rects, best_O6, 75, 2, nullptr, 987654321ULL);
        std::cout << "  END g=" << g_test << ", h=0.09 COLD-75: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
        O4 = best_O4; O6 = best_O6; Vv = best_Vv; W2 = best_W2; c9 = best_c9; c10 = best_c10;
        if (ver.lam_min < 0) break;
    }
    return 0;
}
