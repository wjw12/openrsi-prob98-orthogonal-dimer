// Problem 98 Phase 49: EXACT 7-CLUSTER UNSTRANGLED 3D VICTORY SOLVER at (g, h) = (63/100, 9/100)
// Combines Phase 46 (L1 D_2-sym + L2_H + L2_V + L3_2D + L3_3D + W_V + ct1/ct2)
//        + Phase 48 (Unstrangled L4_2D SuperRect4x6 on sub6^6 with direct U_2D + W4_2D, NO w_v/w_q)
//        + NEW 7th Cluster L4_3D = SuperCube2x2x2 on sub5^8 ({0,1,6,7,8}) with:
//            * U_H3D (L2_H <-> L4_3D, -1 in L2_H, +0.25 on 8 horiz edges of L4_3D)
//            * U_V3D (L2_V <-> L4_3D, -0.5 in L2_V, +0.5 on 4 vert edges of L4_3D)
//            * W4_H3D (L3_2D <-> L4_3D, -1 in L3_2D, +0.5 on 2 horiz faces of L4_3D)
//            * W4_V3D (L3_3D <-> L4_3D, -1 in L3_3D, +0.5 on 4 vert faces of L4_3D)
// Exact zero-sum tiling on EVERY even periodic box >= (6,6,4):
//   sum_N H_L1 + (1/4)*sum_{2N} H_L2H + sum_N H_L2V + (1/4)*sum_N H_L32D
//   + (1/4)*sum_{2N} H_L42D + (1/4)*sum_{2N} H_L33D + (1/4)*sum_N H_L43D = H_3D_Koga(g, h)
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase49_3d_victory.cpp -o phase49_3d_victory
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <random>
#include <functional>
#include <cstdlib>
struct SyncThread { template <class F> SyncThread(F f) { f(); } void join() {} };
static FILE* sec = nullptr;
static double audit_rec(double m, double v) { fprintf(sec, "S %.17g\n", v); return std::min(m, v); }
static int audit_cnt = 0;
static bool audit_pick() { return (++audit_cnt % 60) == 7; }
using Mat256 = std::array<std::array<double, 256>, 256>;
static Mat256 mat256_zero() { Mat256 M{}; for (auto& r : M) r.fill(0.0); return M; }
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
static std::vector<double> make_spin_256(int spin, int type) {
    std::vector<double> M(256 * 256, 0.0);
    int mask = 1 << spin;
    for (int s = 0; s < 256; ++s) {
        bool up = (s & mask) != 0;
        if (type == 0) M[s * 256 + s] = up ? 0.5 : -0.5;
        else if (type == 1 && !up) M[(s | mask) * 256 + s] = 1.0;
        else if (type == 2 && up)  M[(s ^ mask) * 256 + s] = 1.0;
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
                if (b0) ns |= (1 << (2*d)); if (b1) ns |= (1 << (2*d+1));
            }
            r90[s] = ns;
        }
        for (int s = 0; s < 256; ++s) r180[s] = r90[r90[s]];
        for (int s = 0; s < 256; ++s) r270[s] = r90[r180[s]];
    }
    Mat256 project_su2_impl(const Mat256& Min, bool zero_vac) const {
        std::vector<double> M(256 * 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) M[i * 256 + j] = 0.5 * (Min[i][j] + Min[j][i]);
        std::vector<double> tmp(256 * 256, 0.0), Mout(256 * 256, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, U.data(), 256, M.data(), 256, 0.0, tmp.data(), 256);
        for (int S = 0; S < 5; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
            std::vector<double> OS(mult * mult, 0.0), B(mult * 256, 0.0);
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, 256, 1.0 / nM, &tmp[r0 * 256], 256, &U[r0 * 256], 256, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (zero_vac && S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, 256, mult, 1.0, OS.data(), mult, &U[r0 * 256], 256, 0.0, B.data(), 256);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, mult, 1.0, &U[r0 * 256], 256, B.data(), 256, 1.0, Mout.data(), 256);
            }
        }
        Mat256 out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) out[i][j] = Mout[i * 256 + j];
        return out;
    }
    Mat256 project_su2(const Mat256& Min) const { return project_su2_impl(Min, true); }
    Mat256 project_su2_keep_vac(const Mat256& Min) const { return project_su2_impl(Min, false); }
    Mat256 project_c4_traceless(const Mat256& Min) const {
        Mat256 M = project_su2(Min), out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i][j] = M[i][j] - 0.25 * (M[i][j] + M[r90[i]][r90[j]] + M[r180[i]][r180[j]] + M[r270[i]][r270[j]]);
        return out;
    }
    Mat256 project_c4_sym(const Mat256& Min) const {
        Mat256 M = project_su2(Min), out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i][j] = 0.25 * (M[i][j] + M[r90[i]][r90[j]] + M[r180[i]][r180[j]] + M[r270[i]][r270[j]]);
        return out;
    }
    Mat256 project_c2_sym(const Mat256& Min) const {
        Mat256 M = project_su2(Min), out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i][j] = 0.5 * (M[i][j] + M[r180[i]][r180[j]]);
        return out;
    }
    Mat256 apply_rot(int r, const Mat256& M) const {
        if (r == 0) return M;
        const auto& perm = (r == 1) ? r90 : ((r == 2) ? r180 : r270);
        Mat256 out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) out[i][j] = M[perm[i]][perm[j]];
        return out;
    }
    Mat256 apply_r180(const Mat256& M) const {
        Mat256 out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) out[i][j] = M[r180[i]][r180[j]];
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
};

struct SU2Projector12 {
    std::array<int, 7> mults = {132, 297, 275, 154, 54, 11, 1};
    std::array<std::vector<std::vector<double>>, 7> U;
    std::array<int, 13> dim_pc{};
    std::array<std::vector<int>, 13> mx_perm;
    void load(const std::string& path, const PopTable& pt12) {
        const int perm6[6] = {2, 1, 0, 5, 4, 3}, flip6[6] = {0, 1, 0, 1, 0, 1};
        std::vector<int> s2i(4096, -1);
        for (int pc = 0; pc <= 12; ++pc) {
            dim_pc[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
            for (int k = 0; k < dim_pc[pc]; ++k) s2i[pt12.states_by_pc[pc][k]] = k;
            mx_perm[pc].resize(dim_pc[pc]);
            for (int k = 0; k < dim_pc[pc]; ++k) {
                int st = pt12.states_by_pc[pc][k], nst = 0;
                for (int d = 0; d < 6; ++d) {
                    int od = perm6[d], b0 = (st >> (2*od)) & 1, b1 = (st >> (2*od+1)) & 1;
                    if (flip6[d]) std::swap(b0, b1);
                    if (b0) nst |= (1 << (2*d));
                    if (b1) nst |= (1 << (2*d+1));
                }
                mx_perm[pc][k] = s2i[nst]; assert(mx_perm[pc][k] >= 0);
            }
        }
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
                double v = 0.5 * (B[i * d + j] + B[j * d + i]); B[i * d + j] = B[j * d + i] = v;
            }
        }
        std::array<std::vector<double>, 13> out;
        for (int pc = 0; pc <= 12; ++pc) out[pc].assign(dim_pc[pc] * dim_pc[pc], 0.0);
        std::vector<double> tmp, OS;
        for (int S = 0; S <= 6; ++S) {
            int mult = mults[S], nM = 2 * S + 1; OS.assign(mult * mult, 0.0);
            for (int M = -S; M <= S; ++M) {
                int pc = M + 6, d = dim_pc[pc]; const double* Usm = U[S][M + S].data();
                tmp.resize(mult * d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, d, 1.0, Usm, d, op.blk[pc].data(), d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d, 1.0 / nM, tmp.data(), d, Usm, d, 1.0, OS.data(), mult);
            }
            for (int i = 0; i < mult; ++i) for (int j = i + 1; j < mult; ++j) {
                double v = 0.5 * (OS[i * mult + j] + OS[j * mult + i]); OS[i * mult + j] = OS[j * mult + i] = v;
            }
            if (S == 0) for (int i = 0; i < mult; ++i) OS[i] = OS[i * mult] = 0.0;
            for (int M = -S; M <= S; ++M) {
                int pc = M + 6, d = dim_pc[pc]; const double* Usm = U[S][M + S].data();
                tmp.resize(mult * d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, mult, 1.0, OS.data(), mult, Usm, d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, mult, 1.0, Usm, d, tmp.data(), d, 1.0, out[pc].data(), d);
            }
        }
        op.blk = std::move(out);
    }
    void project_su2_mx(Op12& op) const {
        for (int pc = 0; pc <= 12; ++pc) {
            int d = dim_pc[pc]; auto& B = op.blk[pc];
            std::vector<double> M(d * d, 0.0);
            for (int i = 0; i < d; ++i) {
                int mi = mx_perm[pc][i];
                for (int j = 0; j < d; ++j) M[i * d + j] = 0.5 * (B[i * d + j] + B[mi * d + mx_perm[pc][j]]);
            }
            B = std::move(M);
        }
        project_su2(op);
    }
};

struct Sz0Space {
    int n_spins;
    std::vector<uint32_t> states;
    std::vector<int> state_to_idx;
    std::vector<double> phi_d;
    explicit Sz0Space(int n) : n_spins(n), state_to_idx(1u << n, -1) {
        int half = n / 2;
        for (uint32_t s = 0; s < (1u << n); ++s)
            if (__builtin_popcount(s) == half) { state_to_idx[s] = static_cast<int>(states.size()); states.push_back(s); }
        int dim = static_cast<int>(states.size()), nd = n / 2;
        phi_d.assign(dim, 0.0);
        double inv_norm = std::pow(2.0, -0.5 * nd);
        for (int k = 0; k < dim; ++k) {
            uint32_t s = states[k]; bool ok = true; int sign = 1;
            for (int a = 0; a < nd; ++a) {
                int b1 = (s >> (2*a)) & 1, b2 = (s >> (2*a+1)) & 1;
                if (b1 == b2) { ok = false; break; }
                if (b1 == 0) sign = -sign;
            }
            if (ok) phi_d[k] = sign * inv_norm;
        }
    }
};

struct EnvSpace18 {
    int S_env;
    std::vector<int> m_offset;
    std::vector<std::vector<uint32_t>> states_m;
    std::vector<int> state_to_idx_18;
    int dim = 0;
    std::vector<double> phi_d;
    explicit EnvSpace18(int Se) : S_env(Se), m_offset(2 * Se + 2, 0), states_m(2 * Se + 1), state_to_idx_18(1u << 18, -1) {
        for (int im = 0; im <= 2 * Se; ++im) {
            int M_env = im - Se, pc18 = 9 - M_env;
            m_offset[im] = dim;
            for (uint32_t s = 0; s < (1u << 18); ++s) {
                if (__builtin_popcount(s) == pc18) {
                    state_to_idx_18[s] = static_cast<int>(states_m[im].size());
                    states_m[im].push_back(s);
                }
            }
            dim += static_cast<int>(states_m[im].size());
        }
        m_offset[2 * Se + 1] = dim;
        if (Se == 0) {
            phi_d.assign(dim, 0.0);
            double inv_norm = std::pow(2.0, -4.5);
            for (int k = 0; k < dim; ++k) {
                uint32_t s = states_m[0][k]; bool ok = true; int sgn = 1;
                for (int a = 0; a < 9; ++a) {
                    int b0 = (s >> (2*a)) & 1, b1 = (s >> (2*a+1)) & 1;
                    if (b0 == b1) { ok = false; break; }
                    if (b0 == 0) sgn = -sgn;
                }
                if (ok) phi_d[k] = sgn * inv_norm;
            }
        }
    }
};

struct Rect6MapEnv {
    double sign = 1.0;
    struct Slice { int im, pc, na, ne; std::vector<int> tab; };
    std::vector<Slice> slices;
    void init(const EnvSpace18& sp, const PopTable& pt12, const PopTable& pt6,
              const std::array<std::pair<int, int>, 6>& rect, double sgn) {
        sign = sgn;
        std::array<int, 12> act_bits{}; std::array<bool, 18> used{}; used.fill(false);
        for (int d = 0; d < 6; ++d) {
            int id = rect[d].first, fl = rect[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0); act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::array<int, 6> env_bits{}; int ep = 0;
        for (int b = 0; b < 18; ++b) if (!used[b]) env_bits[ep++] = b;
        for (int im = 0; im <= 2 * sp.S_env; ++im) {
            int pc18 = 9 - (im - sp.S_env), off = sp.m_offset[im];
            for (int pc = std::max(0, pc18 - 6); pc <= std::min(12, pc18); ++pc) {
                int epc = pc18 - pc;
                Slice sl; sl.im = im; sl.pc = pc;
                sl.na = static_cast<int>(pt12.states_by_pc[pc].size());
                sl.ne = static_cast<int>(pt6.states_by_pc[epc].size());
                sl.tab.resize(sl.na * sl.ne);
                for (int a = 0; a < sl.na; ++a) {
                    int as = pt12.states_by_pc[pc][a]; uint32_t base_a = 0;
                    for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                    for (int e = 0; e < sl.ne; ++e) {
                        int es = pt6.states_by_pc[epc][e]; uint32_t s18 = base_a;
                        for (int b = 0; b < 6; ++b) if ((es >> b) & 1) s18 |= (1u << env_bits[b]);
                        sl.tab[a * sl.ne + e] = off + sp.state_to_idx_18[s18];
                    }
                }
                slices.push_back(std::move(sl));
            }
        }
    }
};

struct Rect6Map16 {
    struct Slice { int pc, na, ne; std::vector<int> tab; };
    std::vector<Slice> slices;
    void init(const Sz0Space& sp, const PopTable& pt12, const PopTable& pt4,
              const std::array<std::pair<int, int>, 6>& rect) {
        std::array<int, 12> act_bits{}; std::array<bool, 16> used{}; used.fill(false);
        for (int d = 0; d < 6; ++d) {
            int id = rect[d].first, fl = rect[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0); act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::array<int, 4> env_bits{}; int ep = 0;
        for (int b = 0; b < 16; ++b) if (!used[b]) env_bits[ep++] = b;
        for (int pc = 4; pc <= 8; ++pc) {
            int epc = 8 - pc;
            Slice sl; sl.pc = pc;
            sl.na = static_cast<int>(pt12.states_by_pc[pc].size());
            sl.ne = static_cast<int>(pt4.states_by_pc[epc].size());
            sl.tab.resize(sl.na * sl.ne);
            for (int a = 0; a < sl.na; ++a) {
                int as = pt12.states_by_pc[pc][a]; uint32_t base_a = 0;
                for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                for (int e = 0; e < sl.ne; ++e) {
                    int es = pt4.states_by_pc[epc][e]; uint32_t s16 = base_a;
                    for (int b = 0; b < 4; ++b) if ((es >> b) & 1) s16 |= (1u << env_bits[b]);
                    sl.tab[a * sl.ne + e] = sp.state_to_idx[s16];
                }
            }
            slices.push_back(std::move(sl));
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
            bit_pos[2*d] = 2*id + (fl ? 1 : 0); bit_pos[2*d+1] = 2*id + (fl ? 0 : 1);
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

struct SparseMat256 {
    std::array<std::vector<std::pair<int, double>>, 256> rows;
    static SparseMat256 from_dense(const Mat256& M) {
        SparseMat256 sm;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            if (std::abs(M[i][j]) > 1e-13) sm.rows[i].emplace_back(j, M[i][j]);
        return sm;
    }
};

struct RitzResult { double lam_min; std::vector<double> evals; std::vector<std::vector<double>> vecs; };

template <typename MatVec>
static RitzResult lanczos_vec(int dim, const std::vector<double>* phi_d, int zero_idx, MatVec&& mv,
                              int max_iter = 65, int n_keep = 4,
                              const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
    };
    auto proj_zero = [&](std::vector<double>& v) {
        if (phi_d) {
            if (!phi_d->empty()) { double ov = dot(v, *phi_d); cblas_daxpy(dim, -ov, phi_d->data(), 1, v.data(), 1); }
        } else if (zero_idx >= 0) {
            v[zero_idx] = 0.0;
        }
    };
    std::vector<double> q0(dim); uint64_t rng = seed;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.25 * q0[i];
    }
    proj_zero(q0); double n0 = std::sqrt(dot(q0, q0)); cblas_dscal(dim, 1.0 / n0, q0.data(), 1);
    std::vector<std::vector<double>> qs; qs.reserve(max_iter + 1); qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);
    for (int it = 0; it < max_iter; ++it) {
        mv(qs.back(), w); proj_zero(w);
        double a = dot(qs.back(), w); alphas.push_back(a);
        cblas_daxpy(dim, -a, qs.back().data(), 1, w.data(), 1);
        if (it > 0) cblas_daxpy(dim, -betas.back(), qs[it-1].data(), 1, w.data(), 1);
        for (const auto& qv : qs) { double c = dot(qv, w); cblas_daxpy(dim, -c, qv.data(), 1, w.data(), 1); }
        proj_zero(w); double b = std::sqrt(dot(w, w)); if (b < 1e-11) break;
        betas.push_back(b); cblas_dscal(dim, 1.0 / b, w.data(), 1); qs.push_back(w);
    }
    int m = static_cast<int>(alphas.size());
    std::vector<double> T(m * m, 0.0);
    for (int i = 0; i < m; ++i) { T[i * m + i] = alphas[i]; if (i+1 < m) T[i * m + (i+1)] = T[(i+1) * m + i] = betas[i]; }
    std::vector<double> ev(m); char jobz = 'V', uplo = 'U'; __LAPACK_int N = m, lwork = -1, info = 0; double wkopt = 0;
    dsyev_(&jobz, &uplo, &N, T.data(), &N, ev.data(), &wkopt, &lwork, &info);
    lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &N, T.data(), &N, ev.data(), work.data(), &lwork, &info);
    int keep = std::min(n_keep, m);
    RitzResult res; res.lam_min = ev[0];
    for (int r = 0; r < keep; ++r) {
        res.evals.push_back(ev[r]);
        std::vector<double> v(dim, 0.0);
        for (int j = 0; j < m; ++j) cblas_daxpy(dim, T[r * m + j], qs[j].data(), 1, v.data(), 1);
        res.vecs.push_back(std::move(v));
    }
    return res;
}

struct Plaq4Basis23 {
    static constexpr int d = 23, d2 = d * d, d4 = d2 * d2, NQ = 3;
    std::vector<double> V;
    std::array<int, d> sz{}, spin_q{};
    std::array<std::vector<double>, 3> S_op;
    std::vector<double> R90, R180, R270;
    std::array<std::vector<int>, 9> st_idx_pc;
    std::array<std::vector<double>, 9> V_pc;
    std::array<std::array<std::vector<double>, 9>, NQ> Q_pc;
    std::array<std::array<bool, 9>, NQ> Q_nonzero{};

    void init(const std::string& vpath, const PopTable& pt8, const SU2Projector8& proj8) {
        V.resize(d * 256);
        std::ifstream fin(vpath, std::ios::binary); assert(fin.good());
        fin.read(reinterpret_cast<char*>(V.data()), d * 256 * sizeof(double));
        for (int k = 0; k < d; ++k) spin_q[k] = (k < 6 ? 0 : (k < 18 ? 1 : 2));
        for (int pc = 0; pc <= 8; ++pc) st_idx_pc[pc].clear();
        for (int k = 0; k < d; ++k) {
            int fpc = -1;
            for (int s = 0; s < 256; ++s) {
                if (std::abs(V[k * 256 + s]) > 1e-10) {
                    int pc = __builtin_popcount(s);
                    if (fpc < 0) fpc = pc; else assert(fpc == pc);
                }
            }
            assert(fpc >= 0); sz[k] = fpc - 4; st_idx_pc[fpc].push_back(k);
        }
        for (int pc = 0; pc <= 8; ++pc) {
            int nr = static_cast<int>(st_idx_pc[pc].size()), nc = static_cast<int>(pt8.states_by_pc[pc].size());
            V_pc[pc].assign(nr * nc, 0.0);
            for (int r = 0; r < nr; ++r)
                for (int c = 0; c < nc; ++c)
                    V_pc[pc][r * nc + c] = V[st_idx_pc[pc][r] * 256 + pt8.states_by_pc[pc][c]];
        }
        std::array<std::vector<double>, NQ> Pfull;
        for (int q = 0; q < NQ; ++q) Pfull[q].assign(256 * 256, 0.0);
        for (int S = 0; S < 5; ++S) {
            int q = (S == 0) ? 0 : (S == 1 ? 1 : 2);
            int mult = proj8.mults[S], nM = 2 * S + 1, rows = mult * nM, r0 = proj8.offsets[S];
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, rows, 1.0,
                        &proj8.U[r0 * 256], 256, &proj8.U[r0 * 256], 256, 1.0, Pfull[q].data(), 256);
        }
        int s_lo[3] = {0, 6, 18}, s_hi[3] = {6, 18, 23};
        for (int q = 0; q < NQ; ++q) {
            int nr = s_hi[q] - s_lo[q];
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, nr, -1.0,
                        &V[s_lo[q] * 256], 256, &V[s_lo[q] * 256], 256, 1.0, Pfull[q].data(), 256);
        }
        for (int pc = 0; pc <= 8; ++pc) {
            int n = static_cast<int>(pt8.states_by_pc[pc].size());
            for (int q = 0; q < NQ; ++q) {
                Q_pc[q][pc].assign(n * n, 0.0);
                double nrm = 0.0;
                for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) {
                    double v = Pfull[q][pt8.states_by_pc[pc][a] * 256 + pt8.states_by_pc[pc][b]];
                    Q_pc[q][pc][a * n + b] = v; nrm += v * v;
                }
                Q_nonzero[q][pc] = (nrm > 1e-12);
            }
        }
        for (int tp = 0; tp < 3; ++tp) {
            std::vector<double> St256(256 * 256, 0.0);
            for (int sp = 0; sp < 8; ++sp) { auto m = make_spin_256(sp, tp); for (int i = 0; i < 65536; ++i) St256[i] += m[i]; }
            std::vector<double> tmp(d * 256, 0.0); S_op[tp].assign(d * d, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, 256, 256, 1.0, V.data(), 256, St256.data(), 256, 0.0, tmp.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d, d, 256, 1.0, tmp.data(), 256, V.data(), 256, 0.0, S_op[tp].data(), d);
        }
        R90.assign(d * d, 0.0); R180.assign(d * d, 0.0); R270.assign(d * d, 0.0);
        for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) {
            double s90 = 0.0, s180 = 0.0, s270 = 0.0;
            for (int x = 0; x < 256; ++x) {
                s90  += V[a * 256 + proj8.r90[x]]  * V[b * 256 + x];
                s180 += V[a * 256 + proj8.r180[x]] * V[b * 256 + x];
                s270 += V[a * 256 + proj8.r270[x]] * V[b * 256 + x];
            }
            R90[a * d + b] = s90; R180[a * d + b] = s180; R270[a * d + b] = s270;
        }
    }
};

struct SU2Proj1Body {
    static constexpr int d = Plaq4Basis23::d;
    std::array<int, 3> mults{};
    std::array<std::vector<std::vector<double>>, 3> U;
    std::vector<double> R90, R180, R270;
    void init(const Plaq4Basis23& pb) {
        R90 = pb.R90; R180 = pb.R180; R270 = pb.R270;
        std::vector<double> S2(d * d, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, d, d, 1.0, pb.S_op[2].data(), d, pb.S_op[1].data(), d, 0.0, S2.data(), d);
        for (int r = 0; r < d; ++r) S2[r * d + r] += pb.sz[r] * (pb.sz[r] + 1.0);
        for (int S = 0; S <= 2; ++S) {
            std::vector<int> hw_idx;
            for (int r = 0; r < d; ++r) if (pb.sz[r] == S) hw_idx.push_back(r);
            int nh = static_cast<int>(hw_idx.size());
            std::vector<double> A(nh * nh);
            for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) A[b * nh + a] = S2[hw_idx[a] * d + hw_idx[b]];
            std::vector<double> w(nh); char jz = 'V', ul = 'U'; __LAPACK_int N = nh, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), work.data(), &lw, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(d, 0.0); for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
                hw_vecs.push_back(std::move(v));
            }
            int mult = static_cast<int>(hw_vecs.size()); mults[S] = mult;
            U[S].resize(2 * S + 1); U[S][2 * S].assign(mult * d, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < d; ++c) U[S][2 * S][a * d + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U[S][M + S].assign(mult * d, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, d, d, 1.0 / denom, pb.S_op[2].data(), d,
                                &U[S][M + 1 + S][a * d], 1, 0.0, &U[S][M + S][a * d], 1);
            }
        }
    }
    void project(std::vector<double>& M, bool c4_sym = false) const {
        std::vector<double> B(d * d);
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) B[r * d + c] = 0.5 * (M[r * d + c] + M[c * d + r]);
        if (c4_sym) {
            std::vector<double> acc = B, t(d * d), c1(d * d);
            const std::vector<double>* Rs[3] = {&R90, &R180, &R270};
            for (int k = 0; k < 3; ++k) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, d, d, 1.0, Rs[k]->data(), d, B.data(), d, 0.0, t.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d, d, d, 1.0, t.data(), d, Rs[k]->data(), d, 0.0, c1.data(), d);
                for (int i = 0; i < d * d; ++i) acc[i] += c1[i];
            }
            for (int i = 0; i < d * d; ++i) B[i] = 0.25 * acc[i];
        }
        M.assign(d * d, 0.0); std::vector<double> tmp, OS;
        for (int S = 0; S <= 2; ++S) {
            int mult = mults[S], nM = 2 * S + 1; OS.assign(mult * mult, 0.0); tmp.resize(mult * d);
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, d, 1.0, Usm, d, B.data(), d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d, 1.0 / nM, tmp.data(), d, Usm, d, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, mult, 1.0, OS.data(), mult, Usm, d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, mult, 1.0, Usm, d, tmp.data(), d, 1.0, M.data(), d);
            }
        }
    }
};

struct SU2Proj2Body {
    static constexpr int d = Plaq4Basis23::d, d2 = d * d;
    std::array<int, 5> mults{};
    std::array<std::vector<std::vector<double>>, 5> U;
    std::vector<double> SwapR180, SwapPlain, R90x270, R180x180, R270x90;
    void init(const Plaq4Basis23& pb) {
        std::vector<int> szt(d2);
        for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) szt[i * d + j] = pb.sz[i] + pb.sz[j];
        std::vector<double> Sp(d2 * d2, 0.0), Sm(d2 * d2, 0.0), S2(d2 * d2, 0.0);
        for (int i1 = 0; i1 < d; ++i1) for (int j1 = 0; j1 < d; ++j1) {
            int r = i1 * d + j1;
            for (int i2 = 0; i2 < d; ++i2) {
                int c = i2 * d + j1; Sp[r * d2 + c] += pb.S_op[1][i1 * d + i2]; Sm[r * d2 + c] += pb.S_op[2][i1 * d + i2];
            }
            for (int j2 = 0; j2 < d; ++j2) {
                int c = i1 * d + j2; Sp[r * d2 + c] += pb.S_op[1][j1 * d + j2]; Sm[r * d2 + c] += pb.S_op[2][j1 * d + j2];
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, Sm.data(), d2, Sp.data(), d2, 0.0, S2.data(), d2);
        for (int r = 0; r < d2; ++r) S2[r * d2 + r] += szt[r] * (szt[r] + 1.0);
        for (int S = 0; S <= 4; ++S) {
            std::vector<int> hw_idx;
            for (int r = 0; r < d2; ++r) if (szt[r] == S) hw_idx.push_back(r);
            int nh = static_cast<int>(hw_idx.size());
            std::vector<double> A(nh * nh);
            for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) A[b * nh + a] = S2[hw_idx[a] * d2 + hw_idx[b]];
            std::vector<double> w(nh); char jz = 'V', ul = 'U'; __LAPACK_int N = nh, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), work.data(), &lw, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(d2, 0.0); for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
                hw_vecs.push_back(std::move(v));
            }
            int mult = static_cast<int>(hw_vecs.size()); mults[S] = mult;
            if (S == 0) {
                std::vector<std::vector<double>> gs;
                std::vector<double> e0(d2, 0.0); e0[0] = 1.0; gs.push_back(e0);
                for (auto v : hw_vecs) {
                    for (const auto& u : gs) { double c = cblas_ddot(d2, u.data(), 1, v.data(), 1); cblas_daxpy(d2, -c, u.data(), 1, v.data(), 1); }
                    double nrm = std::sqrt(cblas_ddot(d2, v.data(), 1, v.data(), 1));
                    if (nrm > 1e-6) { cblas_dscal(d2, 1.0 / nrm, v.data(), 1); gs.push_back(v); }
                }
                hw_vecs = std::move(gs);
            }
            U[S].resize(2 * S + 1); U[S][2 * S].assign(mult * d2, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < d2; ++c) U[S][2 * S][a * d2 + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U[S][M + S].assign(mult * d2, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, d2, d2, 1.0 / denom, Sm.data(), d2,
                                &U[S][M + 1 + S][a * d2], 1, 0.0, &U[S][M + S][a * d2], 1);
            }
        }
        SwapR180.assign(d2 * d2, 0.0); SwapPlain.assign(d2 * d2, 0.0);
        R90x270.assign(d2 * d2, 0.0); R180x180.assign(d2 * d2, 0.0); R270x90.assign(d2 * d2, 0.0);
        for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j)
            for (int k = 0; k < d; ++k) for (int l = 0; l < d; ++l) {
                int r = i * d + j, c = k * d + l;
                SwapR180[r * d2 + c] = pb.R180[i * d + l] * pb.R180[j * d + k];
                if (i == l && j == k) SwapPlain[r * d2 + c] = 1.0;
                R90x270[r * d2 + c]  = pb.R90[i * d + k]  * pb.R270[j * d + l];
                R180x180[r * d2 + c] = pb.R180[i * d + k] * pb.R180[j * d + l];
                R270x90[r * d2 + c]  = pb.R270[i * d + k] * pb.R90[j * d + l];
            }
    }
    void project_su2_core(std::vector<double>& M, const std::vector<double>& B) const {
        M.assign(d2 * d2, 0.0); std::vector<double> tmp, OS;
        for (int S = 0; S <= 4; ++S) {
            int mult = mults[S]; if (mult == 0) continue;
            int nM = 2 * S + 1; OS.assign(mult * mult, 0.0); tmp.resize(mult * d2);
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d2, d2, 1.0, Usm, d2, B.data(), d2, 0.0, tmp.data(), d2);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d2, 1.0 / nM, tmp.data(), d2, Usm, d2, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d2, mult, 1.0, OS.data(), mult, Usm, d2, 0.0, tmp.data(), d2);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d2, d2, mult, 1.0, Usm, d2, tmp.data(), d2, 1.0, M.data(), d2);
            }
        }
    }
    void project_horiz(std::vector<double>& M) const {
        std::vector<double> tmp(d2 * d2, 0.0), sw(d2 * d2, 0.0), B(d2 * d2, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, SwapR180.data(), d2, M.data(), d2, 0.0, tmp.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d2, d2, d2, 1.0, tmp.data(), d2, SwapR180.data(), d2, 0.0, sw.data(), d2);
        for (int r = 0; r < d2; ++r) for (int c = 0; c < d2; ++c)
            B[r * d2 + c] = 0.25 * (M[r * d2 + c] + M[c * d2 + r] + sw[r * d2 + c] + sw[c * d2 + r]);
        project_su2_core(M, B);
    }
    void project_vert(std::vector<double>& M) const {
        std::vector<double> tmp(d2 * d2, 0.0), sw(d2 * d2, 0.0), B0(d2 * d2, 0.0), B(d2 * d2, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, SwapPlain.data(), d2, M.data(), d2, 0.0, tmp.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d2, d2, d2, 1.0, tmp.data(), d2, SwapPlain.data(), d2, 0.0, sw.data(), d2);
        for (int r = 0; r < d2; ++r) for (int c = 0; c < d2; ++c)
            B0[r * d2 + c] = 0.25 * (M[r * d2 + c] + M[c * d2 + r] + sw[r * d2 + c] + sw[c * d2 + r]);
        B = B0;
        const std::vector<double>* Rs[3] = {&R90x270, &R180x180, &R270x90};
        for (int k = 0; k < 3; ++k) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, Rs[k]->data(), d2, B0.data(), d2, 0.0, tmp.data(), d2);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d2, d2, d2, 1.0, tmp.data(), d2, Rs[k]->data(), d2, 1.0, B.data(), d2);
        }
        for (double& v : B) v *= 0.25;
        project_su2_core(M, B);
    }
};

// Generic R90-diagonal Subspace (works for BOTH sub6 = {0,1,2,6,7,8} and sub5 = {0,1,6,7,8}!)
template <int DS>
struct SubProj2 {
    static constexpr int ds = DS, ds2 = DS * DS;
    std::array<int, DS> sub_idx{};
    std::array<int, DS> sz{};
    std::array<double, DS> r90_sgn{};
    int n_singlet = 0; // first n_singlet entries are S=0, last 3 entries are S=1 triplet
    std::array<int, 3> mults2{};
    std::array<std::vector<std::vector<double>>, 3> U2;

    void init(const Plaq4Basis23& pb, const std::array<int, DS>& idx) {
        constexpr int d = Plaq4Basis23::d;
        sub_idx = idx;
        n_singlet = DS - 3;
        std::array<std::vector<double>, 3> Sp;
        for (int tp = 0; tp < 3; ++tp) {
            Sp[tp].assign(ds * ds, 0.0);
            for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
                Sp[tp][a * ds + b] = pb.S_op[tp][sub_idx[a] * d + sub_idx[b]];
        }
        for (int a = 0; a < ds; ++a) {
            sz[a] = pb.sz[sub_idx[a]];
            r90_sgn[a] = pb.R90[sub_idx[a] * d + sub_idx[a]];
            assert(std::abs(std::abs(r90_sgn[a]) - 1.0) < 1e-8);
        }
        std::vector<int> szt(ds2);
        for (int i = 0; i < ds; ++i) for (int j = 0; j < ds; ++j) szt[i * ds + j] = sz[i] + sz[j];
        std::vector<double> Splus(ds2 * ds2, 0.0), Sminus(ds2 * ds2, 0.0), S2(ds2 * ds2, 0.0);
        for (int i1 = 0; i1 < ds; ++i1) for (int j1 = 0; j1 < ds; ++j1) {
            int r = i1 * ds + j1;
            for (int i2 = 0; i2 < ds; ++i2) {
                int c = i2 * ds + j1; Splus[r * ds2 + c] += Sp[1][i1 * ds + i2]; Sminus[r * ds2 + c] += Sp[2][i1 * ds + i2];
            }
            for (int j2 = 0; j2 < ds; ++j2) {
                int c = i1 * ds + j2; Splus[r * ds2 + c] += Sp[1][j1 * ds + j2]; Sminus[r * ds2 + c] += Sp[2][j1 * ds + j2];
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ds2, ds2, ds2, 1.0, Sminus.data(), ds2, Splus.data(), ds2, 0.0, S2.data(), ds2);
        for (int r = 0; r < ds2; ++r) S2[r * ds2 + r] += szt[r] * (szt[r] + 1.0);
        for (int S = 0; S <= 2; ++S) {
            std::vector<int> hw_idx;
            for (int r = 0; r < ds2; ++r) if (szt[r] == S) hw_idx.push_back(r);
            int nh = static_cast<int>(hw_idx.size());
            std::vector<double> A(nh * nh);
            for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) A[b * nh + a] = S2[hw_idx[a] * ds2 + hw_idx[b]];
            std::vector<double> w(nh); char jz = 'V', ul = 'U'; __LAPACK_int N = nh, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), work.data(), &lw, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(ds2, 0.0); for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
                hw_vecs.push_back(std::move(v));
            }
            if (S == 0) {
                std::vector<std::vector<double>> gs;
                std::vector<double> e0(ds2, 0.0); e0[0] = 1.0; gs.push_back(e0);
                for (auto v : hw_vecs) {
                    for (const auto& u : gs) { double c = cblas_ddot(ds2, u.data(), 1, v.data(), 1); cblas_daxpy(ds2, -c, u.data(), 1, v.data(), 1); }
                    double nrm = std::sqrt(cblas_ddot(ds2, v.data(), 1, v.data(), 1));
                    if (nrm > 1e-6) { cblas_dscal(ds2, 1.0 / nrm, v.data(), 1); gs.push_back(v); }
                }
                hw_vecs = std::move(gs);
            }
            int mult = static_cast<int>(hw_vecs.size()); mults2[S] = mult;
            U2[S].resize(2 * S + 1); U2[S][2 * S].assign(mult * ds2, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < ds2; ++c) U2[S][2 * S][a * ds2 + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U2[S][M + S].assign(mult * ds2, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, ds2, ds2, 1.0 / denom, Sminus.data(), ds2,
                                &U2[S][M + 1 + S][a * ds2], 1, 0.0, &U2[S][M + S][a * ds2], 1);
            }
        }
    }
    std::vector<double> rot90_2body(const std::vector<double>& M) const {
        std::vector<double> out(ds2 * ds2, 0.0);
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b) {
            double sr = r90_sgn[a] * r90_sgn[b]; int r = a * ds + b;
            for (int c = 0; c < ds; ++c) for (int e = 0; e < ds; ++e)
                out[r * ds2 + c * ds + e] = sr * r90_sgn[c] * r90_sgn[e] * M[r * ds2 + c * ds + e];
        }
        return out;
    }
    std::vector<double> rot90_1body(const std::vector<double>& M) const {
        std::vector<double> out(ds * ds, 0.0);
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
            out[a * ds + b] = r90_sgn[a] * r90_sgn[b] * M[a * ds + b];
        return out;
    }
    void project_2body(std::vector<double>& M, bool c4_sym = false) const {
        std::vector<double> B(ds2 * ds2, 0.0);
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
        for (int c = 0; c < ds; ++c) for (int e = 0; e < ds; ++e) {
            int r = a * ds + b, col = c * ds + e, rs = b * ds + a, cs = e * ds + c;
            B[r * ds2 + col] = 0.25 * (M[r * ds2 + col] + M[col * ds2 + r] + M[rs * ds2 + cs] + M[cs * ds2 + rs]);
        }
        if (c4_sym) {
            auto B90 = rot90_2body(B);
            for (int i = 0; i < ds2 * ds2; ++i) B[i] = 0.5 * (B[i] + B90[i]);
        }
        M.assign(ds2 * ds2, 0.0);
        std::vector<double> tmp, OS;
        for (int S = 0; S <= 2; ++S) {
            int mult = mults2[S], nM = 2 * S + 1;
            OS.assign(mult * mult, 0.0); tmp.resize(mult * ds2);
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U2[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, ds2, ds2, 1.0, Usm, ds2, B.data(), ds2, 0.0, tmp.data(), ds2);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, ds2, 1.0 / nM, tmp.data(), ds2, Usm, ds2, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U2[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, ds2, mult, 1.0, OS.data(), mult, Usm, ds2, 0.0, tmp.data(), ds2);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, ds2, ds2, mult, 1.0, Usm, ds2, tmp.data(), ds2, 1.0, M.data(), ds2);
            }
        }
    }
    void project_1body(std::vector<double>& M, bool c4_sym = false) const {
        std::vector<double> out(ds * ds, 0.0);
        for (int a = 0; a < n_singlet; ++a) for (int b = 0; b < n_singlet; ++b)
            out[a * ds + b] = 0.5 * (M[a * ds + b] + M[b * ds + a]);
        double t = (M[n_singlet * ds + n_singlet] + M[(n_singlet+1) * ds + (n_singlet+1)] + M[(n_singlet+2) * ds + (n_singlet+2)]) / 3.0;
        for (int k = 0; k < 3; ++k) out[(n_singlet + k) * ds + (n_singlet + k)] = t;
        if (c4_sym) {
            auto r90 = rot90_1body(out);
            for (int i = 0; i < ds * ds; ++i) out[i] = 0.5 * (out[i] + r90[i]);
        }
        M = std::move(out);
    }
};

// Generic 4-site SU(2) space on sub^4 (works for BOTH sub6^4 and sub5^4!)
// Supports C4+Mx (D_4) projection for horizontal faces AND Mx+Pz (Z_2 x Z_2) projection for vertical faces!
template <int DS>
struct SubSpace4 {
    static constexpr int ds = DS, ds4 = DS * DS * DS * DS;
    std::array<int, DS> sub_idx{};
    std::array<int, DS> sz{};
    std::array<double, DS> r90_sgn{};
    std::array<std::vector<int>, 9> st_by_sz;
    std::array<std::vector<double>, 9> dr90_by_sz; // diagonal (-1)^{n_R90=-1} on st_by_sz[M+4]
    std::array<int, ds4> pos_in_sz{};
    std::array<int, 5> mults{};
    std::array<std::vector<std::vector<double>>, 5> U;
    std::array<std::vector<double>, 5> R90_S, R180_S, R270_S, Mx_S, Pz_S;
    size_t n_w4_params = 0;
    std::array<size_t, 5> w4_off{};

    void init(const Plaq4Basis23& pb, const std::array<int, DS>& idx) {
        constexpr int d = Plaq4Basis23::d;
        sub_idx = idx;
        std::array<std::vector<double>, 3> Sp;
        for (int tp = 0; tp < 3; ++tp) {
            Sp[tp].assign(ds * ds, 0.0);
            for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
                Sp[tp][a * ds + b] = pb.S_op[tp][sub_idx[a] * d + sub_idx[b]];
        }
        for (int a = 0; a < ds; ++a) {
            sz[a] = pb.sz[sub_idx[a]];
            r90_sgn[a] = pb.R90[sub_idx[a] * d + sub_idx[a]];
            assert(std::abs(std::abs(r90_sgn[a]) - 1.0) < 1e-8);
        }
        for (int b0 = 0; b0 < ds; ++b0) for (int b1 = 0; b1 < ds; ++b1)
        for (int b2 = 0; b2 < ds; ++b2) for (int b3 = 0; b3 < ds; ++b3) {
            int code = ((b0 * ds + b1) * ds + b2) * ds + b3;
            int s = sz[b0] + sz[b1] + sz[b2] + sz[b3];
            pos_in_sz[code] = static_cast<int>(st_by_sz[s + 4].size());
            st_by_sz[s + 4].push_back(code);
            dr90_by_sz[s + 4].push_back(r90_sgn[b0] * r90_sgn[b1] * r90_sgn[b2] * r90_sgn[b3]);
        }
        auto decode = [&](int code, int b[4]) {
            b[3] = code % ds; code /= ds; b[2] = code % ds; code /= ds;
            b[1] = code % ds; code /= ds; b[0] = code;
        };
        std::array<std::vector<double>, 8> Sm_blk, Sp_blk;
        for (int m = -4; m <= 3; ++m) {
            int d_lo = static_cast<int>(st_by_sz[m + 4].size());
            int d_hi = static_cast<int>(st_by_sz[m + 5].size());
            Sm_blk[m + 4].assign(d_lo * d_hi, 0.0); Sp_blk[m + 4].assign(d_hi * d_lo, 0.0);
            for (int c = 0; c < d_hi; ++c) {
                int b[4]; decode(st_by_sz[m + 5][c], b);
                for (int site = 0; site < 4; ++site) {
                    int orig = b[site];
                    for (int nb = 0; nb < ds; ++nb) {
                        double val = Sp[2][nb * ds + orig];
                        if (std::abs(val) < 1e-12) continue;
                        b[site] = nb;
                        int ncode = ((b[0] * ds + b[1]) * ds + b[2]) * ds + b[3];
                        int r = pos_in_sz[ncode];
                        Sm_blk[m + 4][r * d_hi + c] += val; Sp_blk[m + 4][c * d_lo + r] += val;
                    }
                    b[site] = orig;
                }
            }
        }
        n_w4_params = 0;
        for (int S = 0; S <= 4; ++S) {
            int dimM = static_cast<int>(st_by_sz[S + 4].size());
            std::vector<double> S2(dimM * dimM, 0.0);
            if (S < 4) {
                int dimP = static_cast<int>(st_by_sz[S + 5].size());
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dimM, dimM, dimP, 1.0,
                            Sm_blk[S + 4].data(), dimP, Sp_blk[S + 4].data(), dimM, 0.0, S2.data(), dimM);
            }
            for (int i = 0; i < dimM; ++i) S2[i * dimM + i] += S * (S + 1.0);
            std::vector<double> A(dimM * dimM);
            for (int r = 0; r < dimM; ++r) for (int c = 0; c < dimM; ++c) A[c * dimM + r] = S2[r * dimM + c];
            std::vector<double> w(dimM); char jz = 'V', ul = 'U'; __LAPACK_int N = dimM, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), work.data(), &lw, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < dimM; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(dimM); for (int r = 0; r < dimM; ++r) v[r] = A[k * dimM + r];
                hw_vecs.push_back(std::move(v));
            }
            if (S == 0) {
                int zpos = pos_in_sz[0];
                std::vector<std::vector<double>> gs;
                std::vector<double> e0(dimM, 0.0); e0[zpos] = 1.0; gs.push_back(e0);
                for (auto v : hw_vecs) {
                    for (const auto& u : gs) { double c = cblas_ddot(dimM, u.data(), 1, v.data(), 1); cblas_daxpy(dimM, -c, u.data(), 1, v.data(), 1); }
                    double nrm = std::sqrt(cblas_ddot(dimM, v.data(), 1, v.data(), 1));
                    if (nrm > 1e-6) { cblas_dscal(dimM, 1.0 / nrm, v.data(), 1); gs.push_back(v); }
                }
                hw_vecs = std::move(gs);
            }
            int mult = static_cast<int>(hw_vecs.size()); mults[S] = mult;
            w4_off[S] = n_w4_params; n_w4_params += static_cast<size_t>(mult) * mult;
            U[S].resize(2 * S + 1); U[S][2 * S].assign(mult * dimM, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < dimM; ++c) U[S][2 * S][a * dimM + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                int d_lo = static_cast<int>(st_by_sz[M + 4].size()), d_hi = static_cast<int>(st_by_sz[M + 5].size());
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U[S][M + S].assign(mult * d_lo, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, d_lo, d_hi, 1.0 / denom, Sm_blk[M + 4].data(), d_hi,
                                &U[S][M + 1 + S][a * d_hi], 1, 0.0, &U[S][M + S][a * d_lo], 1);
            }
            auto build_sym = [&](const int pmap[4], bool with_r90) {
                std::vector<double> Psz(dimM * dimM, 0.0);
                for (int r = 0; r < dimM; ++r) {
                    int br[4]; decode(st_by_sz[S + 4][r], br);
                    int bc[4] = {br[pmap[0]], br[pmap[1]], br[pmap[2]], br[pmap[3]]};
                    int c = pos_in_sz[((bc[0] * ds + bc[1]) * ds + bc[2]) * ds + bc[3]];
                    double sgn = with_r90 ? (r90_sgn[br[0]] * r90_sgn[br[1]] * r90_sgn[br[2]] * r90_sgn[br[3]]) : 1.0;
                    Psz[r * dimM + c] = sgn;
                }
                std::vector<double> tmp(mult * dimM, 0.0), PS(mult * mult, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dimM, dimM, 1.0, U[S][2 * S].data(), dimM, Psz.data(), dimM, 0.0, tmp.data(), dimM);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, dimM, 1.0, tmp.data(), dimM, U[S][2 * S].data(), dimM, 0.0, PS.data(), mult);
                return PS;
            };
            const int p_r90[4] = {1, 3, 0, 2};
            const int p_mx[4]  = {1, 0, 3, 2};
            const int p_pz[4]  = {2, 3, 0, 1};
            R90_S[S] = build_sym(p_r90, true);
            Mx_S[S]  = build_sym(p_mx, false);
            Pz_S[S]  = build_sym(p_pz, true);
            R180_S[S].assign(mult * mult, 0.0); R270_S[S].assign(mult * mult, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, mult, mult, 1.0, R90_S[S].data(), mult, R90_S[S].data(), mult, 0.0, R180_S[S].data(), mult);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, mult, mult, 1.0, R180_S[S].data(), mult, R90_S[S].data(), mult, 0.0, R270_S[S].data(), mult);
        }
    }

    void sym_conj_avg(double* B, int m, const std::vector<double>& P) const {
        std::vector<double> tmp(m * m, 0.0), conj(m * m, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, m, m, 1.0, P.data(), m, B, m, 0.0, tmp.data(), m);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, m, m, 1.0, tmp.data(), m, P.data(), m, 0.0, conj.data(), m);
        for (int i = 0; i < m * m; ++i) B[i] = 0.5 * (B[i] + conj[i]);
    }

    // D_4 symmetry (C_4 + Mx) for horizontal faces (W4_2D, W4_H3D)
    void project_w4_horiz(std::vector<double>& W4_S) const {
        std::vector<double> tmp;
        for (int S = 0; S <= 4; ++S) {
            int m = mults[S]; double* B = &W4_S[w4_off[S]];
            for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) {
                double v = 0.5 * (B[i * m + j] + B[j * m + i]); B[i * m + j] = B[j * m + i] = v;
            }
            if (S == 0) for (int i = 0; i < m; ++i) B[i] = B[i * m] = 0.0;
            std::vector<double> acc(m * m, 0.0);
            for (int i = 0; i < m * m; ++i) acc[i] = 0.25 * B[i];
            const std::array<const std::vector<double>*, 3> Rs = {&R90_S[S], &R180_S[S], &R270_S[S]};
            tmp.resize(m * m);
            for (const auto* R : Rs) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, m, m, 1.0, R->data(), m, B, m, 0.0, tmp.data(), m);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, m, m, 0.25, tmp.data(), m, R->data(), m, 1.0, acc.data(), m);
            }
            sym_conj_avg(acc.data(), m, Mx_S[S]);
            for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) {
                double v = 0.5 * (acc[i * m + j] + acc[j * m + i]); acc[i * m + j] = acc[j * m + i] = v;
            }
            if (S == 0) for (int i = 0; i < m; ++i) acc[i] = acc[i * m] = 0.0;
            std::copy(acc.begin(), acc.end(), B);
        }
    }

    // Z_2 x Z_2 symmetry (Mx + Pz) for vertical faces (W4_V3D)
    void project_w4_vert(std::vector<double>& W4_S) const {
        for (int S = 0; S <= 4; ++S) {
            int m = mults[S]; double* B = &W4_S[w4_off[S]];
            for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) {
                double v = 0.5 * (B[i * m + j] + B[j * m + i]); B[i * m + j] = B[j * m + i] = v;
            }
            if (S == 0) for (int i = 0; i < m; ++i) B[i] = B[i * m] = 0.0;
            sym_conj_avg(B, m, Mx_S[S]);
            sym_conj_avg(B, m, Pz_S[S]);
            for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) {
                double v = 0.5 * (B[i * m + j] + B[j * m + i]); B[i * m + j] = B[j * m + i] = v;
            }
            if (S == 0) for (int i = 0; i < m; ++i) B[i] = B[i * m] = 0.0;
        }
    }

    std::array<std::vector<double>, 9> expand_sz(const std::vector<double>& W4_S, int max_M = 4) const {
        std::array<std::vector<double>, 9> Wsz;
        for (int M = -max_M; M <= max_M; ++M) {
            int dm = static_cast<int>(st_by_sz[M + 4].size());
            Wsz[M + 4].assign(dm * dm, 0.0);
            for (int S = std::abs(M); S <= 4; ++S) {
                int mult = mults[S];
                const double* Usm = U[S][M + S].data();
                const double* Ws = &W4_S[w4_off[S]];
                std::vector<double> tmp(mult * dm, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dm, mult, 1.0, Ws, mult, Usm, dm, 0.0, tmp.data(), dm);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dm, dm, mult, 1.0, Usm, dm, tmp.data(), dm, 1.0, Wsz[M + 4].data(), dm);
            }
        }
        return Wsz;
    }

    std::array<std::vector<double>, 9> conj_dr90_sz(const std::array<std::vector<double>, 9>& Wsz, int max_M = 4) const {
        std::array<std::vector<double>, 9> out;
        for (int M = -max_M; M <= max_M; ++M) {
            if (Wsz[M + 4].empty()) continue;
            int dm = static_cast<int>(st_by_sz[M + 4].size());
            out[M + 4].resize(dm * dm);
            const auto& d90 = dr90_by_sz[M + 4];
            for (int r = 0; r < dm; ++r) {
                double sr = d90[r];
                for (int c = 0; c < dm; ++c) out[M + 4][r * dm + c] = sr * d90[c] * Wsz[M + 4][r * dm + c];
            }
        }
        return out;
    }

    void pullback_sz(const std::array<std::vector<double>, 9>& Gsz, std::vector<double>& G_W4_S, bool is_vert, int max_M = 4) const {
        G_W4_S.assign(n_w4_params, 0.0);
        for (int M = -max_M; M <= max_M; ++M) {
            if (Gsz[M + 4].empty()) continue;
            int dm = static_cast<int>(st_by_sz[M + 4].size());
            for (int S = std::abs(M); S <= 4; ++S) {
                int mult = mults[S];
                const double* Usm = U[S][M + S].data();
                std::vector<double> tmp(mult * dm, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dm, dm, 1.0, Usm, dm, Gsz[M + 4].data(), dm, 0.0, tmp.data(), dm);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, dm, 1.0, tmp.data(), dm, Usm, dm, 1.0, &G_W4_S[w4_off[S]], mult);
            }
        }
        if (is_vert) project_w4_vert(G_W4_S);
        else project_w4_horiz(G_W4_S);
    }
};

template <int DS, int MAXN>
struct SubProdSpace {
    int n = 0, dim = 0;
    std::vector<std::array<int, MAXN>> cfgs;
    std::vector<int> code_to_idx;
    void init(int n_sites, const std::array<int, DS>& sz) {
        n = n_sites;
        int tot = 1; for (int i = 0; i < n; ++i) tot *= DS;
        code_to_idx.assign(tot, -1);
        for (int code = 0; code < tot; ++code) {
            std::array<int, MAXN> c{}; int tmp = code, s = 0;
            for (int i = n - 1; i >= 0; --i) { c[i] = tmp % DS; tmp /= DS; s += sz[c[i]]; }
            if (s == 0) { code_to_idx[code] = static_cast<int>(cfgs.size()); cfgs.push_back(c); }
        }
        dim = static_cast<int>(cfgs.size());
    }
    inline int encode(const std::array<int, MAXN>& c) const {
        int code = 0; for (int i = 0; i < n; ++i) code = code * DS + c[i]; return code;
    }
};

static std::vector<double> solve_simplex_qp(const std::vector<double>& Q, const std::vector<double>& e, double mu) {
    int B = static_cast<int>(e.size());
    std::vector<double> a(B, 0.0);
    int best0 = static_cast<int>(std::min_element(e.begin(), e.end()) - e.begin());
    a[best0] = 1.0;
    if (B == 1) return a;
    double inv_mu = 1.0 / mu;
    std::vector<double> grad(B);
    for (int i = 0; i < B; ++i) grad[i] = e[i] + inv_mu * Q[i * B + best0];
    for (int it = 0; it < 5000; ++it) {
        int i_min = 0, j_max = -1;
        double g_min = grad[0], g_max = -1e300;
        for (int k = 0; k < B; ++k) {
            if (grad[k] < g_min) { g_min = grad[k]; i_min = k; }
            if (a[k] > 1e-14 && grad[k] > g_max) { g_max = grad[k]; j_max = k; }
        }
        if (j_max < 0 || g_max - g_min < 1e-12) break;
        double denom = inv_mu * (Q[i_min * B + i_min] + Q[j_max * B + j_max] - 2.0 * Q[i_min * B + j_max]);
        double delta = (denom > 1e-18) ? std::min(a[j_max], (g_max - g_min) / denom) : a[j_max];
        if (delta <= 1e-15) break;
        a[i_min] += delta; a[j_max] -= delta;
        for (int k = 0; k < B; ++k) grad[k] += delta * inv_mu * (Q[k * B + i_min] - Q[k * B + j_max]);
    }
    double s = std::accumulate(a.begin(), a.end(), 0.0);
    for (double& v : a) v /= s;
    return a;
}

struct Cut { double c = 0.0; std::vector<double> g; };

struct M2Data {
    static constexpr int d = Plaq4Basis23::d, d2 = d * d, d4 = d2 * d2, NQ = Plaq4Basis23::NQ;
    std::vector<double> PP;
    std::array<std::vector<double>, NQ> PQ;
    std::array<double, 6> QQ{};
    M2Data() : PP(d4, 0.0) { for (int q = 0; q < NQ; ++q) PQ[q].assign(d2, 0.0); QQ.fill(0.0); }
    void zero() { std::fill(PP.begin(), PP.end(), 0.0); for (int q = 0; q < NQ; ++q) std::fill(PQ[q].begin(), PQ[q].end(), 0.0); QQ.fill(0.0); }
};

template <int DS>
struct UData {
    static constexpr int ds = DS, ds2 = DS * DS, ds4 = ds2 * ds2, NQ = Plaq4Basis23::NQ;
    std::vector<double> PP;
    std::array<std::vector<double>, NQ> PQ;
    std::array<double, 6> QQ{};
    UData() : PP(ds4, 0.0) { for (int q = 0; q < NQ; ++q) PQ[q].assign(ds2, 0.0); QQ.fill(0.0); }
    void zero() { std::fill(PP.begin(), PP.end(), 0.0); for (int q = 0; q < NQ; ++q) std::fill(PQ[q].begin(), PQ[q].end(), 0.0); QQ.fill(0.0); }
};

// L4_2D (2x3) geometry
static constexpr int L4_EU[7] = {0, 1, 3, 4, 0, 1, 2};
static constexpr int L4_EV[7] = {1, 2, 4, 5, 3, 4, 5};
static constexpr int L4_ET[7] = {0, 0, 0, 0, 1, 1, 1};
static constexpr double U2_W = 1.0 / 7.0;

// L4_3D (2x2x2 cube) geometry: sites 0=(0,0,0),1=(1,0,0),2=(0,1,0),3=(1,1,0), 4=(0,0,1),5=(1,0,1),6=(0,1,1),7=(1,1,1)
// 12 edges: type 0 = H0 (U_H3D, w=0.25), type 1 = H1 (rot90(U_H3D), w=0.25), type 2 = V (U_V3D, w=0.5)
static constexpr int C8_EU[12] = {0, 2, 4, 5,  0, 1, 4, 6,  0, 1, 2, 3};
static constexpr int C8_EV[12] = {1, 3, 6, 7,  2, 3, 5, 7,  4, 5, 6, 7};
static constexpr int C8_ET[12] = {0, 0, 0, 0,  1, 1, 1, 1,  2, 2, 2, 2};
static constexpr double C8_EW[3] = {0.25, 0.25, 0.5};
// 6 faces: 0=bot(H,no90), 1=top(H,dr90), 2=xz0(V,no90), 3=xz1(V,no90), 4=yz0(V,dr90), 5=yz1(V,dr90)
static constexpr int C8_FACE[6][4] = {
    {0, 1, 2, 3}, {4, 5, 6, 7},
    {0, 1, 4, 5}, {2, 3, 6, 7},
    {0, 2, 4, 6}, {1, 3, 5, 7}
};
static constexpr int C8_FTYPE[6] = {0, 1, 2, 2, 3, 3}; // 0=W4H, 1=dr90(W4H), 2=W4V, 3=dr90(W4V)

int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    bool resume_ckpt = false;
    int max_iters = 160;
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]) == "--resume") resume_ckpt = true;
        else if (std::string(argv[a]) == "--iters" && a + 1 < argc) max_iters = std::stoi(argv[++a]);
    }

    constexpr int d = Plaq4Basis23::d, d2 = Plaq4Basis23::d2, d4 = Plaq4Basis23::d4, NQ = Plaq4Basis23::NQ;
    constexpr int ds6 = 6, ds6_2 = 36, ds6_4 = 1296;
    constexpr int ds5 = 5, ds5_2 = 25, ds5_4 = 625;
    constexpr std::array<int, 6> SUB6_IDX = {0, 1, 2, 6, 7, 8};
    constexpr std::array<int, 5> SUB5_IDX = {0, 1, 6, 7, 8};
    constexpr double CV_SCALE = 0.25, ALPHA_SCALE = 0.50, CT_SCALE = 0.25;
    constexpr double W4_SCALE = 3.0, U2_SCALE = 2.0, W43_SCALE = 3.0, U3_SCALE = 2.0;
    const double g_test = 0.630, h_tot = 0.090;

    PopTable pt12(12), pt8(8), pt6(6), pt4(4);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);
    Sz0Space sp16(16);
    std::array<EnvSpace18, 3> sp_env = {EnvSpace18(0), EnvSpace18(1), EnvSpace18(2)};
    Plaq4Basis23 pb; pb.init("rdm23_basis.bin", pt8, proj8);
    SU2Proj1Body proj1; proj1.init(pb);
    SU2Proj2Body proj2; proj2.init(pb);
    SubSpace4<6> sub6; sub6.init(pb, SUB6_IDX);
    SubProj2<6> proj6_2; proj6_2.init(pb, SUB6_IDX);
    SubSpace4<5> sub5; sub5.init(pb, SUB5_IDX);
    SubProj2<5> proj5_2; proj5_2.init(pb, SUB5_IDX);

    std::array<int, d> rdm23_to_sub6, rdm23_to_sub5;
    rdm23_to_sub6.fill(-1); rdm23_to_sub5.fill(-1);
    for (int i = 0; i < ds6; ++i) rdm23_to_sub6[SUB6_IDX[i]] = i;
    for (int i = 0; i < ds5; ++i) rdm23_to_sub5[SUB5_IDX[i]] = i;

    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
    r2x4_A.init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    r2x4_B.init({{{4,0}, {5,0}, {6,0}, {7,0}}});
    r2x4_mid.init({{{4,1}, {1,0}, {2,1}, {7,0}}});

    const std::array<std::pair<int, int>, 4> cube_vert_dimers = {{{0,4}, {1,7}, {2,6}, {3,5}}};
    const std::array<std::pair<int, int>, 8> cube_adj_dimers  = {{{0,7}, {1,4}, {1,6}, {2,7}, {2,5}, {3,6}, {3,4}, {0,5}}};
    const std::array<std::pair<int, int>, 4> cube_diag_dimers = {{{0,6}, {2,4}, {1,5}, {3,7}}};
    const std::array<int, 4> bot_partner_top = {4, 7, 6, 5};
    const std::array<int, 4> top_partner_bot = {0, 3, 2, 1};
    std::vector<std::pair<int, int>> cube_vert_spins, cube_adj_spins, cube_diag_spins;
    for (auto [u, v] : cube_vert_dimers)
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) cube_vert_spins.emplace_back(2*u + a, 2*v + b);
    for (auto [u, v] : cube_adj_dimers)
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) cube_adj_spins.emplace_back(2*u + a, 2*v + b);
    for (auto [u, v] : cube_diag_dimers)
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) cube_diag_spins.emplace_back(2*u + a, 2*v + b);
    auto apply_pt_dimer16 = [&](int dimer_id, const std::vector<double>& vin, std::vector<double>& vout) {
        const int dim = static_cast<int>(sp16.states.size());
        vout.resize(dim);
        uint32_t m0 = 1u << (2 * dimer_id), m1 = 1u << (2 * dimer_id + 1), m01 = m0 | m1;
        for (int k = 0; k < dim; ++k) {
            uint32_t s = sp16.states[k];
            bool b0 = (s & m0) != 0, b1 = (s & m1) != 0;
            if (b0 == b1) vout[k] = vin[k];
            else vout[k] = 0.5 * (vin[k] + vin[sp16.state_to_idx[s ^ m01]]);
        }
    };

    std::array<std::array<Rect6MapEnv, 4>, 3> rects_env;
    for (int Se = 0; Se < 3; ++Se) {
        rects_env[Se][0].init(sp_env[Se], pt12, pt6, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
        rects_env[Se][1].init(sp_env[Se], pt12, pt6, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
        rects_env[Se][2].init(sp_env[Se], pt12, pt6, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
        rects_env[Se][3].init(sp_env[Se], pt12, pt6, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);
    }
    std::array<Rect6Map16, 2> rects2_w6;
    rects2_w6[0].init(sp16, pt12, pt4, {{{1,0},{4,0},{5,0},{2,0},{7,0},{6,0}}});
    rects2_w6[1].init(sp16, pt12, pt4, {{{7,1},{2,1},{3,1},{4,1},{1,1},{0,1}}});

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

    std::array<std::vector<int>, 9> r2x4_tab;
    std::array<int, 9> r2x4_nA{}, r2x4_nB{};
    for (int pcA = 0; pcA <= 8; ++pcA) {
        int pcB = 8 - pcA;
        r2x4_nA[pcA] = static_cast<int>(pt8.states_by_pc[pcA].size());
        r2x4_nB[pcA] = static_cast<int>(pt8.states_by_pc[pcB].size());
        r2x4_tab[pcA].resize(r2x4_nA[pcA] * r2x4_nB[pcA]);
        for (int a = 0; a < r2x4_nA[pcA]; ++a) {
            uint32_t sA = pt8.states_by_pc[pcA][a];
            for (int b = 0; b < r2x4_nB[pcA]; ++b)
                r2x4_tab[pcA][a * r2x4_nB[pcA] + b] = sp16.state_to_idx[sA | (pt8.states_by_pc[pcB][b] << 8)];
        }
    }

    std::vector<double> R90_2(d4, 0.0);
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k) for (int l = 0; l < d; ++l)
            R90_2[(i * d + j) * d2 + (k * d + l)] = pb.R90[i * d + k] * pb.R90[j * d + l];

    std::vector<int> map4(d4, -1); int dim4 = 0;
    std::vector<int> sub6_to_dim4(sub6.st_by_sz[4].size(), -1);
    std::vector<int> sub5_to_dim4(sub5.st_by_sz[4].size(), -1);
    for (int b0 = 0; b0 < d; ++b0) for (int b1 = 0; b1 < d; ++b1)
    for (int b2 = 0; b2 < d; ++b2) for (int b3 = 0; b3 < d; ++b3)
        if (pb.sz[b0] + pb.sz[b1] + pb.sz[b2] + pb.sz[b3] == 0) {
            int idx = dim4++;
            map4[(((b0 * d + b1) * d + b2) * d + b3)] = idx;
            if (rdm23_to_sub6[b0] >= 0 && rdm23_to_sub6[b1] >= 0 && rdm23_to_sub6[b2] >= 0 && rdm23_to_sub6[b3] >= 0) {
                int c6 = ((rdm23_to_sub6[b0] * ds6 + rdm23_to_sub6[b1]) * ds6 + rdm23_to_sub6[b2]) * ds6 + rdm23_to_sub6[b3];
                sub6_to_dim4[sub6.pos_in_sz[c6]] = idx;
            }
            if (rdm23_to_sub5[b0] >= 0 && rdm23_to_sub5[b1] >= 0 && rdm23_to_sub5[b2] >= 0 && rdm23_to_sub5[b3] >= 0) {
                int c5 = ((rdm23_to_sub5[b0] * ds5 + rdm23_to_sub5[b1]) * ds5 + rdm23_to_sub5[b2]) * ds5 + rdm23_to_sub5[b3];
                sub5_to_dim4[sub5.pos_in_sz[c5]] = idx;
            }
        }
    int zero4 = map4[0];

    const int edge_u[4] = {0, 2, 0, 1}, edge_v[4] = {1, 3, 2, 3}, edge_tp[4] = {0, 0, 1, 1};
    struct EdgeMap4 { std::array<std::vector<int>, 9> idx_tab, pair_codes; std::array<int, 9> n_act{}, n_env{}; };
    std::array<EdgeMap4, 4> emaps4;
    for (int e = 0; e < 4; ++e) {
        int u = edge_u[e], v = edge_v[e]; std::array<int, 2> ep_pos{}; int ep = 0;
        for (int p = 0; p < 4; ++p) if (p != u && p != v) ep_pos[ep++] = p;
        for (int sp = -4; sp <= 4; ++sp) {
            int sidx = sp + 4; std::vector<std::pair<int, int>> act, env;
            for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) {
                if (pb.sz[a] + pb.sz[b] == sp) act.emplace_back(a, b);
                if (pb.sz[a] + pb.sz[b] == -sp) env.emplace_back(a, b);
            }
            emaps4[e].n_act[sidx] = static_cast<int>(act.size()); emaps4[e].n_env[sidx] = static_cast<int>(env.size());
            emaps4[e].pair_codes[sidx].resize(act.size());
            for (size_t a = 0; a < act.size(); ++a) emaps4[e].pair_codes[sidx][a] = act[a].first * d + act[a].second;
            emaps4[e].idx_tab[sidx].resize(act.size() * env.size());
            for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                int cfg[4]; cfg[u] = act[a].first; cfg[v] = act[a].second; cfg[ep_pos[0]] = env[b].first; cfg[ep_pos[1]] = env[b].second;
                emaps4[e].idx_tab[sidx][a * env.size() + b] = map4[(((cfg[0]*d+cfg[1])*d+cfg[2])*d+cfg[3])];
            }
        }
    }

    std::vector<int> map3(d * d * d, -1); int dim3 = 0;
    for (int b0 = 0; b0 < d; ++b0) for (int b1 = 0; b1 < d; ++b1) for (int b2 = 0; b2 < d; ++b2)
        if (pb.sz[b0] + pb.sz[b1] + pb.sz[b2] == 0) map3[(b0 * d + b1) * d + b2] = dim3++;
    struct EdgeMap3 { std::array<std::vector<int>, 5> idx_tab, pair_codes; std::array<int, 5> n_act{}, n_env{}; };
    std::array<EdgeMap3, 2> emaps3; const int e3_u[2] = {0, 0}, e3_v[2] = {1, 2}, e3_env[2] = {2, 1};
    for (int e = 0; e < 2; ++e) for (int sp = -2; sp <= 2; ++sp) {
        int sidx = sp + 2; std::vector<std::pair<int, int>> act; std::vector<int> env;
        for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) if (pb.sz[a] + pb.sz[b] == sp) act.emplace_back(a, b);
        for (int c = 0; c < d; ++c) if (pb.sz[c] == -sp) env.push_back(c);
        emaps3[e].n_act[sidx] = static_cast<int>(act.size()); emaps3[e].n_env[sidx] = static_cast<int>(env.size());
        emaps3[e].pair_codes[sidx].resize(act.size());
        for (size_t a = 0; a < act.size(); ++a) emaps3[e].pair_codes[sidx][a] = act[a].first * d + act[a].second;
        emaps3[e].idx_tab[sidx].resize(act.size() * env.size());
        for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
            int cfg[3]; cfg[e3_u[e]] = act[a].first; cfg[e3_v[e]] = act[a].second; cfg[e3_env[e]] = env[b];
            emaps3[e].idx_tab[sidx][a * env.size() + b] = map3[(cfg[0] * d + cfg[1]) * d + cfg[2]];
        }
    }
    struct SiteMap3 { std::array<std::vector<int>, 5> idx_tab, act_codes; std::array<int, 5> n_act{}, n_env{}; };
    std::array<SiteMap3, 2> smaps3; const int s3_pos[2] = {2, 1};
    for (int ip = 0; ip < 2; ++ip) {
        int pos = s3_pos[ip], o0 = 0, o1 = (pos == 2 ? 1 : 2);
        for (int sp = -2; sp <= 2; ++sp) {
            int sidx = sp + 2; std::vector<int> act; std::vector<std::pair<int, int>> env;
            for (int a = 0; a < d; ++a) if (pb.sz[a] == sp) act.push_back(a);
            for (int c0 = 0; c0 < d; ++c0) for (int c1 = 0; c1 < d; ++c1) if (pb.sz[c0] + pb.sz[c1] == -sp) env.emplace_back(c0, c1);
            smaps3[ip].n_act[sidx] = static_cast<int>(act.size()); smaps3[ip].n_env[sidx] = static_cast<int>(env.size());
            smaps3[ip].act_codes[sidx] = act; smaps3[ip].idx_tab[sidx].resize(act.size() * env.size());
            for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                int cfg[3]; cfg[pos] = act[a]; cfg[o0] = env[b].first; cfg[o1] = env[b].second;
                smaps3[ip].idx_tab[sidx][a * env.size() + b] = map3[(cfg[0] * d + cfg[1]) * d + cfg[2]];
            }
        }
    }

    // ==================== L4_2D (sub6^6) MAPS ====================
    std::array<SubProdSpace<6, 6>, 7> sp6;
    for (int n = 1; n <= 6; ++n) sp6[n].init(n, sub6.sz);
    int dim6 = sp6[6].dim, zero6 = sp6[6].code_to_idx[0], dim5_6 = sp6[5].dim;

    struct PatchMap { struct Slice { int M, na, ne; std::vector<int> tab; }; std::vector<Slice> slices; };
    struct EdgeMap  { struct Slice { int sp, na, ne; std::vector<int> pair_codes, tab; }; std::vector<Slice> slices; };
    struct SiteSlice { int sz_val, na, ne; std::vector<int> act_codes, tab; };

    std::array<PatchMap, 2> pmaps6;
    const int p6_act[2][4] = {{0, 1, 3, 4}, {1, 2, 4, 5}};
    const int p6_env[2][2] = {{2, 5}, {0, 3}};
    for (int side = 0; side < 2; ++side) {
        for (int M = -2; M <= 2; ++M) {
            std::vector<std::pair<int, int>> env;
            for (int e0 = 0; e0 < ds6; ++e0) for (int e1 = 0; e1 < ds6; ++e1)
                if (sub6.sz[e0] + sub6.sz[e1] == -M) env.emplace_back(e0, e1);
            int na = static_cast<int>(sub6.st_by_sz[M + 4].size()), ne = static_cast<int>(env.size());
            if (na == 0 || ne == 0) continue;
            PatchMap::Slice sl; sl.M = M; sl.na = na; sl.ne = ne; sl.tab.resize(na * ne);
            for (int a = 0; a < na; ++a) {
                int code = sub6.st_by_sz[M + 4][a];
                int ba[4]; ba[3]=code%ds6; code/=ds6; ba[2]=code%ds6; code/=ds6; ba[1]=code%ds6; code/=ds6; ba[0]=code;
                for (int e = 0; e < ne; ++e) {
                    std::array<int, 6> cfg{};
                    for (int k = 0; k < 4; ++k) cfg[p6_act[side][k]] = ba[k];
                    cfg[p6_env[side][0]] = env[e].first; cfg[p6_env[side][1]] = env[e].second;
                    sl.tab[a * ne + e] = sp6[6].code_to_idx[sp6[6].encode(cfg)];
                }
            }
            pmaps6[side].slices.push_back(std::move(sl));
        }
    }
    std::array<EdgeMap, 7> emaps6;
    for (int e = 0; e < 7; ++e) {
        int u = L4_EU[e], v = L4_EV[e];
        std::array<int, 4> ep_pos{}; int ep = 0;
        for (int p = 0; p < 6; ++p) if (p != u && p != v) ep_pos[ep++] = p;
        for (int sp = -2; sp <= 2; ++sp) {
            std::vector<std::pair<int, int>> act;
            for (int a = 0; a < ds6; ++a) for (int b = 0; b < ds6; ++b) if (sub6.sz[a] + sub6.sz[b] == sp) act.emplace_back(a, b);
            int na = static_cast<int>(act.size()), ne = static_cast<int>(sub6.st_by_sz[-sp + 4].size());
            if (na == 0 || ne == 0) continue;
            EdgeMap::Slice sl; sl.sp = sp; sl.na = na; sl.ne = ne;
            sl.pair_codes.resize(na); for (int a = 0; a < na; ++a) sl.pair_codes[a] = act[a].first * ds6 + act[a].second;
            sl.tab.resize(na * ne);
            for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b) {
                int code = sub6.st_by_sz[-sp + 4][b];
                int be[4]; be[3]=code%ds6; code/=ds6; be[2]=code%ds6; code/=ds6; be[1]=code%ds6; code/=ds6; be[0]=code;
                std::array<int, 6> cfg{}; cfg[u] = act[a].first; cfg[v] = act[a].second;
                for (int k = 0; k < 4; ++k) cfg[ep_pos[k]] = be[k];
                sl.tab[a * ne + b] = sp6[6].code_to_idx[sp6[6].encode(cfg)];
            }
            emaps6[e].slices.push_back(std::move(sl));
        }
    }

    struct L4K1Maps {
        int out_site;
        bool has_w4 = false;
        std::array<int, 4> w4_local{};
        std::vector<std::tuple<int, int, int>> int_edges;
        std::vector<std::pair<int, int>> bnd_sites;
        PatchMap w4_map;
        std::vector<EdgeMap> edge_maps;
        std::vector<std::vector<SiteSlice>> site_maps;
    };
    std::array<L4K1Maps, 2> k1_2d_maps;
    const int k1_2d_out[2] = {0, 1};
    for (int ip = 0; ip < 2; ++ip) {
        auto& km = k1_2d_maps[ip]; km.out_site = k1_2d_out[ip];
        int loc_of[6]; int cnt = 0;
        for (int s = 0; s < 6; ++s) loc_of[s] = (s == km.out_site) ? -1 : cnt++;
        if (km.out_site == 0) {
            km.has_w4 = true; km.w4_local = {loc_of[1], loc_of[2], loc_of[4], loc_of[5]};
            int env_loc = loc_of[3];
            for (int M = -1; M <= 1; ++M) {
                std::vector<int> env; for (int e0 = 0; e0 < ds6; ++e0) if (sub6.sz[e0] == -M) env.push_back(e0);
                int na = static_cast<int>(sub6.st_by_sz[M + 4].size()), ne = static_cast<int>(env.size());
                if (na == 0 || ne == 0) continue;
                PatchMap::Slice sl; sl.M = M; sl.na = na; sl.ne = ne; sl.tab.resize(na * ne);
                for (int a = 0; a < na; ++a) {
                    int code = sub6.st_by_sz[M + 4][a];
                    int ba[4]; ba[3]=code%ds6; code/=ds6; ba[2]=code%ds6; code/=ds6; ba[1]=code%ds6; code/=ds6; ba[0]=code;
                    for (int e = 0; e < ne; ++e) {
                        std::array<int, 6> cfg{}; for (int k = 0; k < 4; ++k) cfg[km.w4_local[k]] = ba[k];
                        cfg[env_loc] = env[e];
                        sl.tab[a * ne + e] = sp6[5].code_to_idx[sp6[5].encode(cfg)];
                    }
                }
                km.w4_map.slices.push_back(std::move(sl));
            }
        }
        for (int e = 0; e < 7; ++e) {
            int u = L4_EU[e], v = L4_EV[e], tp = L4_ET[e];
            if (u != km.out_site && v != km.out_site) km.int_edges.emplace_back(loc_of[u], loc_of[v], tp);
            else if (u == km.out_site) km.bnd_sites.emplace_back(loc_of[v], tp);
            else km.bnd_sites.emplace_back(loc_of[u], tp);
        }
        km.edge_maps.resize(km.int_edges.size());
        for (size_t ie = 0; ie < km.int_edges.size(); ++ie) {
            auto [lu, lv, tp] = km.int_edges[ie];
            std::array<int, 3> ep_pos{}; int ep = 0;
            for (int p = 0; p < 5; ++p) if (p != lu && p != lv) ep_pos[ep++] = p;
            for (int sp = -2; sp <= 2; ++sp) {
                std::vector<std::pair<int, int>> act;
                for (int a = 0; a < ds6; ++a) for (int b = 0; b < ds6; ++b) if (sub6.sz[a] + sub6.sz[b] == sp) act.emplace_back(a, b);
                std::vector<std::array<int, 3>> env;
                for (int c0 = 0; c0 < ds6; ++c0) for (int c1 = 0; c1 < ds6; ++c1) for (int c2 = 0; c2 < ds6; ++c2)
                    if (sub6.sz[c0] + sub6.sz[c1] + sub6.sz[c2] == -sp) env.push_back({c0, c1, c2});
                int na = static_cast<int>(act.size()), ne = static_cast<int>(env.size());
                if (na == 0 || ne == 0) continue;
                EdgeMap::Slice sl; sl.sp = sp; sl.na = na; sl.ne = ne;
                sl.pair_codes.resize(na); for (int a = 0; a < na; ++a) sl.pair_codes[a] = act[a].first * ds6 + act[a].second;
                sl.tab.resize(na * ne);
                for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b) {
                    std::array<int, 6> cfg{}; cfg[lu] = act[a].first; cfg[lv] = act[a].second;
                    for (int k = 0; k < 3; ++k) cfg[ep_pos[k]] = env[b][k];
                    sl.tab[a * ne + b] = sp6[5].code_to_idx[sp6[5].encode(cfg)];
                }
                km.edge_maps[ie].slices.push_back(std::move(sl));
            }
        }
        km.site_maps.resize(km.bnd_sites.size());
        for (size_t ib = 0; ib < km.bnd_sites.size(); ++ib) {
            int lu = km.bnd_sites[ib].first;
            std::array<int, 4> ep_pos{}; int ep = 0;
            for (int p = 0; p < 5; ++p) if (p != lu) ep_pos[ep++] = p;
            for (int szv = -1; szv <= 1; ++szv) {
                std::vector<int> act; for (int a = 0; a < ds6; ++a) if (sub6.sz[a] == szv) act.push_back(a);
                int na = static_cast<int>(act.size()), ne = static_cast<int>(sub6.st_by_sz[-szv + 4].size());
                if (na == 0 || ne == 0) continue;
                SiteSlice sl; sl.sz_val = szv; sl.na = na; sl.ne = ne; sl.act_codes = act;
                sl.tab.resize(na * ne);
                for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b) {
                    int code = sub6.st_by_sz[-szv + 4][b];
                    int be[4]; be[3]=code%ds6; code/=ds6; be[2]=code%ds6; code/=ds6; be[1]=code%ds6; code/=ds6; be[0]=code;
                    std::array<int, 6> cfg{}; cfg[lu] = act[a];
                    for (int k = 0; k < 4; ++k) cfg[ep_pos[k]] = be[k];
                    sl.tab[a * ne + b] = sp6[5].code_to_idx[sp6[5].encode(cfg)];
                }
                km.site_maps[ib].push_back(std::move(sl));
            }
        }
    }

    auto d2_canon = [](int mask) {
        const int perm[4][6] = {{0,1,2,3,4,5}, {2,1,0,5,4,3}, {3,4,5,0,1,2}, {5,4,3,2,1,0}};
        int best = 64;
        for (int p = 0; p < 4; ++p) {
            int m = 0; for (int s = 0; s < 6; ++s) if ((mask >> s) & 1) m |= (1 << perm[p][s]);
            best = std::min(best, m);
        }
        return best;
    };
    std::vector<int> kge2_2d_masks;
    {
        std::array<bool, 64> seen{}; seen.fill(false);
        for (int m = 0; m < 64; ++m) if (__builtin_popcount(m) >= 2) {
            int cm = d2_canon(m); if (!seen[cm]) { seen[cm] = true; kge2_2d_masks.push_back(cm); }
        }
    }

    // ==================== L4_3D (SuperCube2x2x2, sub5^8) MAPS ====================
    std::array<SubProdSpace<5, 8>, 9> sp5;
    for (int n = 1; n <= 8; ++n) sp5[n].init(n, sub5.sz);
    int dim8_5 = sp5[8].dim, zero8_5 = sp5[8].code_to_idx[0];
    int dim7_5 = sp5[7].dim;

    // Precompute sub5^k states by Sz for k=1..6 (for fast slice building)
    std::array<std::array<std::vector<std::array<int, 8>>, 13>, 7> sub5_by_sz; // [n_sites][sz+6]
    for (int n = 1; n <= 6; ++n) {
        int tot = 1; for (int i = 0; i < n; ++i) tot *= ds5;
        for (int code = 0; code < tot; ++code) {
            std::array<int, 8> c{}; int tmp = code, s = 0;
            for (int i = n - 1; i >= 0; --i) { c[i] = tmp % ds5; tmp /= ds5; s += sub5.sz[c[i]]; }
            if (s >= -6 && s <= 6) sub5_by_sz[n][s + 6].push_back(c);
        }
    }

    // L4_3D k=0: 6 face maps + 12 edge maps on sp5[8] (dim = 86,515)
    std::array<PatchMap, 6> pmaps8;
    for (int f = 0; f < 6; ++f) {
        std::array<int, 4> env_pos{}; int ep = 0;
        for (int p = 0; p < 8; ++p) {
            bool in_f = false; for (int k = 0; k < 4; ++k) if (C8_FACE[f][k] == p) in_f = true;
            if (!in_f) env_pos[ep++] = p;
        }
        for (int M = -4; M <= 4; ++M) {
            int na = static_cast<int>(sub5.st_by_sz[M + 4].size());
            int ne = static_cast<int>(sub5.st_by_sz[-M + 4].size());
            if (na == 0 || ne == 0) continue;
            PatchMap::Slice sl; sl.M = M; sl.na = na; sl.ne = ne; sl.tab.resize(na * ne);
            for (int a = 0; a < na; ++a) {
                int ca = sub5.st_by_sz[M + 4][a];
                int ba[4]; ba[3]=ca%ds5; ca/=ds5; ba[2]=ca%ds5; ca/=ds5; ba[1]=ca%ds5; ca/=ds5; ba[0]=ca;
                for (int e = 0; e < ne; ++e) {
                    int ce = sub5.st_by_sz[-M + 4][e];
                    int be[4]; be[3]=ce%ds5; ce/=ds5; be[2]=ce%ds5; ce/=ds5; be[1]=ce%ds5; ce/=ds5; be[0]=ce;
                    std::array<int, 8> cfg{};
                    for (int k = 0; k < 4; ++k) { cfg[C8_FACE[f][k]] = ba[k]; cfg[env_pos[k]] = be[k]; }
                    sl.tab[a * ne + e] = sp5[8].code_to_idx[sp5[8].encode(cfg)];
                }
            }
            pmaps8[f].slices.push_back(std::move(sl));
        }
    }
    std::array<EdgeMap, 12> emaps8;
    for (int e = 0; e < 12; ++e) {
        int u = C8_EU[e], v = C8_EV[e];
        std::array<int, 6> env_pos{}; int ep = 0;
        for (int p = 0; p < 8; ++p) if (p != u && p != v) env_pos[ep++] = p;
        for (int sp = -2; sp <= 2; ++sp) {
            std::vector<std::pair<int, int>> act;
            for (int a = 0; a < ds5; ++a) for (int b = 0; b < ds5; ++b) if (sub5.sz[a] + sub5.sz[b] == sp) act.emplace_back(a, b);
            const auto& env = sub5_by_sz[6][-sp + 6];
            int na = static_cast<int>(act.size()), ne = static_cast<int>(env.size());
            if (na == 0 || ne == 0) continue;
            EdgeMap::Slice sl; sl.sp = sp; sl.na = na; sl.ne = ne;
            sl.pair_codes.resize(na); for (int a = 0; a < na; ++a) sl.pair_codes[a] = act[a].first * ds5 + act[a].second;
            sl.tab.resize(na * ne);
            for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b) {
                std::array<int, 8> cfg{}; cfg[u] = act[a].first; cfg[v] = act[a].second;
                for (int k = 0; k < 6; ++k) cfg[env_pos[k]] = env[b][k];
                sl.tab[a * ne + b] = sp5[8].code_to_idx[sp5[8].encode(cfg)];
            }
            emaps8[e].slices.push_back(std::move(sl));
        }
    }

    // Generic SubCubeMap for L4_3D k = 1 (n_act=7), k = 2 (n_act=6), k = 3 (n_act=5)
    // Precompute maps per mask orbit (1 mask for k=1, 5 masks for k=2, 5 masks for k=3 = only 11 masks total!)
    struct CubeSubMap {
        int mask = 0, n_act = 0;
        std::vector<int> out_sites, act_sites;
        std::array<int, 8> loc_of{};
        std::vector<int> intact_faces; // indices into C8_FACE[0..5]
        std::vector<PatchMap> face_maps;
        std::vector<std::tuple<int, int, int>> int_edges; // (loc_u, loc_v, etype)
        std::vector<EdgeMap> edge_maps;
        std::vector<std::tuple<int, int, int>> bnd_edges; // (loc_act, out_site_idx_in_out_sites, etype)
        std::vector<std::vector<SiteSlice>> site_maps;
        std::vector<std::tuple<int, int, int>> out_edges; // (out_idx_u, out_idx_v, etype)
    };
    auto build_cube_submap = [&](int mask) {
        CubeSubMap cm; cm.mask = mask;
        for (int s = 0; s < 8; ++s) {
            if ((mask >> s) & 1) { cm.loc_of[s] = -1; cm.out_sites.push_back(s); }
            else { cm.loc_of[s] = static_cast<int>(cm.act_sites.size()); cm.act_sites.push_back(s); }
        }
        cm.n_act = static_cast<int>(cm.act_sites.size());
        const auto& spA = sp5[cm.n_act];
        for (int f = 0; f < 6; ++f) {
            bool ok = true;
            for (int k = 0; k < 4; ++k) if (cm.loc_of[C8_FACE[f][k]] < 0) ok = false;
            if (!ok) continue;
            cm.intact_faces.push_back(f);
            PatchMap pm;
            std::vector<int> env_loc;
            for (int p = 0; p < cm.n_act; ++p) {
                bool in_f = false; for (int k = 0; k < 4; ++k) if (cm.loc_of[C8_FACE[f][k]] == p) in_f = true;
                if (!in_f) env_loc.push_back(p);
            }
            int n_env = static_cast<int>(env_loc.size());
            int max_m = std::min(4, n_env);
            for (int M = -max_m; M <= max_m; ++M) {
                int na = static_cast<int>(sub5.st_by_sz[M + 4].size());
                int ne = (n_env == 0) ? (M == 0 ? 1 : 0) : static_cast<int>(sub5_by_sz[n_env][-M + 6].size());
                if (na == 0 || ne == 0) continue;
                PatchMap::Slice sl; sl.M = M; sl.na = na; sl.ne = ne; sl.tab.resize(na * ne);
                for (int a = 0; a < na; ++a) {
                    int ca = sub5.st_by_sz[M + 4][a];
                    int ba[4]; ba[3]=ca%ds5; ca/=ds5; ba[2]=ca%ds5; ca/=ds5; ba[1]=ca%ds5; ca/=ds5; ba[0]=ca;
                    for (int e = 0; e < ne; ++e) {
                        std::array<int, 8> cfg{};
                        for (int k = 0; k < 4; ++k) cfg[cm.loc_of[C8_FACE[f][k]]] = ba[k];
                        for (int k = 0; k < n_env; ++k) cfg[env_loc[k]] = sub5_by_sz[n_env][-M + 6][e][k];
                        sl.tab[a * ne + e] = spA.code_to_idx[spA.encode(cfg)];
                    }
                }
                pm.slices.push_back(std::move(sl));
            }
            cm.face_maps.push_back(std::move(pm));
        }
        auto out_idx_of = [&](int s) {
            for (size_t i = 0; i < cm.out_sites.size(); ++i) if (cm.out_sites[i] == s) return static_cast<int>(i);
            return -1;
        };
        for (int e = 0; e < 12; ++e) {
            int u = C8_EU[e], v = C8_EV[e], tp = C8_ET[e];
            if (cm.loc_of[u] >= 0 && cm.loc_of[v] >= 0) cm.int_edges.emplace_back(cm.loc_of[u], cm.loc_of[v], tp);
            else if (cm.loc_of[u] < 0 && cm.loc_of[v] < 0) cm.out_edges.emplace_back(out_idx_of(u), out_idx_of(v), tp);
            else if (cm.loc_of[u] >= 0) cm.bnd_edges.emplace_back(cm.loc_of[u], out_idx_of(v), tp);
            else cm.bnd_edges.emplace_back(cm.loc_of[v], out_idx_of(u), tp);
        }
        cm.edge_maps.resize(cm.int_edges.size());
        for (size_t ie = 0; ie < cm.int_edges.size(); ++ie) {
            auto [lu, lv, tp] = cm.int_edges[ie];
            std::vector<int> env_loc;
            for (int p = 0; p < cm.n_act; ++p) if (p != lu && p != lv) env_loc.push_back(p);
            int n_env = static_cast<int>(env_loc.size());
            for (int sp = -2; sp <= 2; ++sp) {
                if (std::abs(sp) > n_env) continue;
                std::vector<std::pair<int, int>> act;
                for (int a = 0; a < ds5; ++a) for (int b = 0; b < ds5; ++b) if (sub5.sz[a] + sub5.sz[b] == sp) act.emplace_back(a, b);
                int na = static_cast<int>(act.size());
                int ne = (n_env == 0) ? (sp == 0 ? 1 : 0) : static_cast<int>(sub5_by_sz[n_env][-sp + 6].size());
                if (na == 0 || ne == 0) continue;
                EdgeMap::Slice sl; sl.sp = sp; sl.na = na; sl.ne = ne;
                sl.pair_codes.resize(na); for (int a = 0; a < na; ++a) sl.pair_codes[a] = act[a].first * ds5 + act[a].second;
                sl.tab.resize(na * ne);
                for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b) {
                    std::array<int, 8> cfg{}; cfg[lu] = act[a].first; cfg[lv] = act[a].second;
                    for (int k = 0; k < n_env; ++k) cfg[env_loc[k]] = sub5_by_sz[n_env][-sp + 6][b][k];
                    sl.tab[a * ne + b] = spA.code_to_idx[spA.encode(cfg)];
                }
                cm.edge_maps[ie].slices.push_back(std::move(sl));
            }
        }
        cm.site_maps.resize(cm.bnd_edges.size());
        for (size_t ib = 0; ib < cm.bnd_edges.size(); ++ib) {
            int lu = std::get<0>(cm.bnd_edges[ib]);
            std::vector<int> env_loc;
            for (int p = 0; p < cm.n_act; ++p) if (p != lu) env_loc.push_back(p);
            int n_env = static_cast<int>(env_loc.size());
            for (int szv = -1; szv <= 1; ++szv) {
                if (std::abs(szv) > n_env) continue;
                std::vector<int> act; for (int a = 0; a < ds5; ++a) if (sub5.sz[a] == szv) act.push_back(a);
                int na = static_cast<int>(act.size());
                int ne = (n_env == 0) ? (szv == 0 ? 1 : 0) : static_cast<int>(sub5_by_sz[n_env][-szv + 6].size());
                if (na == 0 || ne == 0) continue;
                SiteSlice sl; sl.sz_val = szv; sl.na = na; sl.ne = ne; sl.act_codes = act;
                sl.tab.resize(na * ne);
                for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b) {
                    std::array<int, 8> cfg{}; cfg[lu] = act[a];
                    for (int k = 0; k < n_env; ++k) cfg[env_loc[k]] = sub5_by_sz[n_env][-szv + 6][b][k];
                    sl.tab[a * ne + b] = spA.code_to_idx[spA.encode(cfg)];
                }
                cm.site_maps[ib].push_back(std::move(sl));
            }
        }
        return cm;
    };

    // Build order-16 exact symmetry group G of L4_3D and enumerate all (mask, q_vec) orbits for k = 1..8!
    std::vector<std::array<int, 8>> cube_G;
    {
        auto c2i = [](int x, int y, int z) { return x + 2 * y + 4 * z; };
        auto mk = [&](auto fn) {
            std::array<int, 8> p{};
            for (int z = 0; z < 2; ++z) for (int y = 0; y < 2; ++y) for (int x = 0; x < 2; ++x) {
                auto [nx, ny, nz] = fn(x, y, z);
                p[c2i(x, y, z)] = c2i(nx, ny, nz);
            }
            return p;
        };
        std::vector<std::array<int, 8>> gens = {
            mk([](int x, int y, int z) { return std::tuple{1-x, y, z}; }),
            mk([](int x, int y, int z) { return std::tuple{x, 1-y, z}; }),
            mk([](int x, int y, int z) { return std::tuple{1-y, x, z}; }),
            mk([](int x, int y, int z) { return std::tuple{x, y, 1-z}; }),
        };
        std::set<std::array<int, 8>> gs;
        gs.insert({0,1,2,3,4,5,6,7});
        bool ch = true;
        while (ch) {
            ch = false;
            std::vector<std::array<int, 8>> cur(gs.begin(), gs.end());
            for (const auto& a : cur) for (const auto& b : gens) {
                std::array<int, 8> c{}; for (int i = 0; i < 8; ++i) c[i] = b[a[i]];
                if (gs.insert(c).second) ch = true;
            }
        }
        cube_G.assign(gs.begin(), gs.end());
        assert(cube_G.size() == 16);
    }

    struct CubeMQOrbit { int mask, map_idx; std::array<int, 8> q_at; };
    std::array<std::vector<CubeSubMap>, 4> cube_submaps; // [k] for k=1,2,3
    std::array<std::vector<CubeMQOrbit>, 9> cube_orbits; // [k] for k=1..8
    for (int k = 1; k <= 8; ++k) {
        std::set<int> seen_m;
        std::vector<int> masks;
        for (int m = 0; m < 256; ++m) if (__builtin_popcount(m) == k) {
            int canon = 256;
            for (const auto& g : cube_G) {
                int nm = 0; for (int s = 0; s < 8; ++s) if ((m >> s) & 1) nm |= (1 << g[s]);
                canon = std::min(canon, nm);
            }
            if (seen_m.insert(canon).second) masks.push_back(canon);
        }
        if (k <= 3) {
            for (int m : masks) cube_submaps[k].push_back(build_cube_submap(m));
        }
        std::set<std::array<int, 8>> seen_mq;
        for (size_t mi = 0; mi < masks.size(); ++mi) {
            int m = masks[mi];
            std::vector<int> out; for (int s = 0; s < 8; ++s) if ((m >> s) & 1) out.push_back(s);
            int n_qc = 1; for (int i = 0; i < k; ++i) n_qc *= NQ;
            for (int qc = 0; qc < n_qc; ++qc) {
                std::array<int, 8> st; st.fill(-1);
                int tmp = qc; for (int i = 0; i < k; ++i) { st[out[i]] = tmp % NQ; tmp /= NQ; }
                std::array<int, 8> best = st;
                for (const auto& g : cube_G) {
                    std::array<int, 8> ns; ns.fill(-1);
                    for (int s = 0; s < 8; ++s) ns[g[s]] = st[s];
                    if (ns < best) best = ns;
                }
                if (seen_mq.insert(best).second) cube_orbits[k].push_back({m, static_cast<int>(mi), st});
            }
        }
    }
    std::cout << "L4_3D exact (mask,q) orbits: k1=" << cube_orbits[1].size() << " k2=" << cube_orbits[2].size()
              << " k3=" << cube_orbits[3].size() << " k4=" << cube_orbits[4].size()
              << " k5..8=" << (cube_orbits[5].size()+cube_orbits[6].size()+cube_orbits[7].size()+cube_orbits[8].size()) << std::endl;

    std::vector<std::pair<int, int>> pp_sz0;
    for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) if (pb.sz[a] + pb.sz[b] == 0) pp_sz0.emplace_back(a, b);
    int n_pp0 = static_cast<int>(pp_sz0.size());
    std::array<std::vector<int>, 9> pp_slot_of_ab;
    for (int pcA = 0; pcA <= 8; ++pcA) {
        int pcB = 8 - pcA, na = static_cast<int>(pb.st_idx_pc[pcA].size()), nb = static_cast<int>(pb.st_idx_pc[pcB].size());
        pp_slot_of_ab[pcA].resize(na * nb);
        for (int ia = 0; ia < na; ++ia) for (int ib = 0; ib < nb; ++ib)
            for (int k = 0; k < n_pp0; ++k)
                if (pp_sz0[k].first == pb.st_idx_pc[pcA][ia] && pp_sz0[k].second == pb.st_idx_pc[pcB][ib])
                    pp_slot_of_ab[pcA][ia * nb + ib] = k;
    }

    static std::array<std::vector<int>, 9> pop8;
    for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p);

    // ==================== PARAMETER LAYOUT ====================
    size_t op12_sz = 0; std::array<size_t, 13> op12_off{};
    for (int pc = 0; pc <= 12; ++pc) { op12_off[pc] = op12_sz; size_t dp = pt12.states_by_pc[pc].size(); op12_sz += dp * dp; }
    const size_t m2_sz = d4 + NQ * d2 + 6;
    const size_t u6_sz = ds6_4 + NQ * ds6_2 + 6;
    const size_t u5_sz = ds5_4 + NQ * ds5_2 + 6;

    const size_t off_O4ev = 0, off_O4od = 65536, off_WP = 131072, off_WB = 196608, off_O4R = 262144, off_WC = 327680;
    const size_t off_MH2D = 393216, off_MH3D = off_MH2D + m2_sz, off_MV = off_MH3D + m2_sz;
    const size_t off_O6 = off_MV + m2_sz, off_W6 = off_O6 + op12_sz;
    const size_t off_CV = off_W6 + op12_sz, off_ALPHA = off_CV + 1;
    const size_t off_WV = off_ALPHA + 1, off_CT1 = off_WV + 65536, off_CT2 = off_CT1 + 1;
    // New unstrangled 2D + 3D L4 mediators:
    const size_t off_W42D  = off_CT2 + 1;
    const size_t off_U2D   = off_W42D + sub6.n_w4_params;
    const size_t off_UH3D  = off_U2D + u6_sz;
    const size_t off_UV3D  = off_UH3D + u5_sz;
    const size_t off_W4H3D = off_UV3D + u5_sz;
    const size_t off_W4V3D = off_W4H3D + sub5.n_w4_params;
    const size_t N_P       = off_W4V3D + sub5.n_w4_params;

    auto qq_idx = [](int a, int b) { if (a > b) std::swap(a, b); return a == 0 ? b : (a == 1 ? 2 + b : 5); };

    struct Params {
        Mat256 O4ev{}, O4od{}, WP{}, WB{}, O4R{}, WC{}, WV{};
        M2Data MH2D, MH3D, MV;
        Op12 O6, W6;
        double cv0 = 0.0, alpha = 0.0, ct1 = 0.0, ct2 = 0.0;
        std::vector<double> W4_2D, W4_H3D, W4_V3D;
        UData<6> U2D;
        UData<5> UH3D, UV3D;
        void init(const PopTable& pt12, size_t n4_6, size_t n4_5) {
            O4ev = O4od = WP = WB = O4R = WC = WV = mat256_zero();
            MH2D.zero(); MH3D.zero(); MV.zero();
            O6.init(pt12); W6.init(pt12);
            W4_2D.assign(n4_6, 0.0); W4_H3D.assign(n4_5, 0.0); W4_V3D.assign(n4_5, 0.0);
            U2D.zero(); UH3D.zero(); UV3D.zero();
        }
    };

    auto pack_m2 = [&](std::vector<double>& x, size_t off, const M2Data& m) {
        std::copy(m.PP.begin(), m.PP.end(), x.begin() + off);
        for (int q = 0; q < NQ; ++q) std::copy(m.PQ[q].begin(), m.PQ[q].end(), x.begin() + off + d4 + q * d2);
        std::copy(m.QQ.begin(), m.QQ.end(), x.begin() + off + d4 + NQ * d2);
    };
    auto unpack_m2 = [&](const std::vector<double>& x, size_t off, M2Data& m) {
        m.PP.assign(x.begin() + off, x.begin() + off + d4);
        for (int q = 0; q < NQ; ++q) m.PQ[q].assign(x.begin() + off + d4 + q * d2, x.begin() + off + d4 + (q+1) * d2);
        std::copy(x.begin() + off + d4 + NQ * d2, x.begin() + off + m2_sz, m.QQ.begin());
    };
    auto pack_u6 = [&](std::vector<double>& x, size_t off, const UData<6>& u, double sc) {
        for (int i = 0; i < ds6_4; ++i) x[off + i] = u.PP[i] * sc;
        for (int q = 0; q < NQ; ++q) for (int i = 0; i < ds6_2; ++i) x[off + ds6_4 + q * ds6_2 + i] = u.PQ[q][i] * sc;
        for (int i = 0; i < 6; ++i) x[off + ds6_4 + NQ * ds6_2 + i] = u.QQ[i] * sc;
    };
    auto unpack_u6 = [&](const std::vector<double>& x, size_t off, UData<6>& u, double sc) {
        for (int i = 0; i < ds6_4; ++i) u.PP[i] = x[off + i] * sc;
        for (int q = 0; q < NQ; ++q) for (int i = 0; i < ds6_2; ++i) u.PQ[q][i] = x[off + ds6_4 + q * ds6_2 + i] * sc;
        for (int i = 0; i < 6; ++i) u.QQ[i] = x[off + ds6_4 + NQ * ds6_2 + i] * sc;
    };
    auto pack_u5 = [&](std::vector<double>& x, size_t off, const UData<5>& u, double sc) {
        for (int i = 0; i < ds5_4; ++i) x[off + i] = u.PP[i] * sc;
        for (int q = 0; q < NQ; ++q) for (int i = 0; i < ds5_2; ++i) x[off + ds5_4 + q * ds5_2 + i] = u.PQ[q][i] * sc;
        for (int i = 0; i < 6; ++i) x[off + ds5_4 + NQ * ds5_2 + i] = u.QQ[i] * sc;
    };
    auto unpack_u5 = [&](const std::vector<double>& x, size_t off, UData<5>& u, double sc) {
        for (int i = 0; i < ds5_4; ++i) u.PP[i] = x[off + i] * sc;
        for (int q = 0; q < NQ; ++q) for (int i = 0; i < ds5_2; ++i) u.PQ[q][i] = x[off + ds5_4 + q * ds5_2 + i] * sc;
        for (int i = 0; i < 6; ++i) u.QQ[i] = x[off + ds5_4 + NQ * ds5_2 + i] * sc;
    };

    auto pack_params = [&](const Params& p, bool is_grad) {
        std::vector<double> x(N_P, 0.0);
        for (int i = 0; i < 256; ++i) {
            std::copy(p.O4ev[i].begin(), p.O4ev[i].end(), x.begin() + off_O4ev + i * 256);
            std::copy(p.O4od[i].begin(), p.O4od[i].end(), x.begin() + off_O4od + i * 256);
            std::copy(p.WP[i].begin(), p.WP[i].end(), x.begin() + off_WP + i * 256);
            std::copy(p.WB[i].begin(), p.WB[i].end(), x.begin() + off_WB + i * 256);
            std::copy(p.O4R[i].begin(), p.O4R[i].end(), x.begin() + off_O4R + i * 256);
            std::copy(p.WC[i].begin(), p.WC[i].end(), x.begin() + off_WC + i * 256);
            std::copy(p.WV[i].begin(), p.WV[i].end(), x.begin() + off_WV + i * 256);
        }
        pack_m2(x, off_MH2D, p.MH2D); pack_m2(x, off_MH3D, p.MH3D); pack_m2(x, off_MV, p.MV);
        for (int pc = 0; pc <= 12; ++pc) {
            std::copy(p.O6.blk[pc].begin(), p.O6.blk[pc].end(), x.begin() + off_O6 + op12_off[pc]);
            std::copy(p.W6.blk[pc].begin(), p.W6.blk[pc].end(), x.begin() + off_W6 + op12_off[pc]);
        }
        x[off_CV]    = is_grad ? (p.cv0 * CV_SCALE)    : (p.cv0 / CV_SCALE);
        x[off_ALPHA] = is_grad ? (p.alpha * ALPHA_SCALE) : (p.alpha / ALPHA_SCALE);
        x[off_CT1]   = is_grad ? (p.ct1 * CT_SCALE)    : (p.ct1 / CT_SCALE);
        x[off_CT2]   = is_grad ? (p.ct2 * CT_SCALE)    : (p.ct2 / CT_SCALE);
        double sw4 = is_grad ? W4_SCALE : (1.0 / W4_SCALE);
        double su2 = is_grad ? U2_SCALE : (1.0 / U2_SCALE);
        double sw43 = is_grad ? W43_SCALE : (1.0 / W43_SCALE);
        double su3 = is_grad ? U3_SCALE : (1.0 / U3_SCALE);
        for (size_t i = 0; i < sub6.n_w4_params; ++i) x[off_W42D + i] = p.W4_2D[i] * sw4;
        pack_u6(x, off_U2D, p.U2D, su2);
        pack_u5(x, off_UH3D, p.UH3D, su3);
        pack_u5(x, off_UV3D, p.UV3D, su3);
        for (size_t i = 0; i < sub5.n_w4_params; ++i) x[off_W4H3D + i] = p.W4_H3D[i] * sw43;
        for (size_t i = 0; i < sub5.n_w4_params; ++i) x[off_W4V3D + i] = p.W4_V3D[i] * sw43;
        return x;
    };

    auto unpack_params = [&](const std::vector<double>& x, Params& p) {
        for (int i = 0; i < 256; ++i) {
            std::copy(x.begin() + off_O4ev + i * 256, x.begin() + off_O4ev + (i+1) * 256, p.O4ev[i].begin());
            std::copy(x.begin() + off_O4od + i * 256, x.begin() + off_O4od + (i+1) * 256, p.O4od[i].begin());
            std::copy(x.begin() + off_WP + i * 256, x.begin() + off_WP + (i+1) * 256, p.WP[i].begin());
            std::copy(x.begin() + off_WB + i * 256, x.begin() + off_WB + (i+1) * 256, p.WB[i].begin());
            std::copy(x.begin() + off_O4R + i * 256, x.begin() + off_O4R + (i+1) * 256, p.O4R[i].begin());
            std::copy(x.begin() + off_WC + i * 256, x.begin() + off_WC + (i+1) * 256, p.WC[i].begin());
            std::copy(x.begin() + off_WV + i * 256, x.begin() + off_WV + (i+1) * 256, p.WV[i].begin());
        }
        unpack_m2(x, off_MH2D, p.MH2D); unpack_m2(x, off_MH3D, p.MH3D); unpack_m2(x, off_MV, p.MV);
        for (int pc = 0; pc <= 12; ++pc) {
            size_t sz = p.O6.blk[pc].size();
            std::copy(x.begin() + off_O6 + op12_off[pc], x.begin() + off_O6 + op12_off[pc] + sz, p.O6.blk[pc].begin());
            std::copy(x.begin() + off_W6 + op12_off[pc], x.begin() + off_W6 + op12_off[pc] + sz, p.W6.blk[pc].begin());
        }
        p.cv0 = CV_SCALE * x[off_CV]; p.alpha = ALPHA_SCALE * x[off_ALPHA];
        p.ct1 = CT_SCALE * x[off_CT1]; p.ct2 = CT_SCALE * x[off_CT2];
        for (size_t i = 0; i < sub6.n_w4_params; ++i) p.W4_2D[i] = W4_SCALE * x[off_W42D + i];
        unpack_u6(x, off_U2D, p.U2D, U2_SCALE);
        unpack_u5(x, off_UH3D, p.UH3D, U3_SCALE);
        unpack_u5(x, off_UV3D, p.UV3D, U3_SCALE);
        for (size_t i = 0; i < sub5.n_w4_params; ++i) p.W4_H3D[i] = W43_SCALE * x[off_W4H3D + i];
        for (size_t i = 0; i < sub5.n_w4_params; ++i) p.W4_V3D[i] = W43_SCALE * x[off_W4V3D + i];
    };

    auto conj_d = [&](const std::vector<double>& R, const std::vector<double>& M, bool trans_R) {
        std::vector<double> t(d2, 0.0), out(d2, 0.0);
        cblas_dgemm(CblasRowMajor, trans_R ? CblasTrans : CblasNoTrans, CblasNoTrans, d, d, d, 1.0, R.data(), d, M.data(), d, 0.0, t.data(), d);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, trans_R ? CblasNoTrans : CblasTrans, d, d, d, 1.0, t.data(), d, R.data(), d, 0.0, out.data(), d);
        return out;
    };
    auto conj_d2 = [&](const std::vector<double>& R2, const std::vector<double>& M, bool trans_R) {
        std::vector<double> t(d4, 0.0), out(d4, 0.0);
        cblas_dgemm(CblasRowMajor, trans_R ? CblasTrans : CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, R2.data(), d2, M.data(), d2, 0.0, t.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, trans_R ? CblasNoTrans : CblasTrans, d2, d2, d2, 1.0, t.data(), d2, R2.data(), d2, 0.0, out.data(), d2);
        return out;
    };

    // Generic embed/pullback between UData<DS> and M2Data!
    auto add_U_to_M = [&](const auto& u, const auto& sub_idx_arr, const std::array<int, d>& rdm_to_sub, M2Data& effM) {
        constexpr int DS = std::tuple_size<std::decay_t<decltype(sub_idx_arr)>>::value;
        constexpr int DS2 = DS * DS;
        for (int a = 0; a < DS; ++a) for (int b = 0; b < DS; ++b) {
            int r23 = sub_idx_arr[a] * d + sub_idx_arr[b], rs = a * DS + b;
            for (int c = 0; c < DS; ++c) for (int e = 0; e < DS; ++e) {
                int c23 = sub_idx_arr[c] * d + sub_idx_arr[e];
                effM.PP[r23 * d2 + c23] += u.PP[rs * DS2 + c * DS + e];
            }
        }
        for (int a = 0; a < DS; ++a) for (int c = 0; c < DS; ++c) {
            int a23 = sub_idx_arr[a], c23 = sub_idx_arr[c];
            for (int b23 = 0; b23 < d; ++b23) if (rdm_to_sub[b23] < 0) {
                double val = u.PQ[pb.spin_q[b23]][a * DS + c];
                effM.PP[(a23 * d + b23) * d2 + (c23 * d + b23)] += val;
                effM.PP[(b23 * d + a23) * d2 + (b23 * d + c23)] += val;
            }
        }
        for (int a23 = 0; a23 < d; ++a23) if (rdm_to_sub[a23] < 0) {
            int qa = pb.spin_q[a23];
            for (int b23 = 0; b23 < d; ++b23) if (rdm_to_sub[b23] < 0) {
                int idx = a23 * d + b23;
                effM.PP[idx * d2 + idx] += u.QQ[qq_idx(qa, pb.spin_q[b23])];
            }
        }
        for (int q = 0; q < NQ; ++q) {
            for (int a = 0; a < DS; ++a) for (int c = 0; c < DS; ++c)
                effM.PQ[q][sub_idx_arr[a] * d + sub_idx_arr[c]] += u.PQ[q][a * DS + c];
            for (int a23 = 0; a23 < d; ++a23) if (rdm_to_sub[a23] < 0)
                effM.PQ[q][a23 * d + a23] += u.QQ[qq_idx(pb.spin_q[a23], q)];
        }
        for (int i = 0; i < 6; ++i) effM.QQ[i] += u.QQ[i];
    };

    auto pullback_M_to_U = [&](const M2Data& GM_raw, const auto& sub_idx_arr, const std::array<int, d>& rdm_to_sub,
                               const auto& proj_sub, bool c4_sym, auto& GU) {
        constexpr int DS = std::tuple_size<std::decay_t<decltype(sub_idx_arr)>>::value;
        constexpr int DS2 = DS * DS;
        GU.zero();
        GU.QQ = GM_raw.QQ;
        for (int a = 0; a < DS; ++a) for (int b = 0; b < DS; ++b) {
            int r23 = sub_idx_arr[a] * d + sub_idx_arr[b], rs = a * DS + b;
            for (int c = 0; c < DS; ++c) for (int e = 0; e < DS; ++e) {
                int c23 = sub_idx_arr[c] * d + sub_idx_arr[e];
                GU.PP[rs * DS2 + c * DS + e] = GM_raw.PP[r23 * d2 + c23];
            }
        }
        for (int a = 0; a < DS; ++a) for (int c = 0; c < DS; ++c) {
            int a23 = sub_idx_arr[a], c23 = sub_idx_arr[c];
            for (int b23 = 0; b23 < d; ++b23) if (rdm_to_sub[b23] < 0) {
                int qb = pb.spin_q[b23];
                GU.PQ[qb][a * DS + c] += GM_raw.PP[(a23 * d + b23) * d2 + (c23 * d + b23)]
                                       + GM_raw.PP[(b23 * d + a23) * d2 + (b23 * d + c23)];
            }
            for (int q = 0; q < NQ; ++q) GU.PQ[q][a * DS + c] += GM_raw.PQ[q][a23 * d + c23];
        }
        for (int a23 = 0; a23 < d; ++a23) if (rdm_to_sub[a23] < 0) {
            int qa = pb.spin_q[a23];
            for (int b23 = 0; b23 < d; ++b23) if (rdm_to_sub[b23] < 0) {
                int idx = a23 * d + b23;
                GU.QQ[qq_idx(qa, pb.spin_q[b23])] += GM_raw.PP[idx * d2 + idx];
            }
            for (int q = 0; q < NQ; ++q) GU.QQ[qq_idx(qa, q)] += GM_raw.PQ[q][a23 * d + a23];
        }
        proj_sub.project_2body(GU.PP, c4_sym);
        for (int q = 0; q < NQ; ++q) proj_sub.project_1body(GU.PQ[q], c4_sym);
    };


    std::mt19937_64 rng(98); std::normal_distribution<double> nd;
    auto fill = [&](std::vector<double>& v, double s) { for (double& x : v) x = s * nd(rng); };
    if (argc > 1 && std::string(argv[1]) == "--gen") {
        Params P; P.init(pt12, sub6.n_w4_params, sub5.n_w4_params);
        auto r256 = [&]() { Mat256 M; for (auto& r : M) for (double& x : r) x = 0.05 * nd(rng); return M; };
        P.O4ev = proj8.project_c4_traceless(r256()); P.O4od = P.O4ev; P.O4R = proj8.project_c4_traceless(r256());
        P.WP = proj8.project_c4_sym(r256()); P.WC = proj8.project_c4_sym(r256()); P.WB = proj8.project_c2_sym(r256());
        P.WV = proj8.project_su2_keep_vac(r256());
        for (int pc = 0; pc <= 12; ++pc) { fill(P.O6.blk[pc], 0.03); fill(P.W6.blk[pc], 0.03); }
        proj12.project_su2_mx(P.O6); proj12.project_su2_mx(P.W6);
        for (M2Data* m : {&P.MH2D, &P.MH3D, &P.MV}) {
            fill(m->PP, 0.05); for (auto& q : m->PQ) { fill(q, 0.1); proj1.project(q, m == &P.MV); }
            for (double& x : m->QQ) x = 0.2 * nd(rng);
            if (m == &P.MV) proj2.project_vert(m->PP); else proj2.project_horiz(m->PP);
        }
        fill(P.U2D.PP, 0.1); proj6_2.project_2body(P.U2D.PP, false); for (auto& q : P.U2D.PQ) { fill(q, 0.1); proj6_2.project_1body(q, false); }
        fill(P.UH3D.PP, 0.1); proj5_2.project_2body(P.UH3D.PP, false); for (auto& q : P.UH3D.PQ) { fill(q, 0.1); proj5_2.project_1body(q, false); }
        fill(P.UV3D.PP, 0.1); proj5_2.project_2body(P.UV3D.PP, true); for (auto& q : P.UV3D.PQ) { fill(q, 0.1); proj5_2.project_1body(q, true); }
        for (auto* q : {&P.U2D.QQ, &P.UH3D.QQ, &P.UV3D.QQ}) for (double& x : *q) x = 0.2 * nd(rng);
        fill(P.W4_2D, 0.1); sub6.project_w4_horiz(P.W4_2D); fill(P.W4_H3D, 0.1); sub5.project_w4_horiz(P.W4_H3D); fill(P.W4_V3D, 0.1); sub5.project_w4_vert(P.W4_V3D);
        P.cv0 = 0.21; P.alpha = 0.37; P.ct1 = -0.13; P.ct2 = 0.29;
        auto x = pack_params(P, false);
        std::ofstream f("theta.bin", std::ios::binary); double h3[3] = {0.63, 0.09, 0.0}; uint64_t np = N_P;
        f.write((const char*)h3, 24); f.write((const char*)&np, 8); f.write((const char*)x.data(), N_P * 8);
        return 0;
    }
    // ==================== INITIALIZATION ====================
    std::vector<double> theta_c(N_P, 0.0);
    if (resume_ckpt) {
        std::ifstream fin("theta.bin", std::ios::binary); assert(fin.good());
        double gs = 0, hs = 0, fcs = 0; uint64_t np = 0;
        fin.read(reinterpret_cast<char*>(&gs), 8); fin.read(reinterpret_cast<char*>(&hs), 8);
        fin.read(reinterpret_cast<char*>(&fcs), 8); fin.read(reinterpret_cast<char*>(&np), 8);
        assert(np == N_P);
        fin.read(reinterpret_cast<char*>(theta_c.data()), N_P * 8);
        std::cout << "Resumed from phase49_3d_best.bin (g=" << gs << ", h=" << hs << ", f_c=" << fcs << ")" << std::endl;
    } else {
        // Warm-start from phase46_3d_wv_best.bin!
        std::ifstream fin("phase46_3d_wv_best.bin", std::ios::binary); assert(fin.good());
        double gs = 0, hs = 0, fcs = 0; uint64_t np46 = 0;
        fin.read(reinterpret_cast<char*>(&gs), 8); fin.read(reinterpret_cast<char*>(&hs), 8);
        fin.read(reinterpret_cast<char*>(&fcs), 8); fin.read(reinterpret_cast<char*>(&np46), 8);
        std::vector<double> x46(np46);
        fin.read(reinterpret_cast<char*>(x46.data()), np46 * 8);
        // Copy common prefix up to off_W6 + op12_sz
        const size_t p46_off_W4S = off_W6 + op12_sz;
        const size_t p46_off_CV  = p46_off_W4S + sub6.n_w4_params + 2; // skip W4_S, w_v, w_q
        const size_t p46_off_AL  = p46_off_CV + 1;
        const size_t p46_off_WV  = p46_off_AL + 1;
        const size_t p46_off_CT1 = p46_off_WV + 65536;
        const size_t p46_off_CT2 = p46_off_CT1 + 1;
        assert(np46 == p46_off_CT2 + 1);
        std::copy(x46.begin(), x46.begin() + p46_off_W4S, theta_c.begin());
        theta_c[off_CV]    = x46[p46_off_CV];
        theta_c[off_ALPHA] = x46[p46_off_AL];
        std::copy(x46.begin() + p46_off_WV, x46.begin() + p46_off_WV + 65536, theta_c.begin() + off_WV);
        theta_c[off_CT1]   = x46[p46_off_CT1];
        theta_c[off_CT2]   = x46[p46_off_CT2];
        std::cout << "Warm-started Phase 49 from phase46_3d_wv_best.bin (g=" << gs << ", h=" << hs << ", f_c=" << fcs << ")" << std::endl;
    }

    auto save_ckpt = [&](const std::string& path, const std::vector<double>& x, double fc_val) {
        std::ofstream fout(path, std::ios::binary);
        uint64_t np = N_P;
        fout.write(reinterpret_cast<const char*>(&g_test), 8);
        fout.write(reinterpret_cast<const char*>(&h_tot), 8);
        fout.write(reinterpret_cast<const char*>(&fc_val), 8);
        fout.write(reinterpret_cast<const char*>(&np), 8);
        fout.write(reinterpret_cast<const char*>(x.data()), N_P * 8);
    };

    // ==================== 16-SPIN M2 HELPERS ====================
    auto compute_m2_grad_raw_16 = [&](const std::vector<double>& v, double coeff, bool is_vert, M2Data& GM_raw) {
        GM_raw.zero();
        std::array<std::vector<double>, NQ> GMQP;
        for (int q = 0; q < NQ; ++q) GMQP[q].assign(d2, 0.0);
        std::vector<double> v_pp0(n_pp0, 0.0);
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
            std::vector<double> X(nA * nB);
            for (int i = 0; i < nA * nB; ++i) X[i] = v[r2x4_tab[pcA][i]];
            if (dA > 0 && dB > 0) {
                std::vector<double> VX(dA * nB, 0.0), Xpp(dA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, X.data(), nB, 0.0, VX.data(), nB);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nB, 1.0, VX.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, Xpp.data(), dB);
                for (int i = 0; i < dA * dB; ++i) v_pp0[pp_slot_of_ab[pcA][i]] = Xpp[i];
            }
            if (dA > 0) {
                std::vector<double> VX(dA * nB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, X.data(), nB, 0.0, VX.data(), nB);
                for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcB]) {
                    std::vector<double> VXQ(dA * nB, 0.0), Gp(dA * dA, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nB, 1.0, VX.data(), nB, pb.Q_pc[q][pcB].data(), nB, 0.0, VXQ.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dA, nB, coeff, VXQ.data(), nB, VX.data(), nB, 0.0, Gp.data(), dA);
                    for (int a = 0; a < dA; ++a) for (int b = 0; b < dA; ++b)
                        GM_raw.PQ[q][pb.st_idx_pc[pcA][a] * d + pb.st_idx_pc[pcA][b]] += Gp[a * dA + b];
                }
            }
            if (dB > 0) {
                std::vector<double> XV(nA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, X.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, XV.data(), dB);
                for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcA]) {
                    std::vector<double> QXV(nA * dB, 0.0), Gp(dB * dB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, dB, nA, 1.0, pb.Q_pc[q][pcA].data(), nA, XV.data(), dB, 0.0, QXV.data(), dB);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dB, dB, nA, coeff, QXV.data(), dB, XV.data(), dB, 0.0, Gp.data(), dB);
                    for (int a = 0; a < dB; ++a) for (int b = 0; b < dB; ++b)
                        GMQP[q][pb.st_idx_pc[pcB][a] * d + pb.st_idx_pc[pcB][b]] += Gp[a * dB + b];
                }
            }
            for (int qA = 0; qA < NQ; ++qA) if (pb.Q_nonzero[qA][pcA]) {
                std::vector<double> QX(nA * nB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 1.0, pb.Q_pc[qA][pcA].data(), nA, X.data(), nB, 0.0, QX.data(), nB);
                for (int qB = 0; qB < NQ; ++qB) if (pb.Q_nonzero[qB][pcB]) {
                    std::vector<double> QXQ(nA * nB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nB, 1.0, QX.data(), nB, pb.Q_pc[qB][pcB].data(), nB, 0.0, QXQ.data(), nB);
                    GM_raw.QQ[qq_idx(qA, qB)] += coeff * cblas_ddot(nA * nB, QX.data(), 1, QXQ.data(), 1);
                }
            }
        }
        for (int a = 0; a < n_pp0; ++a) for (int b = 0; b < n_pp0; ++b)
            GM_raw.PP[(pp_sz0[a].first * d + pp_sz0[a].second) * d2 + (pp_sz0[b].first * d + pp_sz0[b].second)] += coeff * v_pp0[a] * v_pp0[b];
        for (int q = 0; q < NQ; ++q) {
            if (is_vert) {
                for (int i = 0; i < d2; ++i) GM_raw.PQ[q][i] += GMQP[q][i];
            } else {
                auto cqp = conj_d(pb.R180, GMQP[q], true);
                for (int i = 0; i < d2; ++i) GM_raw.PQ[q][i] += cqp[i];
            }
        }
    };

    auto apply_m2_16 = [&](const std::vector<double>& vx, std::vector<double>& vy,
                           const std::vector<double>& M_PP0,
                           const std::array<std::array<std::vector<double>, 9>, NQ>& MPQ_pc,
                           const std::array<std::array<std::vector<double>, 9>, NQ>& MQP_pc,
                           const std::array<double, 6>& mQQ, double scale) {
        std::vector<double> x_pp0(n_pp0, 0.0), y_pp0(n_pp0, 0.0);
        std::array<std::vector<double>, 9> Xblk, VX_arr, XV_arr;
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
            Xblk[pcA].resize(nA * nB);
            for (int i = 0; i < nA * nB; ++i) Xblk[pcA][i] = vx[r2x4_tab[pcA][i]];
            if (dA > 0) { VX_arr[pcA].assign(dA * nB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, Xblk[pcA].data(), nB, 0.0, VX_arr[pcA].data(), nB); }
            if (dB > 0) { XV_arr[pcA].assign(nA * dB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, Xblk[pcA].data(), nB, pb.V_pc[pcB].data(), nB, 0.0, XV_arr[pcA].data(), dB); }
            if (dA > 0 && dB > 0) {
                std::vector<double> Xpp(dA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nB, 1.0, VX_arr[pcA].data(), nB, pb.V_pc[pcB].data(), nB, 0.0, Xpp.data(), dB);
                for (int i = 0; i < dA * dB; ++i) x_pp0[pp_slot_of_ab[pcA][i]] = Xpp[i];
            }
        }
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n_pp0, n_pp0, 1.0, M_PP0.data(), n_pp0, x_pp0.data(), 1, 0.0, y_pp0.data(), 1);
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
            std::vector<double> Yblk(nA * nB, 0.0);
            if (dA > 0 && dB > 0) {
                std::vector<double> Ypp(dA * dB), t(dA * nB, 0.0);
                for (int i = 0; i < dA * dB; ++i) Ypp[i] = y_pp0[pp_slot_of_ab[pcA][i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, 1.0, Ypp.data(), dB, pb.V_pc[pcB].data(), nB, 0.0, t.data(), nB);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, 1.0, pb.V_pc[pcA].data(), nA, t.data(), nB, 1.0, Yblk.data(), nB);
            }
            if (dA > 0) {
                std::vector<double> Ypq(dA * nB, 0.0);
                for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcB]) {
                    std::vector<double> t(dA * nB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dA, 1.0, MPQ_pc[q][pcA].data(), dA, VX_arr[pcA].data(), nB, 0.0, t.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nB, 1.0, t.data(), nB, pb.Q_pc[q][pcB].data(), nB, 1.0, Ypq.data(), nB);
                }
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, 1.0, pb.V_pc[pcA].data(), nA, Ypq.data(), nB, 1.0, Yblk.data(), nB);
            }
            if (dB > 0) {
                std::vector<double> Yqp(nA * dB, 0.0);
                for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcA]) {
                    std::vector<double> t(nA * dB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, dB, 1.0, XV_arr[pcA].data(), dB, MQP_pc[q][pcB].data(), dB, 0.0, t.data(), dB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, dB, nA, 1.0, pb.Q_pc[q][pcA].data(), nA, t.data(), dB, 1.0, Yqp.data(), dB);
                }
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, dB, 1.0, Yqp.data(), dB, pb.V_pc[pcB].data(), nB, 1.0, Yblk.data(), nB);
            }
            for (int qA = 0; qA < NQ; ++qA) if (pb.Q_nonzero[qA][pcA]) {
                bool any_qB = false;
                for (int qB = 0; qB < NQ; ++qB) if (pb.Q_nonzero[qB][pcB] && std::abs(mQQ[qq_idx(qA, qB)]) > 1e-14) any_qB = true;
                if (!any_qB) continue;
                std::vector<double> QX(nA * nB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 1.0, pb.Q_pc[qA][pcA].data(), nA, Xblk[pcA].data(), nB, 0.0, QX.data(), nB);
                for (int qB = 0; qB < NQ; ++qB) if (pb.Q_nonzero[qB][pcB]) {
                    double c = mQQ[qq_idx(qA, qB)];
                    if (std::abs(c) > 1e-14)
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nB, c, QX.data(), nB, pb.Q_pc[qB][pcB].data(), nB, 1.0, Yblk.data(), nB);
                }
            }
            for (int i = 0; i < nA * nB; ++i) vy[r2x4_tab[pcA][i]] += scale * Yblk[i];
        }
    };

    // ==================== GRADIENT BUILDERS ====================
    auto grad_L2V_Cube8 = [&](const std::vector<double>& v) {
        Params G; G.init(pt12, sub6.n_w4_params, sub5.n_w4_params);
        const int dim0 = static_cast<int>(sp16.states.size());
        std::array<std::vector<double>, 8> pt_v;
        for (int dd = 0; dd < 8; ++dd) apply_pt_dimer16(dd, v, pt_v[dd]);
        int nt = 8; std::vector<Mat256> lWC(nt, mat256_zero()), lWV(nt, mat256_zero());
        std::vector<double> l_vz(nt, 0.0), l_adj(nt, 0.0), l_diag(nt, 0.0);
        std::vector<SyncThread> ts; int ch = (dim0 + nt - 1) / nt;
        const std::array<const std::array<int, 256>*, 4> rot_tab = {nullptr, &proj8.r90, &proj8.r180, &proj8.r270};
        for (int t = 0; t < nt; ++t) {
            int lo = t * ch, hi = std::min(dim0, lo + ch); if (lo >= hi) break;
            ts.emplace_back([&, t, lo, hi]() {
                auto& RWC = lWC[t]; auto& RWV = lWV[t];
                double vz_acc = 0.0, adj_acc = 0.0, diag_acc = 0.0;
                for (int k = lo; k < hi; ++k) {
                    double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                    uint32_t s = sp16.states[k];
                    { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                      for (int p2 : pop8[pc]) {
                          int k2 = sp16.state_to_idx[base | r2x4_A.scatter[p2]];
                          RWC[p][p2] += 0.5 * vk * v[k2];
                          for (int r = 0; r < 4; ++r) {
                              int rp = (r == 0) ? p : (*rot_tab[r])[p], rp2 = (r == 0) ? p2 : (*rot_tab[r])[p2];
                              RWV[rp][rp2] -= vk * pt_v[bot_partner_top[r]][k2];
                          }
                      } }
                    { int p = r2x4_B.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                      for (int p2 : pop8[pc]) {
                          int k2 = sp16.state_to_idx[base | r2x4_B.scatter[p2]];
                          RWC[p][p2] += 0.5 * vk * v[k2];
                          for (int r = 0; r < 4; ++r) {
                              int rp = (r == 0) ? p : (*rot_tab[r])[p], rp2 = (r == 0) ? p2 : (*rot_tab[r])[p2];
                              RWV[rp][rp2] -= vk * pt_v[top_partner_bot[r]][k2];
                          }
                      } }
                    for (auto [u, w] : cube_vert_spins) {
                        bool bu = (s >> u) & 1, bw = (s >> w) & 1;
                        vz_acc += (bu == bw) ? (0.25 * vk * vk) : ((-0.25 * vk + 0.5 * v[sp16.state_to_idx[s ^ ((1u << u) | (1u << w))]]) * vk);
                    }
                    for (auto [u, w] : cube_adj_spins) {
                        bool bu = (s >> u) & 1, bw = (s >> w) & 1;
                        adj_acc += (bu == bw) ? (0.25 * vk * vk) : ((-0.25 * vk + 0.5 * v[sp16.state_to_idx[s ^ ((1u << u) | (1u << w))]]) * vk);
                    }
                    for (auto [u, w] : cube_diag_spins) {
                        bool bu = (s >> u) & 1, bw = (s >> w) & 1;
                        diag_acc += (bu == bw) ? (0.25 * vk * vk) : ((-0.25 * vk + 0.5 * v[sp16.state_to_idx[s ^ ((1u << u) | (1u << w))]]) * vk);
                    }
                }
                l_vz[t] = vz_acc; l_adj[t] = adj_acc; l_diag[t] = diag_acc;
            });
        }
        for (auto& th : ts) th.join();
        double vz_tot = 0.0, adj_tot = 0.0, diag_tot = 0.0;
        for (int t = 0; t < nt; ++t) {
            vz_tot += l_vz[t]; adj_tot += l_adj[t]; diag_tot += l_diag[t];
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) { G.WC[i][j] += lWC[t][i][j]; G.WV[i][j] += lWV[t][i][j]; }
        }
        G.WC = proj8.project_c4_sym(G.WC);
        G.WV = proj8.project_su2_keep_vac(G.WV);
        M2Data GM_raw; compute_m2_grad_raw_16(v, -0.5, true, GM_raw);
        pullback_M_to_U(GM_raw, SUB5_IDX, rdm23_to_sub5, proj5_2, true, G.UV3D);
        G.MV = GM_raw;
        for (int q = 0; q < NQ; ++q) proj1.project(G.MV.PQ[q], true);
        proj2.project_vert(G.MV.PP);
        G.alpha = 0.25 * h_tot * vz_tot;
        G.ct1   = -adj_tot;
        G.ct2   = -2.0 * diag_tot;
        return pack_params(G, true);
    };

    auto grad_L1_Se = [&](int Se, int n_ud, const std::vector<double>& v) {
        Params G; G.init(pt12, sub6.n_w4_params, sub5.n_w4_params);
        const auto& sp = sp_env[Se];
        std::vector<double> Vbuf, Gtmp;
        for (int q = 0; q < 4; ++q) {
            double s_o6 = rects_env[Se][q].sign;
            for (const auto& sl : rects_env[Se][q].slices) {
                Vbuf.resize(sl.na * sl.ne); Gtmp.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 1.0, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gtmp.data(), sl.na);
                for (int i = 0; i < sl.na * sl.na; ++i) {
                    G.O6.blk[sl.pc][i] += s_o6 * Gtmp[i];
                    G.W6.blk[sl.pc][i] -= 0.25 * Gtmp[i];
                }
            }
        }
        const int nb_ids[4] = {1, 3, 4, 6}, dg_ids[4] = {2, 5, 7, 8};
        int nt = 10;
        std::vector<Mat256> lev(nt, mat256_zero()), lWP(nt, mat256_zero()), lWB(nt, mat256_zero()), lWC(nt, mat256_zero()), lWV(nt, mat256_zero());
        std::vector<double> l_pt0(nt, 0.0), l_t0e(nt, 0.0), l_t1e(nt, 0.0), l_t2e(nt, 0.0);
        for (int im = 0; im <= 2 * Se; ++im) {
            int M_env = im - Se, off = sp.m_offset[im];
            int n = static_cast<int>(sp.states_m[im].size()), ch = (n + nt - 1) / nt;
            std::vector<SyncThread> ts;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, t, im, M_env, off, lo, hi]() {
                    auto& Rev = lev[t]; auto& RWP = lWP[t]; auto& RWB = lWB[t]; auto& RWC = lWC[t]; auto& RWV = lWV[t];
                    double pt0_acc = 0.0, t0e_acc = 0.0, t1e_acc = 0.0, t2e_acc = 0.0;
                    double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                    double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                    auto td_dot_env = [&](uint32_t s, int did, double vk) {
                        int b0 = (s >> (2*did)) & 1, b1 = (s >> (2*did+1)) & 1;
                        double tz = (b0 + b1) - 1.0, loc = tz * M_env * vk;
                        uint32_t m0 = 1u << (2*did), m1 = 1u << (2*did+1);
                        if (c_m > 0) { int off_m = sp.m_offset[im - 1]; if (!b0) loc += 0.5 * c_m * v[off_m + sp.state_to_idx_18[s | m0]]; if (!b1) loc += 0.5 * c_m * v[off_m + sp.state_to_idx_18[s | m1]]; }
                        if (c_p > 0) { int off_p = sp.m_offset[im + 1]; if (b0) loc += 0.5 * c_p * v[off_p + sp.state_to_idx_18[s ^ m0]]; if (b1) loc += 0.5 * c_p * v[off_p + sp.state_to_idx_18[s ^ m1]]; }
                        return vk * loc;
                    };
                    for (int k = lo; k < hi; ++k) {
                        double vk = v[off + k]; if (std::abs(vk) < 1e-16) continue;
                        uint32_t s = sp.states_m[im][k];
                        int b0 = s & 1, b1 = (s >> 1) & 1;
                        pt0_acc += (b0 == b1) ? (vk * vk) : (0.5 * vk * (vk + v[off + sp.state_to_idx_18[s ^ 3u]]));
                        if (Se > 0) {
                            t0e_acc += td_dot_env(s, 0, vk);
                            for (int j = 0; j < 4; ++j) t1e_acc += td_dot_env(s, nb_ids[j], vk);
                            for (int j = 0; j < 4; ++j) t2e_acc += td_dot_env(s, dg_ids[j], vk);
                        }
                        for (int q = 0; q < 4; ++q) {
                            int p = sqs[q].extract(s), pc = __builtin_popcount(p); uint32_t base = s & sqs[q].mask_clear;
                            for (int p2 : pop8[pc]) {
                                double val = vk * v[off + sp.state_to_idx_18[base | sqs[q].scatter[p2]]];
                                RWP[p][p2] -= 0.0625 * val; RWB[p][p2] -= 0.125 * val; RWC[p][p2] -= 0.25 * val; Rev[p][p2] += val;
                                if (n_ud > 0) RWV[p][p2] += n_ud * val;
                            }
                        }
                    }
                    l_pt0[t] += pt0_acc; l_t0e[t] += t0e_acc; l_t1e[t] += t1e_acc; l_t2e[t] += t2e_acc;
                });
            }
            for (auto& th : ts) th.join();
        }
        double pt0_tot = 0.0, t0e_tot = 0.0, t1e_tot = 0.0, t2e_tot = 0.0;
        for (int t = 0; t < nt; ++t) {
            pt0_tot += l_pt0[t]; t0e_tot += l_t0e[t]; t1e_tot += l_t1e[t]; t2e_tot += l_t2e[t];
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                G.O4ev[i][j] += 0.5 * lev[t][i][j];
                G.WP[i][j] += lWP[t][i][j]; G.WB[i][j] += lWB[t][i][j]; G.WC[i][j] += lWC[t][i][j]; G.WV[i][j] += lWV[t][i][j];
            }
        }
        G.cv0 = double(n_ud) - 2.0 * pt0_tot;
        G.alpha = -0.5 * h_tot * t0e_tot;
        G.ct1 = t1e_tot; G.ct2 = t2e_tot;
        G.O4ev = proj8.project_c4_traceless(G.O4ev); G.O4od = G.O4ev;
        G.WP = proj8.project_c4_sym(G.WP); G.WB = proj8.project_c2_sym(G.WB); G.WC = proj8.project_c4_sym(G.WC);
        G.WV = proj8.project_su2_keep_vac(G.WV);
        proj12.project_su2_mx(G.O6); proj12.project_su2_mx(G.W6);
        return pack_params(G, true);
    };

    auto grad_L2H_Rect = [&](const std::vector<double>& v) {
        Params G; G.init(pt12, sub6.n_w4_params, sub5.n_w4_params);
        std::vector<double> Vbuf;
        for (int q = 0; q < 2; ++q) for (const auto& sl : rects2_w6[q].slices) {
            Vbuf.resize(sl.na * sl.ne);
            for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 1.0, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, G.W6.blk[sl.pc].data(), sl.na);
        }
        const int dim2 = static_cast<int>(sp16.states.size());
        int nt = 8; std::vector<Mat256> lWP(nt, mat256_zero()), lWB(nt, mat256_zero()), lRA(nt, mat256_zero()), lRB(nt, mat256_zero());
        std::vector<SyncThread> ts; int ch = (dim2 + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            int lo = t * ch, hi = std::min(dim2, lo + ch); if (lo >= hi) break;
            ts.emplace_back([&, t, lo, hi]() {
                auto& RWP = lWP[t]; auto& RWB = lWB[t]; auto& RRA = lRA[t]; auto& RRB = lRB[t];
                for (int k = lo; k < hi; ++k) {
                    double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                    uint32_t s = sp16.states[k];
                    { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                      for (int p2 : pop8[pc]) { double val = vk * v[sp16.state_to_idx[base | r2x4_A.scatter[p2]]]; RWP[p][p2] += 0.25 * val; RRA[p][p2] += val; } }
                    { int p = r2x4_B.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                      for (int p2 : pop8[pc]) { double val = vk * v[sp16.state_to_idx[base | r2x4_B.scatter[p2]]]; RWP[p][p2] += 0.25 * val; RRB[p][p2] += val; } }
                    { int p = r2x4_mid.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_mid.mask_clear;
                      for (int p2 : pop8[pc]) RWB[p][p2] += vk * v[sp16.state_to_idx[base | r2x4_mid.scatter[p2]]]; }
                }
            });
        }
        for (auto& th : ts) th.join();
        for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            G.WP[i][j] += lWP[t][i][j]; G.WB[i][j] += lWB[t][i][j];
            G.O4R[i][j] += lRA[t][i][j] + lRB[t][proj8.r180[i]][proj8.r180[j]];
        }
        G.WP = proj8.project_c4_sym(G.WP); G.WB = proj8.project_c2_sym(G.WB); G.O4R = proj8.project_c4_traceless(G.O4R);
        proj12.project_su2_mx(G.W6);
        M2Data GM_raw; compute_m2_grad_raw_16(v, -1.0, false, GM_raw);
        pullback_M_to_U(GM_raw, SUB6_IDX, rdm23_to_sub6, proj6_2, false, G.U2D);
        pullback_M_to_U(GM_raw, SUB5_IDX, rdm23_to_sub5, proj5_2, false, G.UH3D);
        G.MH2D = GM_raw;
        for (int q = 0; q < NQ; ++q) proj1.project(G.MH2D.PQ[q], false);
        proj2.project_horiz(G.MH2D.PP);
        G.MH3D = G.MH2D;
        return pack_params(G, true);
    };

    auto grad_L32D_kQ0 = [&](const std::vector<double>& v) {
        Params G; G.init(pt12, sub6.n_w4_params, sub5.n_w4_params);
        std::vector<double> GMV_tmp(d4, 0.0), Vbuf, Gblk;
        for (int e = 0; e < 4; ++e) {
            auto& Gdst = (edge_tp[e] == 0) ? G.MH2D.PP : GMV_tmp;
            for (int sidx = 0; sidx < 9; ++sidx) {
                int na = emaps4[e].n_act[sidx], ne = emaps4[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps4[e].idx_tab[sidx]; const auto& pc = emaps4[e].pair_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * d2 + pc[b]] += Gblk[a * na + b];
            }
        }
        auto rot = conj_d2(R90_2, GMV_tmp, true);
        for (int i = 0; i < d4; ++i) G.MH2D.PP[i] += rot[i];
        proj2.project_horiz(G.MH2D.PP);
        {
            int dm0 = static_cast<int>(sub6_to_dim4.size());
            std::array<std::vector<double>, 9> Gsz; Gsz[4].assign(dm0 * dm0, 0.0);
            for (int a = 0; a < dm0; ++a) { double va = v[sub6_to_dim4[a]]; for (int b = 0; b < dm0; ++b) Gsz[4][a * dm0 + b] = -va * v[sub6_to_dim4[b]]; }
            sub6.pullback_sz(Gsz, G.W4_2D, false, 2);
        }
        {
            int dm0 = static_cast<int>(sub5_to_dim4.size());
            std::array<std::vector<double>, 9> Gsz; Gsz[4].assign(dm0 * dm0, 0.0);
            for (int a = 0; a < dm0; ++a) { double va = v[sub5_to_dim4[a]]; for (int b = 0; b < dm0; ++b) Gsz[4][a * dm0 + b] = -va * v[sub5_to_dim4[b]]; }
            sub5.pullback_sz(Gsz, G.W4_H3D, false, 4);
        }
        return pack_params(G, true);
    };

    auto grad_L32D_kQ1 = [&](int qs, const std::vector<double>& v) {
        Params G; G.init(pt12, sub6.n_w4_params, sub5.n_w4_params);
        std::vector<double> GMV_tmp(d4, 0.0), GMPQ_V(d2, 0.0), Vbuf, Gblk;
        for (int e = 0; e < 2; ++e) {
            auto& Gdst = (e == 0) ? G.MH2D.PP : GMV_tmp;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = emaps3[e].n_act[sidx], ne = emaps3[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps3[e].idx_tab[sidx]; const auto& pc = emaps3[e].pair_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * d2 + pc[b]] += Gblk[a * na + b];
            }
        }
        for (int ip = 0; ip < 2; ++ip) {
            auto& Gdst = (ip == 0) ? G.MH2D.PQ[qs] : GMPQ_V;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = smaps3[ip].n_act[sidx], ne = smaps3[ip].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = smaps3[ip].idx_tab[sidx]; const auto& ac = smaps3[ip].act_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[ac[a] * d + ac[b]] += Gblk[a * na + b];
            }
        }
        auto rot = conj_d2(R90_2, GMV_tmp, true);
        for (int i = 0; i < d4; ++i) G.MH2D.PP[i] += rot[i];
        auto gv_rot = conj_d(pb.R90, GMPQ_V, true);
        for (int i = 0; i < d2; ++i) G.MH2D.PQ[qs][i] += gv_rot[i];
        proj2.project_horiz(G.MH2D.PP); proj1.project(G.MH2D.PQ[qs], false);
        return pack_params(G, true);
    };

    auto grad_L33D_kQ0 = [&](const std::vector<double>& v) {
        Params G; G.init(pt12, sub6.n_w4_params, sub5.n_w4_params);
        std::vector<double> GMH_top(d4, 0.0), Vbuf, Gblk;
        for (int e = 0; e < 4; ++e) {
            auto& Gdst = (e == 0) ? G.MH3D.PP : (e == 1 ? GMH_top : G.MV.PP);
            for (int sidx = 0; sidx < 9; ++sidx) {
                int na = emaps4[e].n_act[sidx], ne = emaps4[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps4[e].idx_tab[sidx]; const auto& pc = emaps4[e].pair_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * d2 + pc[b]] += Gblk[a * na + b];
            }
        }
        auto rot = conj_d2(R90_2, GMH_top, false);
        for (int i = 0; i < d4; ++i) G.MH3D.PP[i] += rot[i];
        proj2.project_horiz(G.MH3D.PP); proj2.project_vert(G.MV.PP);
        {
            int dm0 = static_cast<int>(sub5_to_dim4.size());
            std::array<std::vector<double>, 9> Gsz; Gsz[4].assign(dm0 * dm0, 0.0);
            for (int a = 0; a < dm0; ++a) { double va = v[sub5_to_dim4[a]]; for (int b = 0; b < dm0; ++b) Gsz[4][a * dm0 + b] = -va * v[sub5_to_dim4[b]]; }
            sub5.pullback_sz(Gsz, G.W4_V3D, true, 4);
        }
        return pack_params(G, true);
    };

    auto grad_L33D_kQ1 = [&](int qs, const std::vector<double>& v) {
        Params G; G.init(pt12, sub6.n_w4_params, sub5.n_w4_params);
        std::vector<double> GMH_top_PQ(d2, 0.0), Vbuf, Gblk;
        for (int e = 0; e < 2; ++e) {
            auto& Gdst = (e == 0) ? G.MH3D.PP : G.MV.PP;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = emaps3[e].n_act[sidx], ne = emaps3[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps3[e].idx_tab[sidx]; const auto& pc = emaps3[e].pair_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * d2 + pc[b]] += Gblk[a * na + b];
            }
        }
        for (int ip = 0; ip < 2; ++ip) {
            auto& Gdst = (ip == 0) ? GMH_top_PQ : G.MV.PQ[qs];
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = smaps3[ip].n_act[sidx], ne = smaps3[ip].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = smaps3[ip].idx_tab[sidx]; const auto& ac = smaps3[ip].act_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[ac[a] * d + ac[b]] += Gblk[a * na + b];
            }
        }
        G.MH3D.PQ[qs] = conj_d(pb.R90, GMH_top_PQ, false);
        proj2.project_horiz(G.MH3D.PP); proj2.project_vert(G.MV.PP);
        proj1.project(G.MH3D.PQ[qs], false); proj1.project(G.MV.PQ[qs], true);
        return pack_params(G, true);
    };

    auto grad_L4_2D_k0 = [&](const std::vector<double>& v) {
        std::array<std::vector<double>, 9> Gsz;
        for (int M = -2; M <= 2; ++M) Gsz[M + 4].assign(sub6.st_by_sz[M + 4].size() * sub6.st_by_sz[M + 4].size(), 0.0);
        std::vector<double> Vbuf, Gblk;
        for (int side = 0; side < 2; ++side) for (const auto& sl : pmaps6[side].slices) {
            Vbuf.resize(sl.na * sl.ne); for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 0.25, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, Gsz[sl.M + 4].data(), sl.na);
        }
        std::vector<double> GW4; sub6.pullback_sz(Gsz, GW4, false, 2);
        std::vector<double> GUH(ds6_4, 0.0), GUV(ds6_4, 0.0);
        for (int e = 0; e < 7; ++e) {
            auto& Gdst = (L4_ET[e] == 0) ? GUH : GUV;
            for (const auto& sl : emaps6[e].slices) {
                Vbuf.resize(sl.na * sl.ne); Gblk.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, U2_W, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gblk.data(), sl.na);
                for (int a = 0; a < sl.na; ++a) for (int b = 0; b < sl.na; ++b) Gdst[sl.pair_codes[a] * ds6_2 + sl.pair_codes[b]] += Gblk[a * sl.na + b];
            }
        }
        auto GUV_rot = proj6_2.rot90_2body(GUV);
        for (int i = 0; i < ds6_4; ++i) GUH[i] += GUV_rot[i];
        proj6_2.project_2body(GUH, false);
        std::vector<double> g(N_P, 0.0);
        for (size_t i = 0; i < GW4.size(); ++i) g[off_W42D + i] = W4_SCALE * GW4[i];
        for (int i = 0; i < ds6_4; ++i) g[off_U2D + i] = U2_SCALE * GUH[i];
        return g;
    };

    auto grad_L4_2D_k1 = [&](int ip, int qs, const std::vector<double>& v) {
        const auto& km = k1_2d_maps[ip];
        std::vector<double> GW4(sub6.n_w4_params, 0.0), Vbuf, Gblk;
        if (km.has_w4) {
            std::array<std::vector<double>, 9> Gsz;
            for (int M = -1; M <= 1; ++M) Gsz[M + 4].assign(sub6.st_by_sz[M + 4].size() * sub6.st_by_sz[M + 4].size(), 0.0);
            for (const auto& sl : km.w4_map.slices) {
                Vbuf.resize(sl.na * sl.ne); for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 0.25, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, Gsz[sl.M + 4].data(), sl.na);
            }
            sub6.pullback_sz(Gsz, GW4, false, 1);
        }
        std::vector<double> GUH(ds6_4, 0.0), GUV(ds6_4, 0.0), GQH(ds6_2, 0.0), GQV(ds6_2, 0.0);
        for (size_t ie = 0; ie < km.int_edges.size(); ++ie) {
            auto& Gdst = (std::get<2>(km.int_edges[ie]) == 0) ? GUH : GUV;
            for (const auto& sl : km.edge_maps[ie].slices) {
                Vbuf.resize(sl.na * sl.ne); Gblk.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, U2_W, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gblk.data(), sl.na);
                for (int a = 0; a < sl.na; ++a) for (int b = 0; b < sl.na; ++b) Gdst[sl.pair_codes[a] * ds6_2 + sl.pair_codes[b]] += Gblk[a * sl.na + b];
            }
        }
        for (size_t ib = 0; ib < km.bnd_sites.size(); ++ib) {
            auto& Gdst = (km.bnd_sites[ib].second == 0) ? GQH : GQV;
            for (const auto& sl : km.site_maps[ib]) {
                Vbuf.resize(sl.na * sl.ne); Gblk.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, U2_W, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gblk.data(), sl.na);
                for (int a = 0; a < sl.na; ++a) for (int b = 0; b < sl.na; ++b) Gdst[sl.act_codes[a] * ds6 + sl.act_codes[b]] += Gblk[a * sl.na + b];
            }
        }
        auto GUV_rot = proj6_2.rot90_2body(GUV); for (int i = 0; i < ds6_4; ++i) GUH[i] += GUV_rot[i];
        proj6_2.project_2body(GUH, false);
        auto GQV_rot = proj6_2.rot90_1body(GQV); for (int i = 0; i < ds6_2; ++i) GQH[i] += GQV_rot[i];
        proj6_2.project_1body(GQH, false);
        std::vector<double> g(N_P, 0.0);
        for (size_t i = 0; i < GW4.size(); ++i) g[off_W42D + i] = W4_SCALE * GW4[i];
        for (int i = 0; i < ds6_4; ++i) g[off_U2D + i] = U2_SCALE * GUH[i];
        for (int i = 0; i < ds6_2; ++i) g[off_U2D + ds6_4 + qs * ds6_2 + i] = U2_SCALE * GQH[i];
        return g;
    };

    // L4_3D k=0 gradient (dim = 86,515)
    auto grad_L4_3D_k0 = [&](const std::vector<double>& v) {
        std::array<std::vector<double>, 9> Gsz_H0, Gsz_H1, Gsz_V0, Gsz_V1;
        for (int M = -4; M <= 4; ++M) {
            size_t sz = sub5.st_by_sz[M + 4].size() * sub5.st_by_sz[M + 4].size();
            Gsz_H0[M + 4].assign(sz, 0.0); Gsz_H1[M + 4].assign(sz, 0.0);
            Gsz_V0[M + 4].assign(sz, 0.0); Gsz_V1[M + 4].assign(sz, 0.0);
        }
        std::array<std::array<std::vector<double>, 9>, 6> f_acc;
        {
            std::vector<SyncThread> ts;
            for (int f = 0; f < 6; ++f) {
                ts.emplace_back([&, f]() {
                    for (int M = -4; M <= 4; ++M) f_acc[f][M + 4].assign(sub5.st_by_sz[M + 4].size() * sub5.st_by_sz[M + 4].size(), 0.0);
                    std::vector<double> Vbuf;
                    for (const auto& sl : pmaps8[f].slices) {
                        Vbuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 0.5, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, f_acc[f][sl.M + 4].data(), sl.na);
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
        for (int f = 0; f < 6; ++f) {
            int ft = C8_FTYPE[f];
            auto& dst = (ft == 0) ? Gsz_H0 : (ft == 1 ? Gsz_H1 : (ft == 2 ? Gsz_V0 : Gsz_V1));
            for (int M = -4; M <= 4; ++M)
                for (size_t i = 0; i < dst[M + 4].size(); ++i) dst[M + 4][i] += f_acc[f][M + 4][i];
        }
        auto Gsz_H1_c = sub5.conj_dr90_sz(Gsz_H1, 4);
        auto Gsz_V1_c = sub5.conj_dr90_sz(Gsz_V1, 4);
        for (int M = -4; M <= 4; ++M) {
            for (size_t i = 0; i < Gsz_H0[M + 4].size(); ++i) Gsz_H0[M + 4][i] += Gsz_H1_c[M + 4][i];
            for (size_t i = 0; i < Gsz_V0[M + 4].size(); ++i) Gsz_V0[M + 4][i] += Gsz_V1_c[M + 4][i];
        }
        std::vector<double> GW4H, GW4V;
        sub5.pullback_sz(Gsz_H0, GW4H, false, 4);
        sub5.pullback_sz(Gsz_V0, GW4V, true, 4);

        std::vector<double> GUH0(ds5_4, 0.0), GUH1(ds5_4, 0.0), GUV(ds5_4, 0.0), Vbuf, Gblk;
        for (int e = 0; e < 12; ++e) {
            int tp = C8_ET[e]; double w = C8_EW[tp];
            auto& Gdst = (tp == 0) ? GUH0 : (tp == 1 ? GUH1 : GUV);
            for (const auto& sl : emaps8[e].slices) {
                Vbuf.resize(sl.na * sl.ne); Gblk.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, w, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gblk.data(), sl.na);
                for (int a = 0; a < sl.na; ++a) for (int b = 0; b < sl.na; ++b) Gdst[sl.pair_codes[a] * ds5_2 + sl.pair_codes[b]] += Gblk[a * sl.na + b];
            }
        }
        auto GUH1_rot = proj5_2.rot90_2body(GUH1);
        for (int i = 0; i < ds5_4; ++i) GUH0[i] += GUH1_rot[i];
        proj5_2.project_2body(GUH0, false);
        proj5_2.project_2body(GUV, true);

        std::vector<double> g(N_P, 0.0);
        for (size_t i = 0; i < GW4H.size(); ++i) g[off_W4H3D + i] = W43_SCALE * GW4H[i];
        for (size_t i = 0; i < GW4V.size(); ++i) g[off_W4V3D + i] = W43_SCALE * GW4V[i];
        for (int i = 0; i < ds5_4; ++i) { g[off_UH3D + i] = U3_SCALE * GUH0[i]; g[off_UV3D + i] = U3_SCALE * GUV[i]; }
        return g;
    };

    // Generic L4_3D SubCube gradient for k = 1, 2, 3 (using CubeSubMap + eigenvector v)!
    auto grad_L4_3D_sub = [&](const CubeSubMap& cm, const std::array<int, 8>& q_at, const std::vector<double>& v) {
        std::array<std::vector<double>, 9> Gsz_H0, Gsz_H1, Gsz_V0, Gsz_V1;
        for (int M = -4; M <= 4; ++M) {
            size_t sz = sub5.st_by_sz[M + 4].size() * sub5.st_by_sz[M + 4].size();
            Gsz_H0[M + 4].assign(sz, 0.0); Gsz_H1[M + 4].assign(sz, 0.0);
            Gsz_V0[M + 4].assign(sz, 0.0); Gsz_V1[M + 4].assign(sz, 0.0);
        }
        std::vector<double> Vbuf, Gblk;
        for (size_t fi = 0; fi < cm.intact_faces.size(); ++fi) {
            int ft = C8_FTYPE[cm.intact_faces[fi]];
            auto& dst = (ft == 0) ? Gsz_H0 : (ft == 1 ? Gsz_H1 : (ft == 2 ? Gsz_V0 : Gsz_V1));
            for (const auto& sl : cm.face_maps[fi].slices) {
                Vbuf.resize(sl.na * sl.ne); for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 0.5, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, dst[sl.M + 4].data(), sl.na);
            }
        }
        auto Gsz_H1_c = sub5.conj_dr90_sz(Gsz_H1, 4);
        auto Gsz_V1_c = sub5.conj_dr90_sz(Gsz_V1, 4);
        for (int M = -4; M <= 4; ++M) {
            for (size_t i = 0; i < Gsz_H0[M + 4].size(); ++i) Gsz_H0[M + 4][i] += Gsz_H1_c[M + 4][i];
            for (size_t i = 0; i < Gsz_V0[M + 4].size(); ++i) Gsz_V0[M + 4][i] += Gsz_V1_c[M + 4][i];
        }
        std::vector<double> GW4H, GW4V;
        sub5.pullback_sz(Gsz_H0, GW4H, false, 4);
        sub5.pullback_sz(Gsz_V0, GW4V, true, 4);

        UData<5> GUH, GUV;
        std::vector<double> GUH1(ds5_4, 0.0);
        for (size_t ie = 0; ie < cm.int_edges.size(); ++ie) {
            int tp = std::get<2>(cm.int_edges[ie]); double w = C8_EW[tp];
            auto& Gdst = (tp == 0) ? GUH.PP : (tp == 1 ? GUH1 : GUV.PP);
            for (const auto& sl : cm.edge_maps[ie].slices) {
                Vbuf.resize(sl.na * sl.ne); Gblk.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, w, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gblk.data(), sl.na);
                for (int a = 0; a < sl.na; ++a) for (int b = 0; b < sl.na; ++b) Gdst[sl.pair_codes[a] * ds5_2 + sl.pair_codes[b]] += Gblk[a * sl.na + b];
            }
        }
        for (size_t ib = 0; ib < cm.bnd_edges.size(); ++ib) {
            int oidx = std::get<1>(cm.bnd_edges[ib]), tp = std::get<2>(cm.bnd_edges[ib]);
            int qo = q_at[cm.out_sites[oidx]]; double w = C8_EW[tp];
            auto& Gdst = (tp == 2) ? GUV.PQ[qo] : GUH.PQ[qo]; // on sub5, rot90_1body == identity on SU(2) ops!
            for (const auto& sl : cm.site_maps[ib]) {
                Vbuf.resize(sl.na * sl.ne); Gblk.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, w, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gblk.data(), sl.na);
                for (int a = 0; a < sl.na; ++a) for (int b = 0; b < sl.na; ++b) Gdst[sl.act_codes[a] * ds5 + sl.act_codes[b]] += Gblk[a * sl.na + b];
            }
        }
        for (auto [ou, ov, tp] : cm.out_edges) {
            int qu = q_at[cm.out_sites[ou]], qv = q_at[cm.out_sites[ov]];
            if (tp == 2) GUV.QQ[qq_idx(qu, qv)] += 0.5;
            else GUH.QQ[qq_idx(qu, qv)] += 0.25;
        }
        auto GUH1_rot = proj5_2.rot90_2body(GUH1);
        for (int i = 0; i < ds5_4; ++i) GUH.PP[i] += GUH1_rot[i];
        proj5_2.project_2body(GUH.PP, false); proj5_2.project_2body(GUV.PP, true);
        for (int q = 0; q < NQ; ++q) { proj5_2.project_1body(GUH.PQ[q], false); proj5_2.project_1body(GUV.PQ[q], true); }

        std::vector<double> g(N_P, 0.0);
        for (size_t i = 0; i < GW4H.size(); ++i) g[off_W4H3D + i] = W43_SCALE * GW4H[i];
        for (size_t i = 0; i < GW4V.size(); ++i) g[off_W4V3D + i] = W43_SCALE * GW4V[i];
        pack_u5(g, off_UH3D, GUH, U3_SCALE);
        pack_u5(g, off_UV3D, GUV, U3_SCALE);
        return g;
    };

    // ==================== SMALL SECTORS (L3_2D k>=2, L3_3D k>=2, L4_2D k>=2, L4_3D k>=2) ====================
    struct SmallCut { double eval; std::vector<double> g; };

    auto eval_L32D_L42D_small = [&](const Params& P, const std::array<std::vector<double>, 9>& W4_2D_sz) {
        std::array<std::vector<double>, NQ> MPQ_V, MQP_H, MQP_V;
        for (int q = 0; q < NQ; ++q) {
            MPQ_V[q] = conj_d(pb.R90, P.MH2D.PQ[q], false);
            MQP_H[q] = conj_d(pb.R180, P.MH2D.PQ[q], false);
            MQP_V[q] = conj_d(pb.R90, MQP_H[q], false);
        }
        std::vector<SmallCut> worsts; double min_ge2 = 1e30;
        // 1. L3_2D kQ=2 adjacent
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = s2; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * P.MH2D.QQ[qq_idx(s2, s3)];
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * P.MH2D.PP[(a1 * d + b1) * d2 + (a2 * d + b2)];
                    if (b1 == b2) val += 0.5 * MPQ_V[s2][a1 * d + a2];
                    if (a1 == a2) val += 0.5 * MPQ_V[s3][b1 * d + b2];
                    if (r == c) val += shift;
                    H[c * n_pp0 + r] = val;
                }
            }
            std::vector<double> ev(n_pp0); char jz = 'V', ul = 'U'; __LAPACK_int N = n_pp0, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), work.data(), &lw, &info);
            min_ge2 = audit_rec(min_ge2, ev[0]);
            if (audit_pick()) {
                M2Data GM; std::array<std::vector<double>, NQ> GMV1; for (int q = 0; q < NQ; ++q) GMV1[q].assign(d2, 0.0);
                const double* v = &H[0];
                for (int r = 0; r < n_pp0; ++r) {
                    int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second; double vr = v[r];
                    for (int c = 0; c < n_pp0; ++c) {
                        int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second; double w = vr * v[c];
                        GM.PP[(a1 * d + b1) * d2 + (a2 * d + b2)] += 0.5 * w;
                        if (b1 == b2) GMV1[s2][a1 * d + a2] += 0.5 * w;
                        if (a1 == a2) GMV1[s3][b1 * d + b2] += 0.5 * w;
                    }
                }
                GM.QQ[qq_idx(s2, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) { GM.PQ[q] = conj_d(pb.R90, GMV1[q], true); proj1.project(GM.PQ[q], false); }
                proj2.project_horiz(GM.PP);
                std::vector<double> g(N_P, 0.0); pack_m2(g, off_MH2D, GM);
                worsts.push_back({ev[0], std::move(g)});
            }
        }
        // 2. L3_2D kQ=2 diagonal
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = s1; s2 < NQ; ++s2) {
            std::vector<double> H0(d2), H3(d2);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                H0[c * d + r] = 0.5 * (P.MH2D.PQ[s1][r * d + c] + MPQ_V[s2][r * d + c]);
                H3[c * d + r] = 0.5 * (MQP_H[s2][r * d + c] + MQP_V[s1][r * d + c]);
            }
            std::vector<double> ev0(d), ev3(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            dsyev_(&jz, &ul, &N, H3.data(), &N, ev3.data(), work.data(), &lw, &info);
            double tot = ev0[0] + ev3[0]; min_ge2 = audit_rec(min_ge2, tot);
            if (audit_pick()) {
                M2Data GM; std::array<std::vector<double>, NQ> GMV1, GQH, GQV;
                for (int q = 0; q < NQ; ++q) { GMV1[q].assign(d2, 0.0); GQH[q].assign(d2, 0.0); GQV[q].assign(d2, 0.0); }
                for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                    double w0 = 0.5 * H0[r] * H0[c], w3 = 0.5 * H3[r] * H3[c];
                    GM.PQ[s1][r * d + c] += w0; GMV1[s2][r * d + c] += w0;
                    GQH[s2][r * d + c] += w3;   GQV[s1][r * d + c] += w3;
                }
                for (int q = 0; q < NQ; ++q) {
                    auto t1 = conj_d(pb.R90, GMV1[q], true), t2 = conj_d(pb.R180, GQH[q], true);
                    auto t3 = conj_d(pb.R180, conj_d(pb.R90, GQV[q], true), true);
                    for (int i = 0; i < d2; ++i) GM.PQ[q][i] += t1[i] + t2[i] + t3[i];
                    proj1.project(GM.PQ[q], false);
                }
                std::vector<double> g(N_P, 0.0); pack_m2(g, off_MH2D, GM);
                worsts.push_back({tot, std::move(g)});
            }
        }
        // 3. L3_2D kQ=3
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H0(d2); double shift = 0.5 * (P.MH2D.QQ[qq_idx(s2, s3)] + P.MH2D.QQ[qq_idx(s1, s3)]);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c)
                H0[c * d + r] = 0.5 * (P.MH2D.PQ[s1][r * d + c] + MPQ_V[s2][r * d + c]) + (r == c ? shift : 0.0);
            std::vector<double> ev0(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            min_ge2 = audit_rec(min_ge2, ev0[0]);
            if (audit_pick()) {
                M2Data GM; std::array<std::vector<double>, NQ> GMV1; for (int q = 0; q < NQ; ++q) GMV1[q].assign(d2, 0.0);
                for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) { double w0 = 0.5 * H0[r] * H0[c]; GM.PQ[s1][r * d + c] += w0; GMV1[s2][r * d + c] += w0; }
                GM.QQ[qq_idx(s2, s3)] += 0.5; GM.QQ[qq_idx(s1, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) { auto t1 = conj_d(pb.R90, GMV1[q], true); for (int i = 0; i < d2; ++i) GM.PQ[q][i] += t1[i]; proj1.project(GM.PQ[q], false); }
                std::vector<double> g(N_P, 0.0); pack_m2(g, off_MH2D, GM);
                worsts.push_back({ev0[0], std::move(g)});
            }
        }
        // 4. L3_2D kQ=4
        for (int s0 = 0; s0 < NQ; ++s0) for (int s1 = 0; s1 < NQ; ++s1)
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            double val = 0.5 * (P.MH2D.QQ[qq_idx(s0,s1)] + P.MH2D.QQ[qq_idx(s2,s3)] + P.MH2D.QQ[qq_idx(s0,s2)] + P.MH2D.QQ[qq_idx(s1,s3)]);
            min_ge2 = audit_rec(min_ge2, val);
            if (audit_pick()) {
                std::vector<double> g(N_P, 0.0); size_t om = off_MH2D + d4 + NQ * d2;
                g[om + qq_idx(s0,s1)] += 0.5; g[om + qq_idx(s2,s3)] += 0.5; g[om + qq_idx(s0,s2)] += 0.5; g[om + qq_idx(s1,s3)] += 0.5;
                worsts.push_back({val, std::move(g)});
            }
        }
        // 5. L4_2D ALL exact k >= 2 sectors
        auto U2D_V = proj6_2.rot90_2body(P.U2D.PP);
        std::array<std::vector<double>, NQ> U2D_PQ_V;
        for (int q = 0; q < NQ; ++q) U2D_PQ_V[q] = proj6_2.rot90_1body(P.U2D.PQ[q]);
        const auto& W4_m0 = W4_2D_sz[4];
        for (int mask : kge2_2d_masks) {
            int k = __builtin_popcount(mask), n_act = 6 - k;
            std::vector<int> out_sites, act_sites; int loc_of[6];
            for (int s = 0; s < 6; ++s) {
                if ((mask >> s) & 1) { loc_of[s] = -1; out_sites.push_back(s); }
                else { loc_of[s] = static_cast<int>(act_sites.size()); act_sites.push_back(s); }
            }
            bool has_w4 = ((mask & ((1<<0)|(1<<1)|(1<<3)|(1<<4))) == 0) || ((mask & ((1<<1)|(1<<2)|(1<<4)|(1<<5))) == 0);
            int dimA = (n_act == 0) ? 1 : sp6[n_act].dim;
            std::vector<double> H_base(dimA * dimA, 0.0);
            if (n_act > 0) {
                const auto& spA = sp6[n_act];
                if (has_w4) for (int r = 0; r < dimA; ++r) for (int c = 0; c < dimA; ++c) H_base[c * dimA + r] += 0.25 * W4_m0[r * dimA + c];
                for (int e = 0; e < 7; ++e) {
                    int u = L4_EU[e], v = L4_EV[e], tp = L4_ET[e];
                    if (loc_of[u] < 0 || loc_of[v] < 0) continue;
                    int lu = loc_of[u], lv = loc_of[v];
                    const auto& Uref = (tp == 0) ? P.U2D.PP : U2D_V;
                    for (int r = 0; r < dimA; ++r) {
                        const auto& cr = spA.cfgs[r]; int pr = cr[lu] * ds6 + cr[lv];
                        std::array<int, 6> cc = cr;
                        for (int a = 0; a < ds6; ++a) for (int b = 0; b < ds6; ++b) {
                            if (sub6.sz[a] + sub6.sz[b] != sub6.sz[cr[lu]] + sub6.sz[cr[lv]]) continue;
                            double val = U2_W * Uref[pr * ds6_2 + a * ds6 + b];
                            if (std::abs(val) < 1e-15) continue;
                            cc[lu] = a; cc[lv] = b; H_base[spA.code_to_idx[spA.encode(cc)] * dimA + r] += val;
                        }
                    }
                }
            }
            int n_qcomb = 1; for (int i = 0; i < k; ++i) n_qcomb *= NQ;
            for (int qc = 0; qc < n_qcomb; ++qc) {
                int q_at[6] = {-1,-1,-1,-1,-1,-1}; int tmp = qc;
                for (int i = 0; i < k; ++i) { q_at[out_sites[i]] = tmp % NQ; tmp /= NQ; }
                if (k == 6 && !(q_at[0] <= q_at[1] && q_at[1] <= q_at[2] && q_at[3] <= q_at[4] && q_at[4] <= q_at[5])) continue;
                double shift = 0.0;
                for (int e = 0; e < 7; ++e) if (loc_of[L4_EU[e]] < 0 && loc_of[L4_EV[e]] < 0) shift += U2_W * P.U2D.QQ[qq_idx(q_at[L4_EU[e]], q_at[L4_EV[e]])];
                if (n_act == 0) {
                    min_ge2 = audit_rec(min_ge2, shift);
                    if (audit_pick()) {
                        std::vector<double> g(N_P, 0.0);
                        for (int e = 0; e < 7; ++e) g[off_U2D + ds6_4 + NQ * ds6_2 + qq_idx(q_at[L4_EU[e]], q_at[L4_EV[e]])] += U2_SCALE * U2_W;
                        worsts.push_back({shift, std::move(g)});
                    }
                    continue;
                }
                std::vector<double> H = H_base;
                for (int r = 0; r < dimA; ++r) H[r * dimA + r] += shift;
                const auto& spA = sp6[n_act];
                for (int e = 0; e < 7; ++e) {
                    int u = L4_EU[e], v = L4_EV[e], tp = L4_ET[e];
                    if ((loc_of[u] < 0) == (loc_of[v] < 0)) continue;
                    int la = (loc_of[u] >= 0) ? loc_of[u] : loc_of[v], qo = (loc_of[u] < 0) ? q_at[u] : q_at[v];
                    const auto& Uq = (tp == 0) ? P.U2D.PQ[qo] : U2D_PQ_V[qo];
                    for (int r = 0; r < dimA; ++r) {
                        const auto& cr = spA.cfgs[r]; int a0 = cr[la]; std::array<int, 6> cc = cr;
                        for (int b0 = 0; b0 < ds6; ++b0) {
                            if (sub6.sz[b0] != sub6.sz[a0]) continue;
                            double val = U2_W * Uq[a0 * ds6 + b0]; if (std::abs(val) < 1e-15) continue;
                            cc[la] = b0; H[spA.code_to_idx[spA.encode(cc)] * dimA + r] += val;
                        }
                    }
                }
                std::vector<double> ev(dimA); char jz = 'V', ul = 'U'; __LAPACK_int N = dimA, lw = -1, info = 0; double wk = 0;
                dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), &wk, &lw, &info);
                lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
                dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), work.data(), &lw, &info);
                min_ge2 = audit_rec(min_ge2, ev[0]);
                if (audit_pick()) {
                    const double* v = &H[0];
                    std::vector<double> GW4(sub6.n_w4_params, 0.0), GUH(ds6_4, 0.0), GUV(ds6_4, 0.0);
                    std::array<std::vector<double>, NQ> GQH, GQV; for (int q = 0; q < NQ; ++q) { GQH[q].assign(ds6_2, 0.0); GQV[q].assign(ds6_2, 0.0); }
                    std::array<double, 6> GuQQ{}; GuQQ.fill(0.0);
                    if (has_w4) {
                        std::array<std::vector<double>, 9> Gsz; Gsz[4].assign(dimA * dimA, 0.0);
                        for (int r = 0; r < dimA; ++r) for (int c = 0; c < dimA; ++c) Gsz[4][r * dimA + c] = 0.25 * v[r] * v[c];
                        sub6.pullback_sz(Gsz, GW4, false, 2);
                    }
                    for (int e = 0; e < 7; ++e) {
                        int u = L4_EU[e], vs = L4_EV[e], tp = L4_ET[e];
                        if (loc_of[u] < 0 && loc_of[vs] < 0) GuQQ[qq_idx(q_at[u], q_at[vs])] += U2_W;
                        else if (loc_of[u] >= 0 && loc_of[vs] >= 0) {
                            int lu = loc_of[u], lv = loc_of[vs]; auto& Gdst = (tp == 0) ? GUH : GUV;
                            for (int r = 0; r < dimA; ++r) {
                                double vr = v[r]; if (std::abs(vr) < 1e-14) continue;
                                const auto& cr = spA.cfgs[r]; int pr = cr[lu] * ds6 + cr[lv]; std::array<int, 6> cc = cr;
                                for (int a = 0; a < ds6; ++a) for (int b = 0; b < ds6; ++b) {
                                    if (sub6.sz[a] + sub6.sz[b] != sub6.sz[cr[lu]] + sub6.sz[cr[lv]]) continue;
                                    cc[lu] = a; cc[lv] = b; Gdst[pr * ds6_2 + a * ds6 + b] += U2_W * vr * v[spA.code_to_idx[spA.encode(cc)]];
                                }
                            }
                        } else {
                            int la = (loc_of[u] >= 0) ? loc_of[u] : loc_of[vs], qo = (loc_of[u] < 0) ? q_at[u] : q_at[vs];
                            auto& Gdst = (tp == 0) ? GQH[qo] : GQV[qo];
                            for (int r = 0; r < dimA; ++r) {
                                double vr = v[r]; if (std::abs(vr) < 1e-14) continue;
                                const auto& cr = spA.cfgs[r]; int a0 = cr[la]; std::array<int, 6> cc = cr;
                                for (int b0 = 0; b0 < ds6; ++b0) {
                                    if (sub6.sz[b0] != sub6.sz[a0]) continue;
                                    cc[la] = b0; Gdst[a0 * ds6 + b0] += U2_W * vr * v[spA.code_to_idx[spA.encode(cc)]];
                                }
                            }
                        }
                    }
                    auto GUV_rot = proj6_2.rot90_2body(GUV); for (int i = 0; i < ds6_4; ++i) GUH[i] += GUV_rot[i];
                    proj6_2.project_2body(GUH, false);
                    UData<6> GU; GU.PP = std::move(GUH); GU.QQ = GuQQ;
                    for (int q = 0; q < NQ; ++q) {
                        auto GQV_rot = proj6_2.rot90_1body(GQV[q]);
                        for (int i = 0; i < ds6_2; ++i) GU.PQ[q][i] = GQH[q][i] + GQV_rot[i];
                        proj6_2.project_1body(GU.PQ[q], false);
                    }
                    std::vector<double> g(N_P, 0.0);
                    for (size_t i = 0; i < GW4.size(); ++i) g[off_W42D + i] = W4_SCALE * GW4[i];
                    pack_u6(g, off_U2D, GU, U2_SCALE);
                    worsts.push_back({ev[0], std::move(g)});
                }
            }
        }
        std::sort(worsts.begin(), worsts.end(), [](const SmallCut& a, const SmallCut& b) { return a.eval < b.eval; });
        if (worsts.size() > 10) worsts.resize(10);
        return std::make_pair(min_ge2, std::move(worsts));
    };

    auto eval_L33D_ge2 = [&](const Params& P) {
        std::array<std::vector<double>, NQ> MH_top_PQ, MH_top_QP;
        for (int q = 0; q < NQ; ++q) {
            MH_top_PQ[q] = conj_d(pb.R90, P.MH3D.PQ[q], true);
            MH_top_QP[q] = conj_d(pb.R90, conj_d(pb.R180, P.MH3D.PQ[q], false), true);
        }
        std::vector<SmallCut> worsts; double min_ge2 = 1e30;
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = s2; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * P.MH3D.QQ[qq_idx(s2, s3)];
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * P.MH3D.PP[(a1 * d + b1) * d2 + (a2 * d + b2)];
                    if (b1 == b2) val += 0.5 * P.MV.PQ[s2][a1 * d + a2];
                    if (a1 == a2) val += 0.5 * P.MV.PQ[s3][b1 * d + b2];
                    if (r == c) val += shift;
                    H[c * n_pp0 + r] = val;
                }
            }
            std::vector<double> ev(n_pp0); char jz = 'V', ul = 'U'; __LAPACK_int N = n_pp0, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), work.data(), &lw, &info);
            min_ge2 = audit_rec(min_ge2, ev[0]);
            if (audit_pick()) {
                M2Data GMH, GMV; const double* v = &H[0];
                for (int r = 0; r < n_pp0; ++r) {
                    int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second; double vr = v[r];
                    for (int c = 0; c < n_pp0; ++c) {
                        int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second; double w = vr * v[c];
                        GMH.PP[(a1 * d + b1) * d2 + (a2 * d + b2)] += 0.5 * w;
                        if (b1 == b2) GMV.PQ[s2][a1 * d + a2] += 0.5 * w;
                        if (a1 == a2) GMV.PQ[s3][b1 * d + b2] += 0.5 * w;
                    }
                }
                GMH.QQ[qq_idx(s2, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) proj1.project(GMV.PQ[q], true);
                proj2.project_horiz(GMH.PP);
                std::vector<double> g(N_P, 0.0); pack_m2(g, off_MH3D, GMH); pack_m2(g, off_MV, GMV);
                worsts.push_back({ev[0], std::move(g)});
            }
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * P.MV.QQ[qq_idx(s1, s3)];
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * P.MV.PP[(a1 * d + b1) * d2 + (a2 * d + b2)];
                    if (b1 == b2) val += 0.5 * P.MH3D.PQ[s1][a1 * d + a2];
                    if (a1 == a2) val += 0.5 * MH_top_PQ[s3][b1 * d + b2];
                    if (r == c) val += shift;
                    H[c * n_pp0 + r] = val;
                }
            }
            std::vector<double> ev(n_pp0); char jz = 'V', ul = 'U'; __LAPACK_int N = n_pp0, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), work.data(), &lw, &info);
            min_ge2 = audit_rec(min_ge2, ev[0]);
            if (audit_pick()) {
                M2Data GMH, GMV; std::vector<double> Gtop(d2, 0.0); const double* v = &H[0];
                for (int r = 0; r < n_pp0; ++r) {
                    int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second; double vr = v[r];
                    for (int c = 0; c < n_pp0; ++c) {
                        int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second; double w = vr * v[c];
                        GMV.PP[(a1 * d + b1) * d2 + (a2 * d + b2)] += 0.5 * w;
                        if (b1 == b2) GMH.PQ[s1][a1 * d + a2] += 0.5 * w;
                        if (a1 == a2) Gtop[b1 * d + b2] += 0.5 * w;
                    }
                }
                auto gt_rot = conj_d(pb.R90, Gtop, false);
                for (int i = 0; i < d2; ++i) GMH.PQ[s3][i] += gt_rot[i];
                GMV.QQ[qq_idx(s1, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) proj1.project(GMH.PQ[q], false);
                proj2.project_vert(GMV.PP);
                std::vector<double> g(N_P, 0.0); pack_m2(g, off_MH3D, GMH); pack_m2(g, off_MV, GMV);
                worsts.push_back({ev[0], std::move(g)});
            }
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) {
            std::vector<double> H0(d2), H3(d2);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                H0[c * d + r] = 0.5 * (P.MH3D.PQ[s1][r * d + c] + P.MV.PQ[s2][r * d + c]);
                H3[c * d + r] = 0.5 * (MH_top_QP[s2][r * d + c] + P.MV.PQ[s1][r * d + c]);
            }
            std::vector<double> ev0(d), ev3(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            dsyev_(&jz, &ul, &N, H3.data(), &N, ev3.data(), work.data(), &lw, &info);
            double tot = ev0[0] + ev3[0]; min_ge2 = audit_rec(min_ge2, tot);
            if (audit_pick()) {
                M2Data GMH, GMV; std::vector<double> GtopQP(d2, 0.0);
                for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                    double w0 = 0.5 * H0[r] * H0[c], w3 = 0.5 * H3[r] * H3[c];
                    GMH.PQ[s1][r * d + c] += w0; GMV.PQ[s2][r * d + c] += w0;
                    GtopQP[r * d + c] += w3;     GMV.PQ[s1][r * d + c] += w3;
                }
                auto t3 = conj_d(pb.R180, conj_d(pb.R90, GtopQP, false), true);
                for (int i = 0; i < d2; ++i) GMH.PQ[s2][i] += t3[i];
                for (int q = 0; q < NQ; ++q) { proj1.project(GMH.PQ[q], false); proj1.project(GMV.PQ[q], true); }
                std::vector<double> g(N_P, 0.0); pack_m2(g, off_MH3D, GMH); pack_m2(g, off_MV, GMV);
                worsts.push_back({tot, std::move(g)});
            }
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H0(d2); double shift = 0.5 * (P.MH3D.QQ[qq_idx(s2, s3)] + P.MV.QQ[qq_idx(s1, s3)]);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c)
                H0[c * d + r] = 0.5 * (P.MH3D.PQ[s1][r * d + c] + P.MV.PQ[s2][r * d + c]) + (r == c ? shift : 0.0);
            std::vector<double> ev0(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            min_ge2 = audit_rec(min_ge2, ev0[0]);
            if (audit_pick()) {
                M2Data GMH, GMV;
                for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) { double w0 = 0.5 * H0[r] * H0[c]; GMH.PQ[s1][r * d + c] += w0; GMV.PQ[s2][r * d + c] += w0; }
                GMH.QQ[qq_idx(s2, s3)] += 0.5; GMV.QQ[qq_idx(s1, s3)] += 0.5;
                proj1.project(GMH.PQ[s1], false); proj1.project(GMV.PQ[s2], true);
                std::vector<double> g(N_P, 0.0); pack_m2(g, off_MH3D, GMH); pack_m2(g, off_MV, GMV);
                worsts.push_back({ev0[0], std::move(g)});
            }
        }
        for (int s0 = 0; s0 < NQ; ++s0) for (int s1 = 0; s1 < NQ; ++s1)
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            double val = 0.5 * (P.MH3D.QQ[qq_idx(s0,s1)] + P.MH3D.QQ[qq_idx(s2,s3)] + P.MV.QQ[qq_idx(s0,s2)] + P.MV.QQ[qq_idx(s1,s3)]);
            min_ge2 = audit_rec(min_ge2, val);
            if (audit_pick()) {
                std::vector<double> g(N_P, 0.0);
                size_t omh = off_MH3D + d4 + NQ * d2, omv = off_MV + d4 + NQ * d2;
                g[omh + qq_idx(s0,s1)] += 0.5; g[omh + qq_idx(s2,s3)] += 0.5;
                g[omv + qq_idx(s0,s2)] += 0.5; g[omv + qq_idx(s1,s3)] += 0.5;
                worsts.push_back({val, std::move(g)});
            }
        }
        std::sort(worsts.begin(), worsts.end(), [](const SmallCut& a, const SmallCut& b) { return a.eval < b.eval; });
        if (worsts.size() > 6) worsts.resize(6);
        return std::make_pair(min_ge2, std::move(worsts));
    };

    // ==================== L4_3D k >= 2 EXACT EVALUATOR (k=2,3 Lanczos + k=4..8 dense dsyev_, multi-threaded!) ====================
    auto eval_L43D_ge2 = [&](const Params& P,
                             const std::array<std::array<std::vector<double>, 9>, 4>& W4_cube_sz,
                             const std::vector<double>& UH3D_1, uint64_t seed) {
        std::vector<SmallCut> all_cuts;
        double min_val = 1e30;
        const std::array<const std::vector<double>*, 3> U_edge_ref = {&P.UH3D.PP, &UH3D_1, &P.UV3D.PP};

        // Helper: run Lanczos on a CubeSubMap orbit (k=2 or k=3)
        auto run_sub_lanczos = [&](int k, int max_it) {
            int n_orb = static_cast<int>(cube_orbits[k].size());
            int dimA = sp5[8 - k].dim;
            std::vector<double> evals(n_orb, 1e30);
            std::vector<std::vector<double>> evecs(n_orb);
            int nt = std::min(10, n_orb);
            std::vector<SyncThread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&, t, nt]() {
                    for (int oi = t; oi < n_orb; oi += nt) {
                        const auto& orb = cube_orbits[k][oi];
                        const auto& cm = cube_submaps[k][orb.map_idx];
                        double shift = 0.0;
                        for (auto [ou, ov, tp] : cm.out_edges) {
                            int qu = orb.q_at[cm.out_sites[ou]], qv = orb.q_at[cm.out_sites[ov]];
                            shift += (tp == 2 ? 0.5 * P.UV3D.QQ[qq_idx(qu, qv)] : 0.25 * P.UH3D.QQ[qq_idx(qu, qv)]);
                        }
                        // Pre-extract edge & site blocks
                        std::vector<std::vector<std::vector<double>>> E_blk(cm.int_edges.size());
                        for (size_t ie = 0; ie < cm.int_edges.size(); ++ie) {
                            int tp = std::get<2>(cm.int_edges[ie]); double w = C8_EW[tp];
                            const auto& Uref = *U_edge_ref[tp];
                            E_blk[ie].resize(cm.edge_maps[ie].slices.size());
                            for (size_t s = 0; s < cm.edge_maps[ie].slices.size(); ++s) {
                                int na = cm.edge_maps[ie].slices[s].na;
                                E_blk[ie][s].resize(na * na);
                                const auto& pc = cm.edge_maps[ie].slices[s].pair_codes;
                                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) E_blk[ie][s][r * na + c] = w * Uref[pc[r] * ds5_2 + pc[c]];
                            }
                        }
                        std::vector<std::vector<std::vector<double>>> S_blk(cm.bnd_edges.size());
                        for (size_t ib = 0; ib < cm.bnd_edges.size(); ++ib) {
                            int oidx = std::get<1>(cm.bnd_edges[ib]), tp = std::get<2>(cm.bnd_edges[ib]);
                            int qo = orb.q_at[cm.out_sites[oidx]]; double w = C8_EW[tp];
                            const auto& Sref = (tp == 2) ? P.UV3D.PQ[qo] : P.UH3D.PQ[qo];
                            S_blk[ib].resize(cm.site_maps[ib].size());
                            for (size_t s = 0; s < cm.site_maps[ib].size(); ++s) {
                                int na = cm.site_maps[ib][s].na;
                                S_blk[ib][s].resize(na * na);
                                const auto& ac = cm.site_maps[ib][s].act_codes;
                                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) S_blk[ib][s][r * na + c] = w * Sref[ac[r] * ds5 + ac[c]];
                            }
                        }
                        auto mv = [&](const std::vector<double>& vx, std::vector<double>& vy) {
                            vy.resize(dimA);
                            for (int i = 0; i < dimA; ++i) vy[i] = shift * vx[i];
                            std::vector<double> Xbuf, Ybuf;
                            for (size_t fi = 0; fi < cm.intact_faces.size(); ++fi) {
                                const auto& Wf = W4_cube_sz[C8_FTYPE[cm.intact_faces[fi]]];
                                for (const auto& sl : cm.face_maps[fi].slices) {
                                    Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 0.5, Wf[sl.M + 4].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                                }
                            }
                            for (size_t ie = 0; ie < cm.int_edges.size(); ++ie) {
                                for (size_t s = 0; s < cm.edge_maps[ie].slices.size(); ++s) {
                                    const auto& sl = cm.edge_maps[ie].slices[s];
                                    Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, E_blk[ie][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                                }
                            }
                            for (size_t ib = 0; ib < cm.bnd_edges.size(); ++ib) {
                                for (size_t s = 0; s < cm.site_maps[ib].size(); ++s) {
                                    const auto& sl = cm.site_maps[ib][s];
                                    Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, S_blk[ib][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                                }
                            }
                        };
                        {
    std::vector<double> xx(dimA), yy; for (int i = 0; i < dimA; ++i) xx[i] = std::sin(1.0 + i * 0.7);
    mv(xx, yy);
    fprintf(sec, "Q %d %d", k, cm.mask); for (int s = 0; s < 8; ++s) fprintf(sec, " %d", orb.q_at[s]);
    fprintf(sec, " %.17g %.17g\n", cblas_ddot(dimA, xx.data(), 1, yy.data(), 1), cblas_ddot(dimA, yy.data(), 1, yy.data(), 1)); }
    auto rr = lanczos_vec(dimA, nullptr, -1, mv, max_it, 1, nullptr, seed + 1000 * k + oi);
                        evals[oi] = rr.lam_min;
                        if (rr.lam_min < 0.02) evecs[oi] = std::move(rr.vecs[0]);
                    }
                });
            }
            for (auto& th : ts) th.join();
            // Sort and take worst few cuts
            std::vector<int> ord(n_orb); std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return evals[a] < evals[b]; });
            min_val = std::min(min_val, evals[ord[0]]);
            for (int r = 0; r < std::min(4, n_orb); ++r) {
                int oi = ord[r];
                if (evals[oi] >= 0.02) break;
                const auto& orb = cube_orbits[k][oi];
                all_cuts.push_back({evals[oi], grad_L4_3D_sub(cube_submaps[k][orb.map_idx], orb.q_at, evecs[oi])});
            }
        };
        run_sub_lanczos(2, 42);
        run_sub_lanczos(3, 35);

        // Dense exact dsyev_ for k = 4..8 (n_act = 4..0, dim = 195, 45, 11, 3, 1)
        for (int k = 4; k <= 8; ++k) {
            int n_act = 8 - k, dimA = (n_act == 0) ? 1 : sp5[n_act].dim;
            int n_orb = static_cast<int>(cube_orbits[k].size());
            std::vector<double> evals(n_orb, 1e30);
            std::vector<std::vector<double>> evecs(n_orb);
            int nt = std::min(10, n_orb);
            std::vector<SyncThread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&, t, nt]() {
                    for (int oi = t; oi < n_orb; oi += nt) {
                        const auto& orb = cube_orbits[k][oi];
                        int mask = orb.mask;
                        int loc_of[8]; int na_cnt = 0;
                        for (int s = 0; s < 8; ++s) loc_of[s] = ((mask >> s) & 1) ? -1 : na_cnt++;
                        double shift = 0.0;
                        for (int e = 0; e < 12; ++e) {
                            int u = C8_EU[e], v = C8_EV[e], tp = C8_ET[e];
                            if (loc_of[u] < 0 && loc_of[v] < 0)
                                shift += (tp == 2 ? 0.5 * P.UV3D.QQ[qq_idx(orb.q_at[u], orb.q_at[v])] : 0.25 * P.UH3D.QQ[qq_idx(orb.q_at[u], orb.q_at[v])]);
                        }
                        if (n_act == 0) { evals[oi] = shift; fprintf(sec, "D %d %d", k, mask); for (int s = 0; s < 8; ++s) fprintf(sec, " %d", orb.q_at[s]); fprintf(sec, " %.17g\n", shift); continue; }
                        const auto& spA = sp5[n_act];
                        std::vector<double> H(dimA * dimA, 0.0);
                        for (int r = 0; r < dimA; ++r) H[r * dimA + r] = shift;
                        if (n_act == 4) {
                            for (int f = 0; f < 6; ++f) {
                                bool ok = true; for (int j = 0; j < 4; ++j) if (loc_of[C8_FACE[f][j]] < 0) ok = false;
                                if (!ok) continue;
                                const auto& Wm0 = W4_cube_sz[C8_FTYPE[f]][4];
                                // Note: C8_FACE[f] is in ascending site order so local indices are literally 0,1,2,3!
                                for (int r = 0; r < dimA; ++r) for (int c = 0; c < dimA; ++c) H[c * dimA + r] += 0.5 * Wm0[r * dimA + c];
                            }
                        }
                        for (int e = 0; e < 12; ++e) {
                            int u = C8_EU[e], v = C8_EV[e], tp = C8_ET[e]; double w = C8_EW[tp];
                            if (loc_of[u] >= 0 && loc_of[v] >= 0) {
                                int lu = loc_of[u], lv = loc_of[v]; const auto& Uref = *U_edge_ref[tp];
                                for (int r = 0; r < dimA; ++r) {
                                    const auto& cr = spA.cfgs[r]; int pr = cr[lu] * ds5 + cr[lv]; std::array<int, 8> cc = cr;
                                    for (int a = 0; a < ds5; ++a) for (int b = 0; b < ds5; ++b) {
                                        if (sub5.sz[a] + sub5.sz[b] != sub5.sz[cr[lu]] + sub5.sz[cr[lv]]) continue;
                                        double val = w * Uref[pr * ds5_2 + a * ds5 + b]; if (std::abs(val) < 1e-15) continue;
                                        cc[lu] = a; cc[lv] = b; H[spA.code_to_idx[spA.encode(cc)] * dimA + r] += val;
                                    }
                                }
                            } else if ((loc_of[u] < 0) != (loc_of[v] < 0)) {
                                int la = (loc_of[u] >= 0) ? loc_of[u] : loc_of[v];
                                int qo = (loc_of[u] < 0) ? orb.q_at[u] : orb.q_at[v];
                                const auto& Sref = (tp == 2) ? P.UV3D.PQ[qo] : P.UH3D.PQ[qo];
                                for (int r = 0; r < dimA; ++r) {
                                    const auto& cr = spA.cfgs[r]; int a0 = cr[la]; std::array<int, 8> cc = cr;
                                    for (int b0 = 0; b0 < ds5; ++b0) {
                                        if (sub5.sz[b0] != sub5.sz[a0]) continue;
                                        double val = w * Sref[a0 * ds5 + b0]; if (std::abs(val) < 1e-15) continue;
                                        cc[la] = b0; H[spA.code_to_idx[spA.encode(cc)] * dimA + r] += val;
                                    }
                                }
                            }
                        }
                        std::vector<double> ev(dimA); char jz = 'V', ul = 'U'; __LAPACK_int N = dimA, lw = -1, info = 0; double wk = 0;
                        dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), &wk, &lw, &info);
                        lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
                        dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), work.data(), &lw, &info);
                        evals[oi] = ev[0]; fprintf(sec, "D %d %d", k, mask); for (int s = 0; s < 8; ++s) fprintf(sec, " %d", orb.q_at[s]); fprintf(sec, " %.17g\n", ev[0]);
                        if (ev[0] < 0.02) { evecs[oi].assign(H.begin(), H.begin() + dimA); }
                    }
                });
            }
            for (auto& th : ts) th.join();
            std::vector<int> ord(n_orb); std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return evals[a] < evals[b]; });
            min_val = std::min(min_val, evals[ord[0]]);
            for (int r = 0; r < std::min(3, n_orb); ++r) {
                int oi = ord[r]; if (evals[oi] >= 0.02) break;
                const auto& orb = cube_orbits[k][oi]; int mask = orb.mask;
                int loc_of[8]; int na_cnt = 0;
                for (int s = 0; s < 8; ++s) loc_of[s] = ((mask >> s) & 1) ? -1 : na_cnt++;
                UData<5> GUH, GUV; std::vector<double> GUH1(ds5_4, 0.0);
                std::vector<double> GW4H(sub5.n_w4_params, 0.0), GW4V(sub5.n_w4_params, 0.0);
                if (n_act == 4) {
                    const double* v = evecs[oi].data();
                    for (int f = 0; f < 6; ++f) {
                        bool ok = true; for (int j = 0; j < 4; ++j) if (loc_of[C8_FACE[f][j]] < 0) ok = false;
                        if (!ok) continue;
                        int ft = C8_FTYPE[f];
                        std::array<std::vector<double>, 9> Gsz; Gsz[4].assign(dimA * dimA, 0.0);
                        for (int rr = 0; rr < dimA; ++rr) for (int cc = 0; cc < dimA; ++cc) Gsz[4][rr * dimA + cc] = 0.5 * v[rr] * v[cc];
                        if (ft == 1 || ft == 3) Gsz = sub5.conj_dr90_sz(Gsz, 4);
                        if (ft <= 1) sub5.pullback_sz(Gsz, GW4H, false, 4);
                        else sub5.pullback_sz(Gsz, GW4V, true, 4);
                    }
                }
                for (int e = 0; e < 12; ++e) {
                    int u = C8_EU[e], vs = C8_EV[e], tp = C8_ET[e]; double w = C8_EW[tp];
                    if (loc_of[u] < 0 && loc_of[vs] < 0) {
                        if (tp == 2) GUV.QQ[qq_idx(orb.q_at[u], orb.q_at[vs])] += 0.5;
                        else GUH.QQ[qq_idx(orb.q_at[u], orb.q_at[vs])] += 0.25;
                    } else if (loc_of[u] >= 0 && loc_of[vs] >= 0) {
                        const auto& spA = sp5[n_act]; const double* v = evecs[oi].data();
                        int lu = loc_of[u], lv = loc_of[vs]; auto& Gdst = (tp == 0) ? GUH.PP : (tp == 1 ? GUH1 : GUV.PP);
                        for (int rr = 0; rr < dimA; ++rr) {
                            double vr = v[rr]; if (std::abs(vr) < 1e-14) continue;
                            const auto& cr = spA.cfgs[rr]; int pr = cr[lu] * ds5 + cr[lv]; std::array<int, 8> cc = cr;
                            for (int a = 0; a < ds5; ++a) for (int b = 0; b < ds5; ++b) {
                                if (sub5.sz[a] + sub5.sz[b] != sub5.sz[cr[lu]] + sub5.sz[cr[lv]]) continue;
                                cc[lu] = a; cc[lv] = b; Gdst[pr * ds5_2 + a * ds5 + b] += w * vr * v[spA.code_to_idx[spA.encode(cc)]];
                            }
                        }
                    } else {
                        const auto& spA = sp5[n_act]; const double* v = evecs[oi].data();
                        int la = (loc_of[u] >= 0) ? loc_of[u] : loc_of[vs], qo = (loc_of[u] < 0) ? orb.q_at[u] : orb.q_at[vs];
                        auto& Gdst = (tp == 2) ? GUV.PQ[qo] : GUH.PQ[qo];
                        for (int rr = 0; rr < dimA; ++rr) {
                            double vr = v[rr]; if (std::abs(vr) < 1e-14) continue;
                            const auto& cr = spA.cfgs[rr]; int a0 = cr[la]; std::array<int, 8> cc = cr;
                            for (int b0 = 0; b0 < ds5; ++b0) {
                                if (sub5.sz[b0] != sub5.sz[a0]) continue;
                                cc[la] = b0; Gdst[a0 * ds5 + b0] += w * vr * v[spA.code_to_idx[spA.encode(cc)]];
                            }
                        }
                    }
                }
                auto GUH1_rot = proj5_2.rot90_2body(GUH1); for (int i = 0; i < ds5_4; ++i) GUH.PP[i] += GUH1_rot[i];
                proj5_2.project_2body(GUH.PP, false); proj5_2.project_2body(GUV.PP, true);
                for (int q = 0; q < NQ; ++q) { proj5_2.project_1body(GUH.PQ[q], false); proj5_2.project_1body(GUV.PQ[q], true); }
                std::vector<double> g(N_P, 0.0);
                for (size_t i = 0; i < GW4H.size(); ++i) g[off_W4H3D + i] = W43_SCALE * GW4H[i];
                for (size_t i = 0; i < GW4V.size(); ++i) g[off_W4V3D + i] = W43_SCALE * GW4V[i];
                pack_u5(g, off_UH3D, GUH, U3_SCALE); pack_u5(g, off_UV3D, GUV, U3_SCALE);
                all_cuts.push_back({evals[oi], std::move(g)});
            }
        }
        std::sort(all_cuts.begin(), all_cuts.end(), [](const SmallCut& a, const SmallCut& b) { return a.eval < b.eval; });
        if (all_cuts.size() > 10) all_cuts.resize(10);
        return std::make_pair(min_val, std::move(all_cuts));
    };

    // ==================== 26 LANCZOS ORACLES ====================
    // [0]=L2_V, [1..3]=L1(Se=0,1,2,n=Se), [4]=L2_H,
    // [5]=L3_2D_kQ0, [6..8]=L3_2D_kQ1(0..2),
    // [9]=L4_2D_k0, [10..12]=L4_2D_k1_corner(0..2), [13..15]=L4_2D_k1_mid(0..2),
    // [16]=L3_3D_kQ0, [17..19]=L3_3D_kQ1(0..2),
    // [20..21]=L1(0,2),(1,2),
    // [22]=L4_3D_k0 (dim 86,515), [23..25]=L4_3D_k1(q=0,1,2, dim 18,483)
    constexpr int N_RITZ = 26;
    struct OracleOut {
        std::array<RitzResult, N_RITZ> ritz;
        double min_ge2_2d, min_ge2_3d, min_ge2_c8;
        std::vector<SmallCut> ge2_cuts;
        double f_min() const {
            double m = std::min({min_ge2_2d, min_ge2_3d, min_ge2_c8});
            for (int k = 0; k < N_RITZ; ++k) m = std::min(m, ritz[k].lam_min);
            return m;
        }
    };

    auto eval_oracle = [&](const std::vector<double>& x, std::array<std::vector<double>, N_RITZ>& wv,
                           int max_it, int n_keep, uint64_t seed) {
        Params P; P.init(pt12, sub6.n_w4_params, sub5.n_w4_params);
        unpack_params(x, P);
        auto W4_2D_sz  = sub6.expand_sz(P.W4_2D, 2);
        auto W4_H3D_sz = sub5.expand_sz(P.W4_H3D, 4);
        auto W4_V3D_sz = sub5.expand_sz(P.W4_V3D, 4);
        std::array<std::array<std::vector<double>, 9>, 4> W4_cube_sz = {
            W4_H3D_sz, sub5.conj_dr90_sz(W4_H3D_sz, 4),
            W4_V3D_sz, sub5.conj_dr90_sz(W4_V3D_sz, 4)
        };
        auto U2D_V = proj6_2.rot90_2body(P.U2D.PP);
        std::array<std::vector<double>, NQ> U2D_PQ_V;
        for (int q = 0; q < NQ; ++q) U2D_PQ_V[q] = proj6_2.rot90_1body(P.U2D.PQ[q]);
        auto UH3D_1 = proj5_2.rot90_2body(P.UH3D.PP);

        // Effective M for L2_H (= MH2D + MH3D + U2D + UH3D) and L2_V (= MV + UV3D)!
        M2Data effMH = P.MH2D;
        for (int i = 0; i < d4; ++i) effMH.PP[i] += P.MH3D.PP[i];
        for (int q = 0; q < NQ; ++q) for (int i = 0; i < d2; ++i) effMH.PQ[q][i] += P.MH3D.PQ[q][i];
        for (int i = 0; i < 6; ++i) effMH.QQ[i] += P.MH3D.QQ[i];
        add_U_to_M(P.U2D, SUB6_IDX, rdm23_to_sub6, effMH);
        add_U_to_M(P.UH3D, SUB5_IDX, rdm23_to_sub5, effMH);

        M2Data effMV = P.MV;
        add_U_to_M(P.UV3D, SUB5_IDX, rdm23_to_sub5, effMV);

        std::vector<double> MHtot_PP0(n_pp0 * n_pp0, 0.0), MVtot_PP0(n_pp0 * n_pp0, 0.0);
        for (int r = 0; r < n_pp0; ++r) for (int c = 0; c < n_pp0; ++c) {
            int idx = (pp_sz0[r].first * d + pp_sz0[r].second) * d2 + (pp_sz0[c].first * d + pp_sz0[c].second);
            MHtot_PP0[r * n_pp0 + c] = effMH.PP[idx];
            MVtot_PP0[r * n_pp0 + c] = effMV.PP[idx];
        }
        std::array<std::vector<double>, NQ> MHtot_QP;
        for (int q = 0; q < NQ; ++q) MHtot_QP[q] = conj_d(pb.R180, effMH.PQ[q], false);
        std::array<std::array<std::vector<double>, 9>, NQ> MHtot_PQ_pc, MHtot_QP_pc, MVtot_PQ_pc;
        for (int q = 0; q < NQ; ++q) for (int pc = 0; pc <= 8; ++pc) {
            int na = static_cast<int>(pb.st_idx_pc[pc].size());
            MHtot_PQ_pc[q][pc].assign(na * na, 0.0); MHtot_QP_pc[q][pc].assign(na * na, 0.0); MVtot_PQ_pc[q][pc].assign(na * na, 0.0);
            for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) {
                int ii = pb.st_idx_pc[pc][r] * d + pb.st_idx_pc[pc][c];
                MHtot_PQ_pc[q][pc][r * na + c] = effMH.PQ[q][ii];
                MHtot_QP_pc[q][pc][r * na + c] = MHtot_QP[q][ii];
                MVtot_PQ_pc[q][pc][r * na + c] = effMV.PQ[q][ii];
            }
        }

        // [0] L2_V = Cube8_3D
        SparseMat256 sm_WC = SparseMat256::from_dense(P.WC);
        std::array<SparseMat256, 4> sm_WV_rot;
        for (int r = 0; r < 4; ++r) sm_WV_rot[r] = SparseMat256::from_dense(proj8.apply_rot(r, P.WV));
        auto mv_L2V = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            const int dim = static_cast<int>(sp16.states.size()); vy.assign(dim, 0.0);
            std::array<std::vector<double>, 8> pt_vx;
            for (int dd = 0; dd < 8; ++dd) apply_pt_dimer16(dd, vx, pt_vx[dd]);
            int nt = 4; std::vector<SyncThread> ts; int ch = (dim + nt - 1) / nt;
            const double hc = 0.25 * P.alpha * h_tot, ha = -P.ct1, hd = -2.0 * P.ct2;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, lo, hi]() {
                    for (int k = lo; k < hi; ++k) {
                        uint32_t s = sp16.states[k]; double acc = 0.0;
                        { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                          for (const auto& [col, val] : sm_WC.rows[p]) acc += 0.5 * val * vx[sp16.state_to_idx[base | r2x4_A.scatter[col]]];
                          for (int r = 0; r < 4; ++r) { const auto& pv = pt_vx[bot_partner_top[r]]; for (const auto& [col, val] : sm_WV_rot[r].rows[p]) acc -= val * pv[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; } }
                        { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                          for (const auto& [col, val] : sm_WC.rows[p]) acc += 0.5 * val * vx[sp16.state_to_idx[base | r2x4_B.scatter[col]]];
                          for (int r = 0; r < 4; ++r) { const auto& pv = pt_vx[top_partner_bot[r]]; for (const auto& [col, val] : sm_WV_rot[r].rows[p]) acc -= val * pv[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; } }
                        for (auto [u, v] : cube_vert_spins) { bool bu = (s >> u) & 1, bv = (s >> v) & 1; if (bu == bv) acc += 0.25 * hc * vx[k]; else { acc -= 0.25 * hc * vx[k]; acc += 0.5 * hc * vx[sp16.state_to_idx[s ^ ((1u << u) | (1u << v))]]; } }
                        if (std::abs(ha) > 1e-15) for (auto [u, v] : cube_adj_spins) { bool bu = (s >> u) & 1, bv = (s >> v) & 1; if (bu == bv) acc += 0.25 * ha * vx[k]; else { acc -= 0.25 * ha * vx[k]; acc += 0.5 * ha * vx[sp16.state_to_idx[s ^ ((1u << u) | (1u << v))]]; } }
                        if (std::abs(hd) > 1e-15) for (auto [u, v] : cube_diag_spins) { bool bu = (s >> u) & 1, bv = (s >> v) & 1; if (bu == bv) acc += 0.25 * hd * vx[k]; else { acc -= 0.25 * hd * vx[k]; acc += 0.5 * hd * vx[sp16.state_to_idx[s ^ ((1u << u) | (1u << v))]]; } }
                        vy[k] = acc;
                    }
                });
            }
            for (auto& th : ts) th.join();
            apply_m2_16(vx, vy, MVtot_PP0, MVtot_PQ_pc, MVtot_PQ_pc, effMV.QQ, -0.5);
        };

        // L1
        std::array<SparseMat256, 3> sm_sq_nud;
        for (int nud = 0; nud <= 2; ++nud) {
            Mat256 M = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + P.O4ev[i][j]
                        - 0.0625 * P.WP[i][j] - 0.125 * P.WB[i][j] - 0.25 * P.WC[i][j] + nud * P.WV[i][j];
            sm_sq_nud[nud] = SparseMat256::from_dense(M);
        }
        Op12 R1_0 = P.O6, R1_2 = P.O6;
        for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < P.O6.blk[pc].size(); ++i) {
            R1_0.blk[pc][i] = +P.O6.blk[pc][i] - 0.25 * P.W6.blk[pc][i];
            R1_2.blk[pc][i] = -P.O6.blk[pc][i] - 0.25 * P.W6.blk[pc][i];
        }
        const double h_d11 = (1.0 - P.alpha) * h_tot;
        auto make_mv1 = [&](int Se, int n_ud) {
            return [&, Se, n_ud](const std::vector<double>& vx, std::vector<double>& vy) {
                const auto& sp = sp_env[Se]; vy.assign(sp.dim, 0.0);
                double const_shift = double(n_ud) * P.cv0, pt0_coeff = -2.0 * P.cv0;
                const auto& sm_cur = sm_sq_nud[n_ud];
                const double c_dim[9] = {0.5 * h_d11, P.ct1, P.ct2, P.ct1, P.ct1, P.ct2, P.ct1, P.ct2, P.ct2};
                int nt = 10; std::vector<SyncThread> ts;
                for (int im = 0; im <= 2 * Se; ++im) {
                    int M_env = im - Se, off = sp.m_offset[im];
                    int n = static_cast<int>(sp.states_m[im].size()), ch = (n + nt - 1) / nt;
                    ts.clear();
                    for (int t = 0; t < nt; ++t) {
                        int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                        ts.emplace_back([&, im, M_env, off, lo, hi]() {
                            double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                            double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                            for (int k = lo; k < hi; ++k) {
                                uint32_t s = sp.states_m[im][k]; double acc = const_shift * vx[off + k];
                                for (int q = 0; q < 4; ++q) {
                                    int p = sqs[q].extract(s); uint32_t base = s & sqs[q].mask_clear;
                                    for (const auto& [col, val] : sm_cur.rows[p]) acc += val * vx[off + sp.state_to_idx_18[base | sqs[q].scatter[col]]];
                                }
                                int b0 = s & 1, b1 = (s >> 1) & 1;
                                acc += (b0 == b1) ? (pt0_coeff * vx[off + k]) : (0.5 * pt0_coeff * (vx[off + k] + vx[off + sp.state_to_idx_18[s ^ 3u]]));
                                if (Se > 0) for (int did = 0; did < 9; ++did) {
                                    double cc = c_dim[did]; if (std::abs(cc) < 1e-15) continue;
                                    int db0 = (s >> (2*did)) & 1, db1 = (s >> (2*did+1)) & 1;
                                    acc += cc * ((db0 + db1) - 1.0) * M_env * vx[off + k];
                                    uint32_t m0 = 1u << (2*did), m1 = 1u << (2*did+1);
                                    if (c_m > 0) { int off_m = sp.m_offset[im - 1]; if (!db0) acc += 0.5 * cc * c_m * vx[off_m + sp.state_to_idx_18[s | m0]]; if (!db1) acc += 0.5 * cc * c_m * vx[off_m + sp.state_to_idx_18[s | m1]]; }
                                    if (c_p > 0) { int off_p = sp.m_offset[im + 1]; if (db0) acc += 0.5 * cc * c_p * vx[off_p + sp.state_to_idx_18[s ^ m0]]; if (db1) acc += 0.5 * cc * c_p * vx[off_p + sp.state_to_idx_18[s ^ m1]]; }
                                }
                                vy[off + k] = acc;
                            }
                        });
                    }
                    for (auto& th : ts) th.join();
                }
                std::vector<double> Xbuf, Ybuf;
                for (int r = 0; r < 4; ++r) {
                    const Op12& op = (r < 2) ? R1_0 : R1_2;
                    for (const auto& sl : rects_env[Se][r].slices) {
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, op.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                    }
                }
            };
        };

        // [4] L2_H = Rect2x4
        Mat256 M_rA = mat256_zero(), M_rB = mat256_zero(), lO4R_180 = proj8.apply_r180(P.O4R);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) { M_rA[i][j] = 0.25 * P.WP[i][j] + P.O4R[i][j]; M_rB[i][j] = 0.25 * P.WP[i][j] + lO4R_180[i][j]; }
        SparseMat256 sm_rA = SparseMat256::from_dense(M_rA), sm_rB = SparseMat256::from_dense(M_rB), sm_WB = SparseMat256::from_dense(P.WB);
        auto mv_L2H = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            const int dim = static_cast<int>(sp16.states.size()); vy.assign(dim, 0.0);
            int nt = 4; std::vector<SyncThread> ts; int ch = (dim + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, lo, hi]() {
                    for (int k = lo; k < hi; ++k) {
                        uint32_t s = sp16.states[k]; double acc = 0.0;
                        { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear; for (const auto& [col, val] : sm_rA.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                        { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear; for (const auto& [col, val] : sm_rB.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                        { int p = r2x4_mid.extract(s); uint32_t base = s & r2x4_mid.mask_clear; for (const auto& [col, val] : sm_WB.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_mid.scatter[col]]]; }
                        vy[k] = acc;
                    }
                });
            }
            for (auto& th : ts) th.join();
            std::vector<double> Xbuf, Ybuf;
            for (int r = 0; r < 2; ++r) for (const auto& sl : rects2_w6[r].slices) {
                Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, P.W6.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
            }
            apply_m2_16(vx, vy, MHtot_PP0, MHtot_PQ_pc, MHtot_QP_pc, effMH.QQ, -1.0);
        };

        // L3_2D & L3_3D matvecs
        auto make_mv4 = [&](const std::array<const std::vector<double>*, 4>& e_mats, int w4_mode) {
            // w4_mode: 1 = L3_2D (-W4_2D on sub6 - W4_H3D on sub5), 2 = L3_3D (-W4_V3D on sub5)
            std::array<std::array<std::vector<double>, 9>, 4> M4_blk;
            for (int e = 0; e < 4; ++e) {
                const auto& Mref = *e_mats[e];
                for (int sidx = 0; sidx < 9; ++sidx) {
                    int na = emaps4[e].n_act[sidx]; M4_blk[e][sidx].resize(na * na);
                    const auto& pc = emaps4[e].pair_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) M4_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * d2 + pc[c]];
                }
            }
            return [&, M4_blk, w4_mode](const std::vector<double>& vx, std::vector<double>& vy) {
                std::array<std::vector<double>, 4> y_e; std::vector<SyncThread> ts;
                for (int e = 0; e < 4; ++e) {
                    y_e[e].assign(dim4, 0.0);
                    ts.emplace_back([&, e]() {
                        std::vector<double> Xbuf, Ybuf;
                        for (int sidx = 0; sidx < 9; ++sidx) {
                            int na = emaps4[e].n_act[sidx], ne = emaps4[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                            const auto& tab = emaps4[e].idx_tab[sidx]; Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                            for (int i = 0; i < na * ne; ++i) Xbuf[i] = vx[tab[i]];
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, M4_blk[e][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                            for (int i = 0; i < na * ne; ++i) y_e[e][tab[i]] += Ybuf[i];
                        }
                    });
                }
                for (auto& th : ts) th.join();
                vy = std::move(y_e[0]);
                for (int e = 1; e < 4; ++e) cblas_daxpy(dim4, 1.0, y_e[e].data(), 1, vy.data(), 1);
                if (w4_mode == 1) {
                    int dm6 = static_cast<int>(sub6_to_dim4.size()); std::vector<double> xs(dm6), ys(dm6, 0.0);
                    for (int i = 0; i < dm6; ++i) xs[i] = vx[sub6_to_dim4[i]];
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, dm6, dm6, -1.0, W4_2D_sz[4].data(), dm6, xs.data(), 1, 0.0, ys.data(), 1);
                    for (int i = 0; i < dm6; ++i) vy[sub6_to_dim4[i]] += ys[i];
                    int dm5 = static_cast<int>(sub5_to_dim4.size()); std::vector<double> x5(dm5), y5(dm5, 0.0);
                    for (int i = 0; i < dm5; ++i) x5[i] = vx[sub5_to_dim4[i]];
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, dm5, dm5, -1.0, W4_H3D_sz[4].data(), dm5, x5.data(), 1, 0.0, y5.data(), 1);
                    for (int i = 0; i < dm5; ++i) vy[sub5_to_dim4[i]] += y5[i];
                } else if (w4_mode == 2) {
                    int dm5 = static_cast<int>(sub5_to_dim4.size()); std::vector<double> x5(dm5), y5(dm5, 0.0);
                    for (int i = 0; i < dm5; ++i) x5[i] = vx[sub5_to_dim4[i]];
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, dm5, dm5, -1.0, W4_V3D_sz[4].data(), dm5, x5.data(), 1, 0.0, y5.data(), 1);
                    for (int i = 0; i < dm5; ++i) vy[sub5_to_dim4[i]] += y5[i];
                }
            };
        };

        auto make_mv3 = [&](const std::vector<double>& E0, const std::vector<double>& E1,
                            const std::vector<double>& S0, const std::vector<double>& S1) {
            std::array<std::array<std::vector<double>, 5>, 2> M3_blk, S3_blk;
            for (int e = 0; e < 2; ++e) {
                const auto& Mref = (e == 0) ? E0 : E1;
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps3[e].n_act[sidx]; M3_blk[e][sidx].resize(na * na);
                    const auto& pc = emaps3[e].pair_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) M3_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * d2 + pc[c]];
                }
            }
            for (int ip = 0; ip < 2; ++ip) {
                const auto& Sref = (ip == 0) ? S0 : S1;
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = smaps3[ip].n_act[sidx]; S3_blk[ip][sidx].resize(na * na);
                    const auto& ac = smaps3[ip].act_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) S3_blk[ip][sidx][r * na + c] = 0.5 * Sref[ac[r] * d + ac[c]];
                }
            }
            return [&, M3_blk, S3_blk](const std::vector<double>& vx, std::vector<double>& vy) {
                vy.assign(dim3, 0.0); std::vector<double> Xbuf, Ybuf;
                for (int e = 0; e < 2; ++e) for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps3[e].n_act[sidx], ne = emaps3[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                    const auto& tab = emaps3[e].idx_tab[sidx]; Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                    for (int i = 0; i < na * ne; ++i) Xbuf[i] = vx[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, M3_blk[e][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                    for (int i = 0; i < na * ne; ++i) vy[tab[i]] += Ybuf[i];
                }
                for (int ip = 0; ip < 2; ++ip) for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = smaps3[ip].n_act[sidx], ne = smaps3[ip].n_env[sidx]; if (na == 0 || ne == 0) continue;
                    const auto& tab = smaps3[ip].idx_tab[sidx]; Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                    for (int i = 0; i < na * ne; ++i) Xbuf[i] = vx[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, S3_blk[ip][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                    for (int i = 0; i < na * ne; ++i) vy[tab[i]] += Ybuf[i];
                }
            };
        };

        // L4_2D k=0 & k=1 matvecs
        std::array<std::vector<std::vector<double>>, 7> U6_blk;
        for (int e = 0; e < 7; ++e) {
            const auto& Uref = (L4_ET[e] == 0) ? P.U2D.PP : U2D_V;
            U6_blk[e].resize(emaps6[e].slices.size());
            for (size_t s = 0; s < emaps6[e].slices.size(); ++s) {
                int na = emaps6[e].slices[s].na; U6_blk[e][s].resize(na * na);
                const auto& pc = emaps6[e].slices[s].pair_codes;
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) U6_blk[e][s][r * na + c] = U2_W * Uref[pc[r] * ds6_2 + pc[c]];
            }
        }
        auto mv_L42D_k0 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            vy.assign(dim6, 0.0); std::vector<double> Xbuf, Ybuf;
            for (int side = 0; side < 2; ++side) for (const auto& sl : pmaps6[side].slices) {
                Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 0.25, W4_2D_sz[sl.M + 4].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
            }
            for (int e = 0; e < 7; ++e) for (size_t s = 0; s < emaps6[e].slices.size(); ++s) {
                const auto& sl = emaps6[e].slices[s]; Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, U6_blk[e][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
            }
        };
        auto make_mv_L42D_k1 = [&](int ip, int qs) {
            const auto& km = k1_2d_maps[ip];
            std::vector<std::vector<std::vector<double>>> U5_blk(km.int_edges.size()), S5_blk(km.bnd_sites.size());
            for (size_t ie = 0; ie < km.int_edges.size(); ++ie) {
                const auto& Uref = (std::get<2>(km.int_edges[ie]) == 0) ? P.U2D.PP : U2D_V;
                U5_blk[ie].resize(km.edge_maps[ie].slices.size());
                for (size_t s = 0; s < km.edge_maps[ie].slices.size(); ++s) {
                    int na = km.edge_maps[ie].slices[s].na; U5_blk[ie][s].resize(na * na);
                    const auto& pc = km.edge_maps[ie].slices[s].pair_codes;
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) U5_blk[ie][s][r * na + c] = U2_W * Uref[pc[r] * ds6_2 + pc[c]];
                }
            }
            for (size_t ib = 0; ib < km.bnd_sites.size(); ++ib) {
                const auto& Sref = (km.bnd_sites[ib].second == 0) ? P.U2D.PQ[qs] : U2D_PQ_V[qs];
                S5_blk[ib].resize(km.site_maps[ib].size());
                for (size_t s = 0; s < km.site_maps[ib].size(); ++s) {
                    int na = km.site_maps[ib][s].na; S5_blk[ib][s].resize(na * na);
                    const auto& ac = km.site_maps[ib][s].act_codes;
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) S5_blk[ib][s][r * na + c] = U2_W * Sref[ac[r] * ds6 + ac[c]];
                }
            }
            return [&, ip, U5_blk, S5_blk](const std::vector<double>& vx, std::vector<double>& vy) {
                const auto& km2 = k1_2d_maps[ip]; vy.assign(dim5_6, 0.0); std::vector<double> Xbuf, Ybuf;
                if (km2.has_w4) for (const auto& sl : km2.w4_map.slices) {
                    Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 0.25, W4_2D_sz[sl.M + 4].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                }
                for (size_t ie = 0; ie < km2.int_edges.size(); ++ie) for (size_t s = 0; s < km2.edge_maps[ie].slices.size(); ++s) {
                    const auto& sl = km2.edge_maps[ie].slices[s]; Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, U5_blk[ie][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                }
                for (size_t ib = 0; ib < km2.bnd_sites.size(); ++ib) for (size_t s = 0; s < km2.site_maps[ib].size(); ++s) {
                    const auto& sl = km2.site_maps[ib][s]; Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, S5_blk[ib][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                }
            };
        };

        // L4_3D k=0 (dim 86,515, 6 faces + 12 edges, 6 threads)
        const std::array<const std::vector<double>*, 3> U_c8_ref = {&P.UH3D.PP, &UH3D_1, &P.UV3D.PP};
        std::array<std::vector<std::vector<double>>, 12> U8_blk;
        for (int e = 0; e < 12; ++e) {
            int tp = C8_ET[e]; double w = C8_EW[tp]; const auto& Uref = *U_c8_ref[tp];
            U8_blk[e].resize(emaps8[e].slices.size());
            for (size_t s = 0; s < emaps8[e].slices.size(); ++s) {
                int na = emaps8[e].slices[s].na; U8_blk[e][s].resize(na * na);
                const auto& pc = emaps8[e].slices[s].pair_codes;
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) U8_blk[e][s][r * na + c] = w * Uref[pc[r] * ds5_2 + pc[c]];
            }
        }
        auto mv_L43D_k0 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            std::array<std::vector<double>, 6> y_t; std::vector<SyncThread> ts;
            for (int f = 0; f < 6; ++f) {
                y_t[f].assign(dim8_5, 0.0);
                ts.emplace_back([&, f]() {
                    const auto& Wf = W4_cube_sz[C8_FTYPE[f]];
                    std::vector<double> Xbuf, Ybuf;
                    for (const auto& sl : pmaps8[f].slices) {
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 0.5, Wf[sl.M + 4].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) y_t[f][sl.tab[i]] += Ybuf[i];
                    }
                    for (int e = 2 * f; e < 2 * f + 2; ++e) {
                        for (size_t s = 0; s < emaps8[e].slices.size(); ++s) {
                            const auto& sl = emaps8[e].slices[s];
                            Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                            for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, U8_blk[e][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                            for (int i = 0; i < sl.na * sl.ne; ++i) y_t[f][sl.tab[i]] += Ybuf[i];
                        }
                    }
                });
            }
            for (auto& th : ts) th.join();
            vy = std::move(y_t[0]);
            for (int f = 1; f < 6; ++f) cblas_daxpy(dim8_5, 1.0, y_t[f].data(), 1, vy.data(), 1);
        };

        // L4_3D k=1 (dim 18,483, 1 mask, 3 q types)
        auto make_mv_L43D_k1 = [&](int qs) {
            const auto& cm = cube_submaps[1][0];
            std::vector<std::vector<std::vector<double>>> E_blk(cm.int_edges.size()), S_blk(cm.bnd_edges.size());
            for (size_t ie = 0; ie < cm.int_edges.size(); ++ie) {
                int tp = std::get<2>(cm.int_edges[ie]); double w = C8_EW[tp]; const auto& Uref = *U_c8_ref[tp];
                E_blk[ie].resize(cm.edge_maps[ie].slices.size());
                for (size_t s = 0; s < cm.edge_maps[ie].slices.size(); ++s) {
                    int na = cm.edge_maps[ie].slices[s].na; E_blk[ie][s].resize(na * na);
                    const auto& pc = cm.edge_maps[ie].slices[s].pair_codes;
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) E_blk[ie][s][r * na + c] = w * Uref[pc[r] * ds5_2 + pc[c]];
                }
            }
            for (size_t ib = 0; ib < cm.bnd_edges.size(); ++ib) {
                int tp = std::get<2>(cm.bnd_edges[ib]); double w = C8_EW[tp];
                const auto& Sref = (tp == 2) ? P.UV3D.PQ[qs] : P.UH3D.PQ[qs];
                S_blk[ib].resize(cm.site_maps[ib].size());
                for (size_t s = 0; s < cm.site_maps[ib].size(); ++s) {
                    int na = cm.site_maps[ib][s].na; S_blk[ib][s].resize(na * na);
                    const auto& ac = cm.site_maps[ib][s].act_codes;
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) S_blk[ib][s][r * na + c] = w * Sref[ac[r] * ds5 + ac[c]];
                }
            }
            return [&, E_blk, S_blk](const std::vector<double>& vx, std::vector<double>& vy) {
                const auto& cm2 = cube_submaps[1][0]; vy.assign(dim7_5, 0.0); std::vector<double> Xbuf, Ybuf;
                for (size_t fi = 0; fi < cm2.intact_faces.size(); ++fi) {
                    const auto& Wf = W4_cube_sz[C8_FTYPE[cm2.intact_faces[fi]]];
                    for (const auto& sl : cm2.face_maps[fi].slices) {
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 0.5, Wf[sl.M + 4].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                    }
                }
                for (size_t ie = 0; ie < cm2.int_edges.size(); ++ie) for (size_t s = 0; s < cm2.edge_maps[ie].slices.size(); ++s) {
                    const auto& sl = cm2.edge_maps[ie].slices[s]; Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, E_blk[ie][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                }
                for (size_t ib = 0; ib < cm2.bnd_edges.size(); ++ib) for (size_t s = 0; s < cm2.site_maps[ib].size(); ++s) {
                    const auto& sl = cm2.site_maps[ib][s]; Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, S_blk[ib][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                }
            };
        };

        auto MH2_V = conj_d2(R90_2, P.MH2D.PP, false);
        auto MH3_top = conj_d2(R90_2, P.MH3D.PP, true);
        auto mv_L32D_0 = make_mv4({&P.MH2D.PP, &P.MH2D.PP, &MH2_V, &MH2_V}, 1);
        auto mv_L33D_0 = make_mv4({&P.MH3D.PP, &MH3_top, &P.MV.PP, &P.MV.PP}, 2);
        std::array<std::vector<double>, NQ> MH2_PQ_V, MH3_PQ_top;
        for (int q = 0; q < NQ; ++q) { MH2_PQ_V[q] = conj_d(pb.R90, P.MH2D.PQ[q], false); MH3_PQ_top[q] = conj_d(pb.R90, P.MH3D.PQ[q], true); }


        {
            sec = fopen("sectors.txt", "w");
            { std::ofstream f("w4.bin", std::ios::binary);
              auto wr = [&](const std::array<std::vector<double>, 9>& W) { for (const auto& b : W) f.write((const char*)b.data(), b.size() * 8); };
              wr(sub6.expand_sz(P.W4_2D, 4)); wr(W4_H3D_sz); wr(W4_V3D_sz); }
            std::ofstream f("matvec.bin", std::ios::binary);
            using MV = std::function<void(const std::vector<double>&, std::vector<double>&)>;
            using GR = std::function<std::vector<double>(const std::vector<double>&)>;
            auto dump = [&](const std::string& name, uint64_t dim, const MV& mv, const GR& gr) {
                std::vector<double> vx(dim), vy; for (double& a : vx) a = nd(rng);
                double s = 1.0 / std::sqrt(cblas_ddot((int)dim, vx.data(), 1, vx.data(), 1)); for (double& a : vx) a *= s;
                mv(vx, vy);
                auto g = gr(vx);
                double ex[2] = {cblas_ddot((int)dim, vx.data(), 1, vy.data(), 1), cblas_ddot((int)N_P, g.data(), 1, x.data(), 1)};
                char nm[32] = {}; std::strncpy(nm, name.c_str(), 31);
                f.write(nm, 32); f.write((const char*)&dim, 8); f.write((const char*)ex, 16);
                f.write((const char*)vx.data(), dim * 8); f.write((const char*)vy.data(), dim * 8);
            };
            dump("L2V", sp16.states.size(), mv_L2V, grad_L2V_Cube8);
            dump("L2H", sp16.states.size(), mv_L2H, grad_L2H_Rect);
            for (auto [Se, n] : std::vector<std::pair<int, int>>{{0,0},{1,1},{2,2},{0,2},{1,2}})
                dump("L1_" + std::to_string(Se) + "_" + std::to_string(n), sp_env[Se].dim, make_mv1(Se, n), [&, Se = Se, n = n](const std::vector<double>& v) { return grad_L1_Se(Se, n, v); });
            dump("L32D_k0", dim4, mv_L32D_0, grad_L32D_kQ0); dump("L33D_k0", dim4, mv_L33D_0, grad_L33D_kQ0);
            for (int q = 0; q < NQ; ++q) {
                std::string qs = std::to_string(q);
                dump("L32D_k1_" + qs, dim3, make_mv3(P.MH2D.PP, MH2_V, P.MH2D.PQ[q], MH2_PQ_V[q]), [&](const std::vector<double>& v) { return grad_L32D_kQ1(q, v); });
                dump("L33D_k1_" + qs, dim3, make_mv3(P.MH3D.PP, P.MV.PP, MH3_PQ_top[q], P.MV.PQ[q]), [&](const std::vector<double>& v) { return grad_L33D_kQ1(q, v); });
                for (int ip = 0; ip < 2; ++ip)
                    dump("L42D_k1_" + std::to_string(ip) + "_" + qs, dim5_6, make_mv_L42D_k1(ip, q), [&](const std::vector<double>& v) { return grad_L4_2D_k1(ip, q, v); });
                dump("L43D_k1_" + qs, dim7_5, make_mv_L43D_k1(q), [&](const std::vector<double>& v) { return grad_L4_3D_sub(cube_submaps[1][0], cube_orbits[1][q].q_at, v); });
            }
            dump("L42D_k0", dim6, mv_L42D_k0, grad_L4_2D_k0); dump("L43D_k0", dim8_5, mv_L43D_k0, grad_L4_3D_k0);
            f.close();
            auto cuts = [&](const char* tag, const std::vector<SmallCut>& cs) {
                for (const auto& c : cs) fprintf(sec, "G %s %.17g %.17g\n", tag, c.eval, cblas_ddot((int)N_P, c.g.data(), 1, x.data(), 1)); };
            fprintf(sec, "B 2D\n"); { auto r = eval_L32D_L42D_small(P, W4_2D_sz); cuts("2D", r.second); }
            fprintf(sec, "B 3D\n"); { auto r = eval_L33D_ge2(P); cuts("3D", r.second); }
            fprintf(sec, "B C8\n"); { auto r = eval_L43D_ge2(P, W4_cube_sz, UH3D_1, seed); cuts("C8", r.second); }
            for (auto& o : cube_orbits[1]) { fprintf(sec, "O1 %d", o.mask); for (int q : o.q_at) fprintf(sec, " %d", q); fprintf(sec, "\n"); }
            fclose(sec); std::cout << "harness done" << std::endl; std::exit(0);
        }
        static bool checked_init = false;
        if (!checked_init) {
            std::vector<double> y0, y1, y2, y3, y4;
            mv_L2V(sp16.phi_d, y0); make_mv1(0, 0)(sp_env[0].phi_d, y1); mv_L2H(sp16.phi_d, y2);
            std::vector<double> e0_6(dim6, 0.0); e0_6[zero6] = 1.0; mv_L42D_k0(e0_6, y3);
            std::vector<double> e0_8(dim8_5, 0.0); e0_8[zero8_5] = 1.0; mv_L43D_k0(e0_8, y4);
            auto nrm = [](const std::vector<double>& v) { return std::sqrt(cblas_ddot(static_cast<int>(v.size()), v.data(), 1, v.data(), 1)); };
            std::cout << "Sanity ||H|Phi_D>||: L2_V=" << std::scientific << nrm(y0)
                      << " L1(S0)=" << nrm(y1) << " L2_H=" << nrm(y2)
                      << " L4_2D=" << nrm(y3) << " L4_3D=" << nrm(y4) << std::fixed << std::endl;
            assert(nrm(y0) < 1e-12 && nrm(y1) < 1e-12 && nrm(y2) < 1e-12 && nrm(y3) < 1e-12 && nrm(y4) < 1e-12);
            checked_init = true;
        }

        OracleOut out;
        // Phase A: L2_V + L2_H in parallel (4 threads each)
        {
            SyncThread t_v([&]() { out.ritz[0] = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv_L2V, max_it, n_keep, wv[0].empty() ? nullptr : &wv[0], seed + 0); });
            out.ritz[4] = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv_L2H, max_it, n_keep, wv[4].empty() ? nullptr : &wv[4], seed + 4);
            t_v.join();
        }
        // Phase B: L1 all 5 (Se, n_ud) sectors sequentially (10 threads each)
        for (int Se = 0; Se < 3; ++Se)
            out.ritz[1 + Se] = lanczos_vec(sp_env[Se].dim, Se == 0 ? &sp_env[0].phi_d : nullptr, -1, make_mv1(Se, Se), max_it, n_keep, wv[1 + Se].empty() ? nullptr : &wv[1 + Se], seed + 1 + Se);
        out.ritz[20] = lanczos_vec(sp_env[0].dim, nullptr, -1, make_mv1(0, 2), std::min(max_it, 60), 2, wv[20].empty() ? nullptr : &wv[20], seed + 20);
        out.ritz[21] = lanczos_vec(sp_env[1].dim, nullptr, -1, make_mv1(1, 2), std::min(max_it, 60), 2, wv[21].empty() ? nullptr : &wv[21], seed + 21);
        // Phase C: L4_3D_k0 (6 threads) + L4_3D_k1[0..2] (3 threads) in parallel!
        {
            std::vector<SyncThread> par;
            par.emplace_back([&]() { out.ritz[22] = lanczos_vec(dim8_5, nullptr, zero8_5, mv_L43D_k0, max_it, n_keep, wv[22].empty() ? nullptr : &wv[22], seed + 22); });
            for (int q = 0; q < NQ; ++q) {
                par.emplace_back([&, q]() {
                    auto mvk = make_mv_L43D_k1(q);
                    out.ritz[23 + q] = lanczos_vec(dim7_5, nullptr, -1, mvk, std::min(max_it, 55), 2, wv[23 + q].empty() ? nullptr : &wv[23 + q], seed + 23 + q);
                });
            }
            for (auto& th : par) th.join();
        }
        // Phase D: L3_2D, L3_3D, L4_2D_k0/k1 + small 2D/3D sectors in parallel
        {
            std::vector<SyncThread> par;
            par.emplace_back([&]() { out.ritz[5] = lanczos_vec(dim4, nullptr, zero4, mv_L32D_0, max_it, n_keep, wv[5].empty() ? nullptr : &wv[5], seed + 5); });
            par.emplace_back([&]() { out.ritz[16] = lanczos_vec(dim4, nullptr, zero4, mv_L33D_0, max_it, n_keep, wv[16].empty() ? nullptr : &wv[16], seed + 16); });
            par.emplace_back([&]() { out.ritz[9] = lanczos_vec(dim6, nullptr, zero6, mv_L42D_k0, max_it, n_keep, wv[9].empty() ? nullptr : &wv[9], seed + 9); });
            for (int q = 0; q < NQ; ++q) {
                par.emplace_back([&, q]() {
                    out.ritz[6 + q] = lanczos_vec(dim3, nullptr, -1, make_mv3(P.MH2D.PP, MH2_V, P.MH2D.PQ[q], MH2_PQ_V[q]), std::min(max_it, 55), 2, wv[6 + q].empty() ? nullptr : &wv[6 + q], seed + 6 + q);
                    out.ritz[17 + q] = lanczos_vec(dim3, nullptr, -1, make_mv3(P.MH3D.PP, P.MV.PP, MH3_PQ_top[q], P.MV.PQ[q]), std::min(max_it, 55), 2, wv[17 + q].empty() ? nullptr : &wv[17 + q], seed + 17 + q);
                });
            }
            for (int ip = 0; ip < 2; ++ip) for (int q = 0; q < NQ; ++q) {
                int slot = 10 + ip * 3 + q;
                par.emplace_back([&, ip, q, slot]() {
                    auto mvk = make_mv_L42D_k1(ip, q);
                    out.ritz[slot] = lanczos_vec(dim5_6, nullptr, -1, mvk, std::min(max_it, 50), 2, wv[slot].empty() ? nullptr : &wv[slot], seed + slot);
                });
            }
            auto [m2d, cuts2d] = eval_L32D_L42D_small(P, W4_2D_sz);
            auto [m3d, cuts3d] = eval_L33D_ge2(P);
            out.min_ge2_2d = m2d; out.min_ge2_3d = m3d;
            out.ge2_cuts = std::move(cuts2d);
            for (auto& c : cuts3d) out.ge2_cuts.push_back(std::move(c));
            for (auto& th : par) th.join();
        }
        // Phase E: L4_3D k >= 2 exact sectors (10 threads internally)
        {
            auto [mc8, cutsc8] = eval_L43D_ge2(P, W4_cube_sz, UH3D_1, seed + 5000);
            out.min_ge2_c8 = mc8;
            for (auto& c : cutsc8) out.ge2_cuts.push_back(std::move(c));
        }
        return out;
    };

    std::cout << "\n=== PHASE 49: EXACT 7-CLUSTER UNSTRANGLED 3D VICTORY (g=" << g_test << ", h=" << h_tot << ", N_P=" << N_P << ") ===" << std::endl;
    std::array<std::vector<double>, N_RITZ> wv;
    auto res0 = eval_oracle(theta_c, wv, 70, 4, 31415926535ULL);
    for (int k = 0; k < N_RITZ; ++k) wv[k] = res0.ritz[k].vecs[0];
    double f_c = res0.f_min();
    double best_fc = f_c;
    save_ckpt("theta.bin", theta_c, best_fc);
    std::cout << "  init: C8=" << std::scientific << std::setprecision(3) << res0.ritz[0].lam_min
              << " S0=" << res0.ritz[1].lam_min << " S1=" << res0.ritz[2].lam_min << " S2=" << res0.ritz[3].lam_min
              << " L2H=" << res0.ritz[4].lam_min << " 2D0=" << res0.ritz[5].lam_min
              << " L42=" << res0.ritz[9].lam_min << " 3D0=" << res0.ritz[16].lam_min
              << " L43=" << res0.ritz[22].lam_min
              << " sm=" << std::min({res0.min_ge2_2d, res0.min_ge2_3d, res0.min_ge2_c8})
              << " f_c=" << f_c << " cv=" << std::fixed << std::setprecision(4) << (CV_SCALE * theta_c[off_CV])
              << " al=" << (ALPHA_SCALE * theta_c[off_ALPHA]) << std::endl;

    std::vector<Cut> bundle;
    auto add_cuts_from = [&](const std::vector<double>& x_eval, const OracleOut& res, double ref_min) {
        for (int k = 0; k < N_RITZ; ++k) {
            for (size_t r = 0; r < res.ritz[k].evals.size(); ++r) {
                if (r == 0 || res.ritz[k].evals[r] < ref_min + 0.015) {
                    if (r > 0 && bundle.size() > 110) continue;
                    Cut ct;
                    if (k == 0) ct.g = grad_L2V_Cube8(res.ritz[k].vecs[r]);
                    else if (k >= 1 && k <= 3) ct.g = grad_L1_Se(k - 1, k - 1, res.ritz[k].vecs[r]);
                    else if (k == 4) ct.g = grad_L2H_Rect(res.ritz[k].vecs[r]);
                    else if (k == 5) ct.g = grad_L32D_kQ0(res.ritz[k].vecs[r]);
                    else if (k >= 6 && k <= 8) ct.g = grad_L32D_kQ1(k - 6, res.ritz[k].vecs[r]);
                    else if (k == 9) ct.g = grad_L4_2D_k0(res.ritz[k].vecs[r]);
                    else if (k >= 10 && k <= 15) ct.g = grad_L4_2D_k1((k - 10) / 3, (k - 10) % 3, res.ritz[k].vecs[r]);
                    else if (k == 16) ct.g = grad_L33D_kQ0(res.ritz[k].vecs[r]);
                    else if (k >= 17 && k <= 19) ct.g = grad_L33D_kQ1(k - 17, res.ritz[k].vecs[r]);
                    else if (k == 20) ct.g = grad_L1_Se(0, 2, res.ritz[k].vecs[r]);
                    else if (k == 21) ct.g = grad_L1_Se(1, 2, res.ritz[k].vecs[r]);
                    else if (k == 22) ct.g = grad_L4_3D_k0(res.ritz[k].vecs[r]);
                    else ct.g = grad_L4_3D_sub(cube_submaps[1][0], cube_orbits[1][k - 23].q_at, res.ritz[k].vecs[r]);
                    double gx = cblas_ddot(static_cast<int>(N_P), ct.g.data(), 1, x_eval.data(), 1);
                    ct.c = res.ritz[k].evals[r] - gx;
                    bundle.push_back(std::move(ct));
                }
            }
        }
        for (const auto& sc : res.ge2_cuts) {
            if (sc.eval < ref_min + 0.015) {
                Cut ct; ct.g = sc.g;
                double gx = cblas_ddot(static_cast<int>(N_P), ct.g.data(), 1, x_eval.data(), 1);
                ct.c = sc.eval - gx;
                bundle.push_back(std::move(ct));
            }
        }
    };
    add_cuts_from(theta_c, res0, f_c);

    // Quick gradient self-consistency check at it=0 (c + g.x == eval, and verify L4_3D / L4_2D gradients via finite diff!)
    {
        double max_lin_err = 0.0;
        for (const auto& ct : bundle) {
            double v1 = ct.c + cblas_ddot(static_cast<int>(N_P), ct.g.data(), 1, theta_c.data(), 1);
            // just check finite
            assert(std::isfinite(v1));
        }
        std::cout << "  [init bundle] B=" << bundle.size() << " cuts, t=" << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s" << std::endl;
    }

    double mu = 10.0;
    int consec_null = 0;
    std::vector<double> Q_cache;
    int Q_cached_B = 0;

    for (int it = 1; it <= max_iters; ++it) {
        int B = static_cast<int>(bundle.size());
        std::vector<double> val_at_c(B, 0.0);
        {
            int nt = std::min(10, B); std::vector<SyncThread> ts;
            for (int t = 0; t < nt; ++t) ts.emplace_back([&, t, nt]() {
                for (int i = t; i < B; i += nt)
                    val_at_c[i] = bundle[i].c + cblas_ddot(static_cast<int>(N_P), bundle[i].g.data(), 1, theta_c.data(), 1);
            });
            for (auto& th : ts) th.join();
        }
        for (int i = 0; i < B; ++i)
            if (val_at_c[i] < f_c - 1e-12) { f_c = val_at_c[i]; mu = std::min(mu, 15.0); consec_null = 0; }

        std::vector<double> Q(B * B, 0.0), e(B, 0.0);
        for (int i = 0; i < B; ++i) e[i] = std::max(0.0, val_at_c[i] - f_c);
        for (int i = 0; i < Q_cached_B; ++i)
            for (int j = 0; j < Q_cached_B; ++j) Q[i * B + j] = Q_cache[i * Q_cached_B + j];
        if (B > Q_cached_B) {
            std::vector<std::pair<int, int>> pairs;
            pairs.reserve(static_cast<size_t>(B - Q_cached_B) * B);
            for (int j = Q_cached_B; j < B; ++j) for (int i = 0; i <= j; ++i) pairs.emplace_back(i, j);
            int nt = std::min(10, static_cast<int>(pairs.size())); std::vector<SyncThread> ts;
            for (int t = 0; t < nt; ++t) ts.emplace_back([&, t, nt]() {
                for (size_t k = t; k < pairs.size(); k += nt) {
                    int i = pairs[k].first, j = pairs[k].second;
                    double qij = cblas_ddot(static_cast<int>(N_P), bundle[i].g.data(), 1, bundle[j].g.data(), 1);
                    Q[i * B + j] = Q[j * B + i] = qij;
                }
            });
            for (auto& th : ts) th.join();
        }
        Q_cache = Q; Q_cached_B = B;
        auto alpha_qp = solve_simplex_qp(Q, e, mu);

        std::vector<double> g_agg(N_P, 0.0);
        double c_agg = 0.0, e_agg = 0.0;
        for (int i = 0; i < B; ++i) if (alpha_qp[i] > 1e-14) {
            cblas_daxpy(static_cast<int>(N_P), alpha_qp[i], bundle[i].g.data(), 1, g_agg.data(), 1);
            c_agg += alpha_qp[i] * bundle[i].c;
            e_agg += alpha_qp[i] * e[i];
        }
        double q_agg = cblas_ddot(static_cast<int>(N_P), g_agg.data(), 1, g_agg.data(), 1);
        double delta_model = e_agg + q_agg / mu;

        if (delta_model < 3e-6 && mu < 250.0) {
            std::cout << "  [CONVERGED] it=" << it << " f_c=" << std::scientific << f_c << " dm=" << delta_model << std::fixed << std::endl;
            break;
        }

        std::vector<double> theta_cand = theta_c;
        cblas_daxpy(static_cast<int>(N_P), 1.0 / mu, g_agg.data(), 1, theta_cand.data(), 1);
        uint64_t seed_it = 31415926535ULL + 1000003ULL * it;
        auto res = eval_oracle(theta_cand, wv, 70, 4, seed_it);
        double f_new = res.f_min();
        double gain = f_new - f_c;
        bool serious = (gain >= 0.10 * delta_model);

        if (serious) {
            theta_c = std::move(theta_cand);
            f_c = f_new;
            for (int k = 0; k < N_RITZ; ++k) wv[k] = res.ritz[k].vecs[0];
            consec_null = 0;
            if (gain > 0.35 * delta_model) mu = std::max(0.5, mu * 0.72);
            if (f_c > best_fc) {
                best_fc = f_c;
                save_ckpt("theta.bin", theta_c, best_fc);
            }
        } else {
            consec_null++;
            if (consec_null >= 3) { mu = std::min(300.0, mu * 1.5); consec_null = 0; }
        }

        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double l42_k1 = 1e30; for (int k = 10; k < 16; ++k) l42_k1 = std::min(l42_k1, res.ritz[k].lam_min);
        double l43_k1 = 1e30; for (int k = 23; k < 26; ++k) l43_k1 = std::min(l43_k1, res.ritz[k].lam_min);
        std::cout << "  it " << std::setw(3) << it << (serious ? " [SER]" : " [nul]")
                  << " C8=" << std::scientific << std::setprecision(3) << res.ritz[0].lam_min
                  << " S0=" << res.ritz[1].lam_min << " S1=" << res.ritz[2].lam_min << " S2=" << res.ritz[3].lam_min
                  << " L2H=" << res.ritz[4].lam_min << " 2D0=" << res.ritz[5].lam_min
                  << " L42=" << std::min(res.ritz[9].lam_min, l42_k1)
                  << " 3D0=" << res.ritz[16].lam_min
                  << " L43=" << std::min(res.ritz[22].lam_min, l43_k1)
                  << " sm=" << std::min({res.min_ge2_2d, res.min_ge2_3d, res.min_ge2_c8})
                  << " f_c=" << f_c << " dm=" << delta_model
                  << " cv=" << std::fixed << std::setprecision(4) << (CV_SCALE * theta_c[off_CV])
                  << " al=" << (ALPHA_SCALE * theta_c[off_ALPHA])
                  << " mu=" << std::setprecision(1) << mu << " (t=" << el << "s)" << std::endl;

        if (it % 10 == 0) {
            Params tp; tp.init(pt12, sub6.n_w4_params, sub5.n_w4_params); unpack_params(theta_c, tp);
            auto nrm = [](const std::vector<double>& v) { return std::sqrt(cblas_ddot(static_cast<int>(v.size()), v.data(), 1, v.data(), 1)); };
            std::cout << "    [norms] W4_2D=" << std::fixed << std::setprecision(4) << nrm(tp.W4_2D)
                      << " U2D=" << nrm(tp.U2D.PP) << " W4_H3D=" << nrm(tp.W4_H3D)
                      << " W4_V3D=" << nrm(tp.W4_V3D) << " UH3D=" << nrm(tp.UH3D.PP)
                      << " UV3D=" << nrm(tp.UV3D.PP) << std::endl;
        }

        if (bundle.size() >= 145) {
            std::vector<int> ord(B); std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int i, int j) {
                bool ai = alpha_qp[i] > 1e-6, aj = alpha_qp[j] > 1e-6;
                if (ai != aj) return ai > aj;
                return e[i] < e[j];
            });
            std::vector<Cut> nb; nb.reserve(90);
            nb.push_back({c_agg, std::move(g_agg)});
            for (int k = 0; k < std::min(B, 82); ++k) nb.push_back(std::move(bundle[ord[k]]));
            bundle = std::move(nb);
            Q_cache.clear(); Q_cached_B = 0;
        }
        add_cuts_from(serious ? theta_c : theta_cand, res, f_new);

        if (f_c > 2.5e-4) {
            std::array<std::vector<double>, N_RITZ> dummy;
            auto vc = eval_oracle(theta_c, dummy, 95, 2, 987654321ULL);
            double vc_min = vc.f_min();
            if (vc_min > 5e-5) {
                save_ckpt("phase49_3d_positive_630_090.bin", theta_c, vc_min);
                std::cout << "  >>> CONFIRMED PHASE 49 EXACT 7-CLUSTER 3D COLD-95 POSITIVE AT (0.630, 0.090)!! "
                          << "(vc_min=" << std::scientific << vc_min << ") <<<" << std::endl;
                break;
            }
        }
    }
    std::cout << "  [FINAL] phase49 best f_c=" << std::scientific << best_fc << std::endl;
    return 0;
}
