// Problem 98 Phase 41: 3-Cluster 3D-RG with Rect2x4_3D_asym!
//   Splits vertical coupling h = (1 - beta)*h on C_2-sym Diamond11_3D + beta*h on Rect2x4_3D_asym!
//   - L1 = C_2-sym Diamond11_3D (Se = 0, 1, 2):
//          H_L1(Se) = H_2D(g) + 0.5*(1-beta)*h*T_0.(T_u+T_d) + cv0_D*(P_T(u)+P_T(d)-2*P_T(0))
//                   + O4 + O6 - 0.125*W_P(sq0,1) - 0.25*W_B(sq2,3) - 0.25*W_6(r0..3)
//   - L2 = Rect2x4_3D_asym (sectors (Tu,Td) = (0,0), (1,0)~(0,1), (1,1); exact R180 x (u<->d) sym):
//          H_L2(Tu,Td) = 0.25*W_P(A,B) + W_B(mid) + W_6(r0,1) - M_H(A,B)
//                      + beta*h*(T_1.T_u + T_7.T_d) + cv0_R*(P_T(u)+P_T(d)-P_T(1)-P_T(7))
//   - L3 = SuperPlaq4x4 (2x2x1, RDM-23 + spin-split {Q0,Q1,Q>=2}):
//          H_L3 = 0.5*(M_H(0,1) + M_H(2,3) + M_V(0,2) + M_V(1,3))
// Exact zero-sum tiling on EVERY even periodic box >= (4,4,2) for ANY (beta, cv0_D, cv0_R):
//   sum_{N} H_L1 + (1/2)*sum_{N} H_L2 + (1/4)*sum_{N} H_L3 = H_3D_Koga(g, h)
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase41_rect2x4_3d_asym.cpp -o phase41_rect2x4_3d_asym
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
    std::vector<int> state_to_idx;
    explicit PopTable(int nb) : n_bits(nb), states_by_pc(nb + 1), state_to_idx(1 << nb, -1) {
        for (int s = 0; s < (1 << nb); ++s) {
            int pc = __builtin_popcount(s);
            state_to_idx[s] = static_cast<int>(states_by_pc[pc].size());
            states_by_pc[pc].push_back(s);
        }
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
    Mat256 project_su2(const Mat256& Min) const {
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
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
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

struct RectEnvSpace16 {
    int Tu, Td, n_u, n_d, n_spec, dim = 0;
    std::vector<int> m_offset, pc_m, mu_m, md_m;
    std::vector<double> phi_d;
    void init(int tu, int td, const PopTable& pt16) {
        Tu = tu; Td = td; n_u = 2 * Tu + 1; n_d = 2 * Td + 1; n_spec = n_u * n_d;
        m_offset.assign(n_spec + 1, 0);
        pc_m.resize(n_spec); mu_m.resize(n_spec); md_m.resize(n_spec);
        dim = 0;
        for (int imu = 0; imu < n_u; ++imu) {
            for (int imd = 0; imd < n_d; ++imd) {
                int im = imu * n_d + imd;
                int Mu = imu - Tu, Md = imd - Td, pc16 = 8 - (Mu + Md);
                m_offset[im] = dim; pc_m[im] = pc16; mu_m[im] = Mu; md_m[im] = Md;
                dim += static_cast<int>(pt16.states_by_pc[pc16].size());
            }
        }
        m_offset[n_spec] = dim;
        if (Tu == 0 && Td == 0) {
            phi_d.assign(dim, 0.0);
            double inv_norm = std::pow(2.0, -4.0);
            for (int k = 0; k < dim; ++k) {
                int s = pt16.states_by_pc[8][k]; bool ok = true; int sgn = 1;
                for (int a = 0; a < 8; ++a) {
                    int b0 = (s >> (2*a)) & 1, b1 = (s >> (2*a+1)) & 1;
                    if (b0 == b1) { ok = false; break; }
                    if (b0 == 0) sgn = -sgn;
                }
                if (ok) phi_d[k] = sgn * inv_norm;
            }
        }
    }
};

struct Rect6MapEnv18 {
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

struct Rect6MapEnv16 {
    struct Slice { int im, pc, na, ne; std::vector<int> tab; };
    std::vector<Slice> slices;
    void init(const RectEnvSpace16& sp, const PopTable& pt16, const PopTable& pt12, const PopTable& pt4,
              const std::array<std::pair<int, int>, 6>& rect) {
        std::array<int, 12> act_bits{}; std::array<bool, 16> used{}; used.fill(false);
        for (int d = 0; d < 6; ++d) {
            int id = rect[d].first, fl = rect[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0); act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::array<int, 4> env_bits{}; int ep = 0;
        for (int b = 0; b < 16; ++b) if (!used[b]) env_bits[ep++] = b;
        for (int im = 0; im < sp.n_spec; ++im) {
            int pc16 = sp.pc_m[im], off = sp.m_offset[im];
            for (int pc = std::max(0, pc16 - 4); pc <= std::min(12, pc16); ++pc) {
                int epc = pc16 - pc;
                Slice sl; sl.im = im; sl.pc = pc;
                sl.na = static_cast<int>(pt12.states_by_pc[pc].size());
                sl.ne = static_cast<int>(pt4.states_by_pc[epc].size());
                sl.tab.resize(sl.na * sl.ne);
                for (int a = 0; a < sl.na; ++a) {
                    int as = pt12.states_by_pc[pc][a]; uint32_t base_a = 0;
                    for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                    for (int e = 0; e < sl.ne; ++e) {
                        int es = pt4.states_by_pc[epc][e]; uint32_t s16 = base_a;
                        for (int b = 0; b < 4; ++b) if ((es >> b) & 1) s16 |= (1u << env_bits[b]);
                        sl.tab[a * sl.ne + e] = off + pt16.state_to_idx[s16];
                    }
                }
                slices.push_back(std::move(sl));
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
    std::array<int, d> sz{};
    std::array<std::vector<double>, 3> S_op;
    std::vector<double> R90, R180;
    std::array<std::vector<int>, 9> st_idx_pc;
    std::array<std::vector<double>, 9> V_pc;
    std::array<std::array<std::vector<double>, 9>, NQ> Q_pc;
    std::array<std::array<bool, 9>, NQ> Q_nonzero{};

    void init(const std::string& vpath, const PopTable& pt8, const SU2Projector8& proj8) {
        V.resize(d * 256);
        std::ifstream fin(vpath, std::ios::binary); assert(fin.good());
        fin.read(reinterpret_cast<char*>(V.data()), d * 256 * sizeof(double));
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
        double max_comp_err = 0.0;
        for (int pc = 0; pc <= 8; ++pc) {
            int n = static_cast<int>(pt8.states_by_pc[pc].size());
            std::vector<double> sum(n * n, 0.0);
            int nr = static_cast<int>(st_idx_pc[pc].size());
            if (nr > 0) cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, nr, 1.0, V_pc[pc].data(), n, V_pc[pc].data(), n, 1.0, sum.data(), n);
            for (int q = 0; q < NQ; ++q) {
                Q_pc[q][pc].assign(n * n, 0.0);
                double nrm = 0.0;
                for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) {
                    double v = Pfull[q][pt8.states_by_pc[pc][a] * 256 + pt8.states_by_pc[pc][b]];
                    Q_pc[q][pc][a * n + b] = v; sum[a * n + b] += v; nrm += v * v;
                }
                Q_nonzero[q][pc] = (nrm > 1e-12);
            }
            for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b)
                max_comp_err = std::max(max_comp_err, std::abs(sum[a * n + b] - (a == b ? 1.0 : 0.0)));
        }
        assert(max_comp_err < 1e-12);
        for (int tp = 0; tp < 3; ++tp) {
            std::vector<double> St256(256 * 256, 0.0);
            for (int sp = 0; sp < 8; ++sp) { auto m = make_spin_256(sp, tp); for (int i = 0; i < 65536; ++i) St256[i] += m[i]; }
            std::vector<double> tmp(d * 256, 0.0); S_op[tp].assign(d * d, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, 256, 256, 1.0, V.data(), 256, St256.data(), 256, 0.0, tmp.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d, d, 256, 1.0, tmp.data(), 256, V.data(), 256, 0.0, S_op[tp].data(), d);
        }
        R90.assign(d * d, 0.0); R180.assign(d * d, 0.0);
        for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) {
            double s90 = 0.0, s180 = 0.0;
            for (int x = 0; x < 256; ++x) {
                s90 += V[a * 256 + proj8.r90[x]] * V[b * 256 + x];
                s180 += V[a * 256 + proj8.r180[x]] * V[b * 256 + x];
            }
            R90[a * d + b] = s90; R180[a * d + b] = s180;
        }
    }
};

struct SU2Proj1Body {
    static constexpr int d = Plaq4Basis23::d;
    std::array<int, 3> mults{};
    std::array<std::vector<std::vector<double>>, 3> U;
    void init(const Plaq4Basis23& pb) {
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
    void project(std::vector<double>& M) const {
        std::vector<double> B(d * d);
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) B[r * d + c] = 0.5 * (M[r * d + c] + M[c * d + r]);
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
    std::vector<double> SwapR180;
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
        SwapR180.assign(d2 * d2, 0.0);
        for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j)
            for (int k = 0; k < d; ++k) for (int l = 0; l < d; ++l)
                SwapR180[(i * d + j) * d2 + (k * d + l)] = pb.R180[i * d + l] * pb.R180[j * d + k];
    }
    void project(std::vector<double>& M) const {
        std::vector<double> tmp(d2 * d2, 0.0), sw(d2 * d2, 0.0), B(d2 * d2, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, SwapR180.data(), d2, M.data(), d2, 0.0, tmp.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d2, d2, d2, 1.0, tmp.data(), d2, SwapR180.data(), d2, 0.0, sw.data(), d2);
        for (int r = 0; r < d2; ++r) for (int c = 0; c < d2; ++c)
            B[r * d2 + c] = 0.25 * (M[r * d2 + c] + M[c * d2 + r] + sw[r * d2 + c] + sw[c * d2 + r]);
        M.assign(d2 * d2, 0.0); std::vector<double> OS;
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

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    constexpr int d = Plaq4Basis23::d, d2 = Plaq4Basis23::d2, d4 = Plaq4Basis23::d4, NQ = Plaq4Basis23::NQ;
    constexpr double CVD_SCALE = 0.25, CVR_SCALE = 0.25, BETA_SCALE = 0.50;
    const double g_test = 0.630, h_tot = 0.090;

    PopTable pt16(16), pt12(12), pt8(8), pt6(6), pt4(4);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);
    std::array<EnvSpace18, 3> sp_env = {EnvSpace18(0), EnvSpace18(1), EnvSpace18(2)};
    std::array<RectEnvSpace16, 3> sp_rect;
    sp_rect[0].init(0, 0, pt16);
    sp_rect[1].init(1, 0, pt16);
    sp_rect[2].init(1, 1, pt16);
    std::cout << "Rect2x4_3D_asym dims: (0,0)=" << sp_rect[0].dim
              << " (1,0)=" << sp_rect[1].dim << " (1,1)=" << sp_rect[2].dim << std::endl;

    Plaq4Basis23 pb; pb.init("rdm23_basis.bin", pt8, proj8);
    SU2Proj1Body proj1; proj1.init(pb);
    SU2Proj2Body proj2; proj2.init(pb);

    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
    r2x4_A.init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    r2x4_B.init({{{4,0}, {5,0}, {6,0}, {7,0}}});
    r2x4_mid.init({{{4,1}, {1,0}, {2,1}, {7,0}}});

    std::array<std::array<Rect6MapEnv18, 4>, 3> rects_env;
    for (int Se = 0; Se < 3; ++Se) {
        rects_env[Se][0].init(sp_env[Se], pt12, pt6, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
        rects_env[Se][1].init(sp_env[Se], pt12, pt6, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
        rects_env[Se][2].init(sp_env[Se], pt12, pt6, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
        rects_env[Se][3].init(sp_env[Se], pt12, pt6, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);
    }
    std::array<std::array<Rect6MapEnv16, 2>, 3> rects2_w6;
    for (int sec = 0; sec < 3; ++sec) {
        rects2_w6[sec][0].init(sp_rect[sec], pt16, pt12, pt4, {{{1,0},{4,0},{5,0},{2,0},{7,0},{6,0}}});
        rects2_w6[sec][1].init(sp_rect[sec], pt16, pt12, pt4, {{{7,1},{2,1},{3,1},{4,1},{1,1},{0,1}}});
    }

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

    // Precompute r2x4_tab_pc[dpc][pcA] and pp_sz[dpc] for pc16 in 6..10 (dpc = pc16 - 6)
    struct RectPcData {
        int pc16;
        std::array<std::vector<int>, 9> tab;
        std::array<int, 9> nA{}, nB{};
        std::vector<std::pair<int, int>> pp_sz;
        int n_pp = 0;
        std::array<std::vector<int>, 9> pp_slot_of_ab;
    };
    std::array<RectPcData, 5> rpc;
    for (int dpc = 0; dpc < 5; ++dpc) {
        int pc16 = 6 + dpc, dSz = pc16 - 8;
        rpc[dpc].pc16 = pc16;
        for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b)
            if (pb.sz[a] + pb.sz[b] == dSz) rpc[dpc].pp_sz.emplace_back(a, b);
        rpc[dpc].n_pp = static_cast<int>(rpc[dpc].pp_sz.size());
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = pc16 - pcA;
            if (pcB < 0 || pcB > 8) { rpc[dpc].nA[pcA] = rpc[dpc].nB[pcA] = 0; continue; }
            int nA = static_cast<int>(pt8.states_by_pc[pcA].size());
            int nB = static_cast<int>(pt8.states_by_pc[pcB].size());
            rpc[dpc].nA[pcA] = nA; rpc[dpc].nB[pcA] = nB;
            rpc[dpc].tab[pcA].resize(nA * nB);
            for (int a = 0; a < nA; ++a) {
                uint32_t sA = pt8.states_by_pc[pcA][a];
                for (int b = 0; b < nB; ++b)
                    rpc[dpc].tab[pcA][a * nB + b] = pt16.state_to_idx[sA | (pt8.states_by_pc[pcB][b] << 8)];
            }
            int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
            rpc[dpc].pp_slot_of_ab[pcA].resize(dA * dB);
            for (int ia = 0; ia < dA; ++ia) for (int ib = 0; ib < dB; ++ib)
                for (int k = 0; k < rpc[dpc].n_pp; ++k)
                    if (rpc[dpc].pp_sz[k].first == pb.st_idx_pc[pcA][ia] && rpc[dpc].pp_sz[k].second == pb.st_idx_pc[pcB][ib])
                        rpc[dpc].pp_slot_of_ab[pcA][ia * dB + ib] = k;
        }
    }
    const auto& pp_sz0 = rpc[2].pp_sz;
    const int n_pp0 = rpc[2].n_pp;

    // Warm-start from rdm23_splitQ_3d_best.bin
    Mat256 O4 = mat256_zero(), W_P = mat256_zero(), W_B = mat256_zero();
    Op12 O6, W6; O6.init(pt12); W6.init(pt12);
    std::vector<double> M_PP(d4, 0.0);
    std::array<std::vector<double>, NQ> M_PQ; for (int q = 0; q < NQ; ++q) M_PQ[q].assign(d2, 0.0);
    std::array<double, 6> m_QQ{}; m_QQ.fill(0.0);
    double cvD_init = 0.019169, cvR_init = 0.002, beta_init = 0.04;
    {
        std::ifstream fin("rdm23_splitQ_3d_best.bin", std::ios::binary); assert(fin.good());
        double gs = 0, hs = 0;
        fin.read(reinterpret_cast<char*>(&gs), 8);
        fin.read(reinterpret_cast<char*>(&hs), 8);
        fin.read(reinterpret_cast<char*>(&cvD_init), 8);
        std::vector<double> dummyV(d * 256); fin.read(reinterpret_cast<char*>(dummyV.data()), d * 256 * 8);
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * 8);
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_P[i].data()), 256 * 8);
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_B[i].data()), 256 * 8);
        fin.read(reinterpret_cast<char*>(M_PP.data()), d4 * 8);
        for (int q = 0; q < NQ; ++q) fin.read(reinterpret_cast<char*>(M_PQ[q].data()), d2 * 8);
        fin.read(reinterpret_cast<char*>(m_QQ.data()), 6 * 8);
        for (int pc = 0; pc <= 12; ++pc) fin.read(reinterpret_cast<char*>(O6.blk[pc].data()), O6.blk[pc].size() * 8);
        for (int pc = 0; pc <= 12; ++pc) fin.read(reinterpret_cast<char*>(W6.blk[pc].data()), W6.blk[pc].size() * 8);
        std::cout << "Loaded warm-start from rdm23_splitQ_3d_best.bin (cvD=" << cvD_init
                  << ", cvR=" << cvR_init << ", beta=" << beta_init << ")" << std::endl;
    }

    std::vector<double> R90_2(d4, 0.0);
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k) for (int l = 0; l < d; ++l)
            R90_2[(i * d + j) * d2 + (k * d + l)] = pb.R90[i * d + k] * pb.R90[j * d + l];

    std::vector<int> map4(d4, -1); int dim4 = 0;
    for (int b0 = 0; b0 < d; ++b0) for (int b1 = 0; b1 < d; ++b1)
    for (int b2 = 0; b2 < d; ++b2) for (int b3 = 0; b3 < d; ++b3)
        if (pb.sz[b0] + pb.sz[b1] + pb.sz[b2] + pb.sz[b3] == 0)
            map4[(((b0 * d + b1) * d + b2) * d + b3)] = dim4++;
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

    static std::array<std::vector<int>, 9> pop8;
    for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p);

    // Parameter layout: O4, W_P, W_B, M_PP, M_PQ[3], m_QQ[6], O6, W6, x_cvD, x_cvR, x_beta
    size_t op12_sz = 0; std::array<size_t, 13> op12_off{};
    for (int pc = 0; pc <= 12; ++pc) { op12_off[pc] = op12_sz; size_t dp = pt12.states_by_pc[pc].size(); op12_sz += dp * dp; }
    const size_t off_O4 = 0, off_WP = 65536, off_WB = 131072, off_MPP = 196608;
    const size_t off_MPQ = off_MPP + d4, off_mQQ = off_MPQ + NQ * d2;
    const size_t off_O6 = off_mQQ + 6, off_W6 = off_O6 + op12_sz;
    const size_t off_CVD = off_W6 + op12_sz, off_CVR = off_CVD + 1, off_BETA = off_CVR + 1, N_P = off_BETA + 1;
    auto qq_idx = [](int a, int b) { if (a > b) std::swap(a, b); return a == 0 ? b : (a == 1 ? 2 + b : 5); };

    auto pack = [&](const Mat256& O4, const Mat256& W_P, const Mat256& W_B,
                    const std::vector<double>& M_PP, const std::array<std::vector<double>, NQ>& M_PQ,
                    const std::array<double, 6>& m_QQ, const Op12& O6, const Op12& W6,
                    double x_cvD, double x_cvR, double x_beta) {
        std::vector<double> x(N_P, 0.0);
        for (int i = 0; i < 256; ++i) {
            std::copy(O4[i].begin(), O4[i].end(), x.begin() + off_O4 + i * 256);
            std::copy(W_P[i].begin(), W_P[i].end(), x.begin() + off_WP + i * 256);
            std::copy(W_B[i].begin(), W_B[i].end(), x.begin() + off_WB + i * 256);
        }
        std::copy(M_PP.begin(), M_PP.end(), x.begin() + off_MPP);
        for (int q = 0; q < NQ; ++q) std::copy(M_PQ[q].begin(), M_PQ[q].end(), x.begin() + off_MPQ + q * d2);
        std::copy(m_QQ.begin(), m_QQ.end(), x.begin() + off_mQQ);
        for (int pc = 0; pc <= 12; ++pc) {
            std::copy(O6.blk[pc].begin(), O6.blk[pc].end(), x.begin() + off_O6 + op12_off[pc]);
            std::copy(W6.blk[pc].begin(), W6.blk[pc].end(), x.begin() + off_W6 + op12_off[pc]);
        }
        x[off_CVD] = x_cvD; x[off_CVR] = x_cvR; x[off_BETA] = x_beta;
        return x;
    };
    auto unpack = [&](const std::vector<double>& x, Mat256& O4, Mat256& W_P, Mat256& W_B,
                      std::vector<double>& M_PP, std::array<std::vector<double>, NQ>& M_PQ,
                      std::array<double, 6>& m_QQ, Op12& O6, Op12& W6,
                      double& cvD, double& cvR, double& beta) {
        for (int i = 0; i < 256; ++i) {
            std::copy(x.begin() + off_O4 + i * 256, x.begin() + off_O4 + (i+1) * 256, O4[i].begin());
            std::copy(x.begin() + off_WP + i * 256, x.begin() + off_WP + (i+1) * 256, W_P[i].begin());
            std::copy(x.begin() + off_WB + i * 256, x.begin() + off_WB + (i+1) * 256, W_B[i].begin());
        }
        M_PP.assign(x.begin() + off_MPP, x.begin() + off_MPP + d4);
        for (int q = 0; q < NQ; ++q) M_PQ[q].assign(x.begin() + off_MPQ + q * d2, x.begin() + off_MPQ + (q+1) * d2);
        std::copy(x.begin() + off_mQQ, x.begin() + off_mQQ + 6, m_QQ.begin());
        for (int pc = 0; pc <= 12; ++pc) {
            size_t sz = O6.blk[pc].size();
            std::copy(x.begin() + off_O6 + op12_off[pc], x.begin() + off_O6 + op12_off[pc] + sz, O6.blk[pc].begin());
            std::copy(x.begin() + off_W6 + op12_off[pc], x.begin() + off_W6 + op12_off[pc] + sz, W6.blk[pc].begin());
        }
        cvD = CVD_SCALE * x[off_CVD]; cvR = CVR_SCALE * x[off_CVR]; beta = BETA_SCALE * x[off_BETA];
    };
    auto conj_d = [&](const std::vector<double>& R, const std::vector<double>& M, bool trans_R) {
        std::vector<double> t(d2, 0.0), out(d2, 0.0);
        cblas_dgemm(CblasRowMajor, trans_R ? CblasTrans : CblasNoTrans, CblasNoTrans, d, d, d, 1.0, R.data(), d, M.data(), d, 0.0, t.data(), d);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, trans_R ? CblasNoTrans : CblasTrans, d, d, d, 1.0, t.data(), d, R.data(), d, 0.0, out.data(), d);
        return out;
    };

    O4 = proj8.project_c4_traceless(O4); W_P = proj8.project_c4_sym(W_P); W_B = proj8.project_c2_sym(W_B);
    proj12.project_su2(O6); proj12.project_su2(W6);
    std::vector<double> theta_c = pack(O4, W_P, W_B, M_PP, M_PQ, m_QQ, O6, W6,
                                       cvD_init / CVD_SCALE, cvR_init / CVR_SCALE, beta_init / BETA_SCALE);

    // Gradient builders
    auto grad_L1_Se = [&](int Se, const std::vector<double>& v) {
        Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GMPP(d4, 0.0), Vbuf, Gtmp;
        std::array<std::vector<double>, NQ> GMPQ; for (int q = 0; q < NQ; ++q) GMPQ[q].assign(d2, 0.0);
        std::array<double, 6> GmQQ{}; GmQQ.fill(0.0);
        const auto& sp = sp_env[Se];
        for (int q = 0; q < 4; ++q) {
            double s_o6 = rects_env[Se][q].sign;
            for (const auto& sl : rects_env[Se][q].slices) {
                Vbuf.resize(sl.na * sl.ne); Gtmp.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 1.0, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gtmp.data(), sl.na);
                for (int i = 0; i < sl.na * sl.na; ++i) {
                    G6.blk[sl.pc][i] += s_o6 * Gtmp[i];
                    GW6.blk[sl.pc][i] -= 0.25 * Gtmp[i];
                }
            }
        }
        int nt = 10;
        std::vector<Mat256> l4(nt, mat256_zero()), lWP(nt, mat256_zero()), lWB(nt, mat256_zero());
        std::vector<double> l_pt0(nt, 0.0), l_t0e(nt, 0.0);
        for (int im = 0; im <= 2 * Se; ++im) {
            int M_env = im - Se, off = sp.m_offset[im];
            int n = static_cast<int>(sp.states_m[im].size()), ch = (n + nt - 1) / nt;
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, t, im, M_env, off, lo, hi]() {
                    auto& R4 = l4[t]; auto& RWP = lWP[t]; auto& RWB = lWB[t];
                    double pt0_acc = 0.0, t0e_acc = 0.0;
                    double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                    double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                    for (int k = lo; k < hi; ++k) {
                        double vk = v[off + k]; if (std::abs(vk) < 1e-16) continue;
                        uint32_t s = sp.states_m[im][k];
                        int b0 = s & 1, b1 = (s >> 1) & 1;
                        if (b0 == b1) pt0_acc += vk * vk;
                        else pt0_acc += 0.5 * vk * (vk + v[off + sp.state_to_idx_18[s ^ 3u]]);
                        if (Se > 0) {
                            double t0z = (b0 + b1) - 1.0, loc = t0z * M_env * vk;
                            if (c_m > 0) {
                                int off_m = sp.m_offset[im - 1];
                                if (!b0) loc += 0.5 * c_m * v[off_m + sp.state_to_idx_18[s | 1u]];
                                if (!b1) loc += 0.5 * c_m * v[off_m + sp.state_to_idx_18[s | 2u]];
                            }
                            if (c_p > 0) {
                                int off_p = sp.m_offset[im + 1];
                                if (b0) loc += 0.5 * c_p * v[off_p + sp.state_to_idx_18[s ^ 1u]];
                                if (b1) loc += 0.5 * c_p * v[off_p + sp.state_to_idx_18[s ^ 2u]];
                            }
                            t0e_acc += vk * loc;
                        }
                        for (int q = 0; q < 4; ++q) {
                            int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                            uint32_t base = s & sqs[q].mask_clear;
                            for (int p2 : pop8[pc]) {
                                double val = vk * v[off + sp.state_to_idx_18[base | sqs[q].scatter[p2]]];
                                R4[p][p2] += val;
                                if (q == 0 || q == 1) RWP[p][p2] -= 0.125 * val;
                                else if (q == 2 || q == 3) RWB[p][p2] -= 0.25 * val;
                            }
                        }
                    }
                    l_pt0[t] += pt0_acc; l_t0e[t] += t0e_acc;
                });
            }
            for (auto& th : ts) th.join();
        }
        double pt0_tot = 0.0, t0e_tot = 0.0;
        for (int t = 0; t < nt; ++t) {
            pt0_tot += l_pt0[t]; t0e_tot += l_t0e[t];
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                G4[i][j] += l4[t][i][j]; GWP[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
            }
        }
        double g_xcvD = CVD_SCALE * ((Se == 0 ? 0.0 : (Se == 1 ? 1.0 : 2.0)) - 2.0 * pt0_tot);
        double g_xbeta = -BETA_SCALE * 0.5 * h_tot * t0e_tot;
        G4 = proj8.project_c4_traceless(G4); GWP = proj8.project_c4_sym(GWP); GWB = proj8.project_c2_sym(GWB);
        proj12.project_su2(G6); proj12.project_su2(GW6);
        return pack(G4, GWP, GWB, GMPP, GMPQ, GmQQ, G6, GW6, g_xcvD, 0.0, g_xbeta);
    };

    auto grad_L2_sec = [&](int sec, const std::vector<double>& v) {
        Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GMPP(d4, 0.0), Vbuf;
        std::array<std::vector<double>, NQ> GMPQ, GMQP;
        for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GMQP[q].assign(d2, 0.0); }
        std::array<double, 6> GmQQ{}; GmQQ.fill(0.0);
        const auto& sp = sp_rect[sec];
        for (int q = 0; q < 2; ++q) for (const auto& sl : rects2_w6[sec][q].slices) {
            Vbuf.resize(sl.na * sl.ne);
            for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 1.0, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, GW6.blk[sl.pc].data(), sl.na);
        }
        int nt = 8;
        std::vector<Mat256> lWP(nt, mat256_zero()), lWB(nt, mat256_zero());
        std::vector<double> l_pt17(nt, 0.0), l_t17e(nt, 0.0);
        const double sqrt2 = std::sqrt(2.0);
        for (int im = 0; im < sp.n_spec; ++im) {
            int pc16 = sp.pc_m[im], off = sp.m_offset[im], Mu = sp.mu_m[im], Md = sp.md_m[im];
            int imu = Mu + sp.Tu, imd = Md + sp.Td;
            const auto& st_vec = pt16.states_by_pc[pc16];
            int n = static_cast<int>(st_vec.size()), ch = (n + nt - 1) / nt;
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, t, im, off, Mu, Md, imu, imd, lo, hi]() {
                    auto& RWP = lWP[t]; auto& RWB = lWB[t];
                    double pt_acc = 0.0, te_acc = 0.0;
                    for (int k = lo; k < hi; ++k) {
                        double vk = v[off + k]; if (std::abs(vk) < 1e-16) continue;
                        uint32_t s = static_cast<uint32_t>(st_vec[k]);
                        // P_T(1) (bits 2,3) and P_T(7) (bits 14,15)
                        int b10 = (s >> 2) & 1, b11 = (s >> 3) & 1;
                        int b70 = (s >> 14) & 1, b71 = (s >> 15) & 1;
                        if (b10 == b11) pt_acc += vk * vk;
                        else pt_acc += 0.5 * vk * (vk + v[off + pt16.state_to_idx[s ^ (3u << 2)]]);
                        if (b70 == b71) pt_acc += vk * vk;
                        else pt_acc += 0.5 * vk * (vk + v[off + pt16.state_to_idx[s ^ (3u << 14)]]);
                        // T_1 . T_u
                        if (sp.Tu == 1) {
                            double t1z = (b10 + b11) - 1.0, loc = t1z * Mu * vk;
                            if (Mu > -1) {
                                int off_m = sp.m_offset[(imu - 1) * sp.n_d + imd];
                                if (!b10) loc += 0.5 * sqrt2 * v[off_m + pt16.state_to_idx[s | (1u << 2)]];
                                if (!b11) loc += 0.5 * sqrt2 * v[off_m + pt16.state_to_idx[s | (1u << 3)]];
                            }
                            if (Mu < 1) {
                                int off_p = sp.m_offset[(imu + 1) * sp.n_d + imd];
                                if (b10) loc += 0.5 * sqrt2 * v[off_p + pt16.state_to_idx[s ^ (1u << 2)]];
                                if (b11) loc += 0.5 * sqrt2 * v[off_p + pt16.state_to_idx[s ^ (1u << 3)]];
                            }
                            te_acc += vk * loc;
                        }
                        // T_7 . T_d
                        if (sp.Td == 1) {
                            double t7z = (b70 + b71) - 1.0, loc = t7z * Md * vk;
                            if (Md > -1) {
                                int off_m = sp.m_offset[imu * sp.n_d + (imd - 1)];
                                if (!b70) loc += 0.5 * sqrt2 * v[off_m + pt16.state_to_idx[s | (1u << 14)]];
                                if (!b71) loc += 0.5 * sqrt2 * v[off_m + pt16.state_to_idx[s | (1u << 15)]];
                            }
                            if (Md < 1) {
                                int off_p = sp.m_offset[imu * sp.n_d + (imd + 1)];
                                if (b70) loc += 0.5 * sqrt2 * v[off_p + pt16.state_to_idx[s ^ (1u << 14)]];
                                if (b71) loc += 0.5 * sqrt2 * v[off_p + pt16.state_to_idx[s ^ (1u << 15)]];
                            }
                            te_acc += vk * loc;
                        }
                        // W_P(A), W_P(B), W_B(mid)
                        { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                          for (int p2 : pop8[pc]) RWP[p][p2] += 0.25 * vk * v[off + pt16.state_to_idx[base | r2x4_A.scatter[p2]]]; }
                        { int p = r2x4_B.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                          for (int p2 : pop8[pc]) RWP[p][p2] += 0.25 * vk * v[off + pt16.state_to_idx[base | r2x4_B.scatter[p2]]]; }
                        { int p = r2x4_mid.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_mid.mask_clear;
                          for (int p2 : pop8[pc]) RWB[p][p2] += vk * v[off + pt16.state_to_idx[base | r2x4_mid.scatter[p2]]]; }
                    }
                    l_pt17[t] += pt_acc; l_t17e[t] += te_acc;
                });
            }
            for (auto& th : ts) th.join();

            // Exact -M_H gradient on slice im (pc16)
            int dpc = pc16 - 6;
            const auto& rd = rpc[dpc];
            std::vector<double> v_pp(rd.n_pp, 0.0);
            for (int pcA = 0; pcA <= 8; ++pcA) {
                int nA = rd.nA[pcA], nB = rd.nB[pcA]; if (nA == 0 || nB == 0) continue;
                int pcB = pc16 - pcA;
                int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
                std::vector<double> X(nA * nB);
                for (int i = 0; i < nA * nB; ++i) X[i] = v[off + rd.tab[pcA][i]];
                if (dA > 0 && dB > 0) {
                    std::vector<double> VX(dA * nB, 0.0), Xpp(dA * dB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, X.data(), nB, 0.0, VX.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nB, 1.0, VX.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, Xpp.data(), dB);
                    for (int i = 0; i < dA * dB; ++i) v_pp[rd.pp_slot_of_ab[pcA][i]] = Xpp[i];
                }
                if (dA > 0) {
                    std::vector<double> VX(dA * nB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, X.data(), nB, 0.0, VX.data(), nB);
                    for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcB]) {
                        std::vector<double> VXQ(dA * nB, 0.0), Gp(dA * dA, 0.0);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nB, 1.0, VX.data(), nB, pb.Q_pc[q][pcB].data(), nB, 0.0, VXQ.data(), nB);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dA, nB, -1.0, VXQ.data(), nB, VX.data(), nB, 0.0, Gp.data(), dA);
                        for (int a = 0; a < dA; ++a) for (int b = 0; b < dA; ++b)
                            GMPQ[q][pb.st_idx_pc[pcA][a] * d + pb.st_idx_pc[pcA][b]] += Gp[a * dA + b];
                    }
                }
                if (dB > 0) {
                    std::vector<double> XV(nA * dB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, X.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, XV.data(), dB);
                    for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcA]) {
                        std::vector<double> QXV(nA * dB, 0.0), Gp(dB * dB, 0.0);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, dB, nA, 1.0, pb.Q_pc[q][pcA].data(), nA, XV.data(), dB, 0.0, QXV.data(), dB);
                        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dB, dB, nA, -1.0, QXV.data(), dB, XV.data(), dB, 0.0, Gp.data(), dB);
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
                        GmQQ[qq_idx(qA, qB)] -= cblas_ddot(nA * nB, QX.data(), 1, QXQ.data(), 1);
                    }
                }
            }
            for (int a = 0; a < rd.n_pp; ++a) for (int b = 0; b < rd.n_pp; ++b)
                GMPP[(rd.pp_sz[a].first * d + rd.pp_sz[a].second) * d2 + (rd.pp_sz[b].first * d + rd.pp_sz[b].second)] -= v_pp[a] * v_pp[b];
        }
        double pt17_tot = 0.0, t17e_tot = 0.0;
        for (int t = 0; t < nt; ++t) {
            pt17_tot += l_pt17[t]; t17e_tot += l_t17e[t];
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                GWP[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
            }
        }
        double g_xcvR = CVR_SCALE * (static_cast<double>(sp.Tu + sp.Td) - pt17_tot);
        double g_xbeta = BETA_SCALE * h_tot * t17e_tot;
        for (int q = 0; q < NQ; ++q) {
            auto cqp = conj_d(pb.R180, GMQP[q], true);
            for (int i = 0; i < d2; ++i) GMPQ[q][i] += cqp[i];
            proj1.project(GMPQ[q]);
        }
        GWP = proj8.project_c4_sym(GWP); GWB = proj8.project_c2_sym(GWB);
        proj12.project_su2(GW6); proj2.project(GMPP);
        return pack(G4, GWP, GWB, GMPP, GMPQ, GmQQ, G6, GW6, 0.0, g_xcvR, g_xbeta);
    };

    auto grad_L3_kQ0 = [&](const std::vector<double>& v) {
        Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GMH(d4, 0.0), GMV(d4, 0.0), tmpR(d4, 0.0), Vbuf, Gblk;
        std::array<std::vector<double>, NQ> GMPQ; for (int q = 0; q < NQ; ++q) GMPQ[q].assign(d2, 0.0);
        std::array<double, 6> GmQQ{}; GmQQ.fill(0.0);
        for (int e = 0; e < 4; ++e) {
            auto& Gdst = (edge_tp[e] == 0) ? GMH : GMV;
            for (int sidx = 0; sidx < 9; ++sidx) {
                int na = emaps4[e].n_act[sidx], ne = emaps4[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps4[e].idx_tab[sidx]; const auto& pc = emaps4[e].pair_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * d2 + pc[b]] += Gblk[a * na + b];
            }
        }
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d2, d2, d2, 1.0, R90_2.data(), d2, GMV.data(), d2, 0.0, tmpR.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, tmpR.data(), d2, R90_2.data(), d2, 1.0, GMH.data(), d2);
        proj2.project(GMH);
        return pack(G4, GWP, GWB, GMH, GMPQ, GmQQ, G6, GW6, 0.0, 0.0, 0.0);
    };

    auto grad_L3_kQ1 = [&](int qs, const std::vector<double>& v) {
        Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GMH(d4, 0.0), GMV(d4, 0.0), tmpR(d4, 0.0), Vbuf, Gblk;
        std::array<std::vector<double>, NQ> GMPQ; for (int q = 0; q < NQ; ++q) GMPQ[q].assign(d2, 0.0);
        std::vector<double> GMPQ_V(d2, 0.0);
        std::array<double, 6> GmQQ{}; GmQQ.fill(0.0);
        for (int e = 0; e < 2; ++e) {
            auto& Gdst = (e == 0) ? GMH : GMV;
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
            auto& Gdst = (ip == 0) ? GMPQ[qs] : GMPQ_V;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = smaps3[ip].n_act[sidx], ne = smaps3[ip].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = smaps3[ip].idx_tab[sidx]; const auto& ac = smaps3[ip].act_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[ac[a] * d + ac[b]] += Gblk[a * na + b];
            }
        }
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d2, d2, d2, 1.0, R90_2.data(), d2, GMV.data(), d2, 0.0, tmpR.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, tmpR.data(), d2, R90_2.data(), d2, 1.0, GMH.data(), d2);
        auto gv_rot = conj_d(pb.R90, GMPQ_V, true);
        for (int i = 0; i < d2; ++i) GMPQ[qs][i] += gv_rot[i];
        proj2.project(GMH); proj1.project(GMPQ[qs]);
        return pack(G4, GWP, GWB, GMH, GMPQ, GmQQ, G6, GW6, 0.0, 0.0, 0.0);
    };

    struct SmallCut { double eval; std::vector<double> g; };
    auto eval_kQ_ge2 = [&](const std::vector<double>& lMPP, const std::array<std::vector<double>, NQ>& lMPQ,
                           const std::array<double, 6>& lmQQ) {
        std::array<std::vector<double>, NQ> MPQ_V, MQP_H, MQP_V;
        for (int q = 0; q < NQ; ++q) {
            MPQ_V[q] = conj_d(pb.R90, lMPQ[q], false);
            MQP_H[q] = conj_d(pb.R180, lMPQ[q], false);
            MQP_V[q] = conj_d(pb.R90, MQP_H[q], false);
        }
        std::vector<SmallCut> worsts; double min_ge2 = 1e30;
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = s2; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * lmQQ[qq_idx(s2, s3)];
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * lMPP[(a1 * d + b1) * d2 + (a2 * d + b2)];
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
            min_ge2 = std::min(min_ge2, ev[0]);
            if (ev[0] < 0.02) {
                Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero();
                Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
                std::vector<double> GMH(d4, 0.0);
                std::array<std::vector<double>, NQ> GMPQ, GMV1;
                for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GMV1[q].assign(d2, 0.0); }
                std::array<double, 6> GmQQ{}; GmQQ.fill(0.0);
                const double* v = &H[0];
                for (int r = 0; r < n_pp0; ++r) {
                    int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second; double vr = v[r];
                    for (int c = 0; c < n_pp0; ++c) {
                        int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second; double w = vr * v[c];
                        GMH[(a1 * d + b1) * d2 + (a2 * d + b2)] += 0.5 * w;
                        if (b1 == b2) GMV1[s2][a1 * d + a2] += 0.5 * w;
                        if (a1 == a2) GMV1[s3][b1 * d + b2] += 0.5 * w;
                    }
                }
                GmQQ[qq_idx(s2, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) { GMPQ[q] = conj_d(pb.R90, GMV1[q], true); proj1.project(GMPQ[q]); }
                proj2.project(GMH);
                worsts.push_back({ev[0], pack(G4, GWP, GWB, GMH, GMPQ, GmQQ, G6, GW6, 0.0, 0.0, 0.0)});
            }
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = s1; s2 < NQ; ++s2) {
            std::vector<double> H0(d2), H3(d2);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                H0[c * d + r] = 0.5 * (lMPQ[s1][r * d + c] + MPQ_V[s2][r * d + c]);
                H3[c * d + r] = 0.5 * (MQP_H[s2][r * d + c] + MQP_V[s1][r * d + c]);
            }
            std::vector<double> ev0(d), ev3(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            dsyev_(&jz, &ul, &N, H3.data(), &N, ev3.data(), work.data(), &lw, &info);
            double tot = ev0[0] + ev3[0]; min_ge2 = std::min(min_ge2, tot);
            if (tot < 0.02) {
                Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero();
                Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
                std::vector<double> GMH(d4, 0.0);
                std::array<std::vector<double>, NQ> GMPQ, GMV1, GQH, GQV;
                for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GMV1[q].assign(d2, 0.0); GQH[q].assign(d2, 0.0); GQV[q].assign(d2, 0.0); }
                std::array<double, 6> GmQQ{}; GmQQ.fill(0.0);
                for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                    double w0 = 0.5 * H0[r] * H0[c], w3 = 0.5 * H3[r] * H3[c];
                    GMPQ[s1][r * d + c] += w0; GMV1[s2][r * d + c] += w0;
                    GQH[s2][r * d + c] += w3;  GQV[s1][r * d + c] += w3;
                }
                for (int q = 0; q < NQ; ++q) {
                    auto t1 = conj_d(pb.R90, GMV1[q], true);
                    auto t2 = conj_d(pb.R180, GQH[q], true);
                    auto t3 = conj_d(pb.R180, conj_d(pb.R90, GQV[q], true), true);
                    for (int i = 0; i < d2; ++i) GMPQ[q][i] += t1[i] + t2[i] + t3[i];
                    proj1.project(GMPQ[q]);
                }
                worsts.push_back({tot, pack(G4, GWP, GWB, GMH, GMPQ, GmQQ, G6, GW6, 0.0, 0.0, 0.0)});
            }
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H0(d2); double shift = 0.5 * (lmQQ[qq_idx(s2, s3)] + lmQQ[qq_idx(s1, s3)]);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c)
                H0[c * d + r] = 0.5 * (lMPQ[s1][r * d + c] + MPQ_V[s2][r * d + c]) + (r == c ? shift : 0.0);
            std::vector<double> ev0(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            min_ge2 = std::min(min_ge2, ev0[0]);
            if (ev0[0] < 0.02) {
                Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero();
                Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
                std::vector<double> GMH(d4, 0.0);
                std::array<std::vector<double>, NQ> GMPQ, GMV1;
                for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GMV1[q].assign(d2, 0.0); }
                std::array<double, 6> GmQQ{}; GmQQ.fill(0.0);
                for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                    double w0 = 0.5 * H0[r] * H0[c]; GMPQ[s1][r * d + c] += w0; GMV1[s2][r * d + c] += w0;
                }
                GmQQ[qq_idx(s2, s3)] += 0.5; GmQQ[qq_idx(s1, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) {
                    auto t1 = conj_d(pb.R90, GMV1[q], true);
                    for (int i = 0; i < d2; ++i) GMPQ[q][i] += t1[i];
                    proj1.project(GMPQ[q]);
                }
                worsts.push_back({ev0[0], pack(G4, GWP, GWB, GMH, GMPQ, GmQQ, G6, GW6, 0.0, 0.0, 0.0)});
            }
        }
        for (int s0 = 0; s0 < NQ; ++s0) for (int s1 = 0; s1 < NQ; ++s1)
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            double val = 0.5 * (lmQQ[qq_idx(s0,s1)] + lmQQ[qq_idx(s2,s3)] + lmQQ[qq_idx(s0,s2)] + lmQQ[qq_idx(s1,s3)]);
            min_ge2 = std::min(min_ge2, val);
            if (val < 0.02) {
                std::vector<double> g(N_P, 0.0);
                g[off_mQQ + qq_idx(s0,s1)] += 0.5; g[off_mQQ + qq_idx(s2,s3)] += 0.5;
                g[off_mQQ + qq_idx(s0,s2)] += 0.5; g[off_mQQ + qq_idx(s1,s3)] += 0.5;
                worsts.push_back({val, std::move(g)});
            }
        }
        std::sort(worsts.begin(), worsts.end(), [](const SmallCut& a, const SmallCut& b) { return a.eval < b.eval; });
        if (worsts.size() > 6) worsts.resize(6);
        return std::make_pair(min_ge2, std::move(worsts));
    };

    // 10 Lanczos oracles:
    // [0..2]=L1(Se=0,1,2), [3..5]=L2(sec=(0,0),(1,0),(1,1)), [6]=L3_kQ0, [7..9]=L3_kQ1(0..2)
    constexpr int N_RITZ = 10;
    struct OracleOut {
        std::array<RitzResult, N_RITZ> ritz;
        double min_ge2;
        std::vector<SmallCut> ge2_cuts;
        double f_min() const {
            double m = min_ge2;
            for (int k = 0; k < N_RITZ; ++k) m = std::min(m, ritz[k].lam_min);
            return m;
        }
    };

    auto eval_oracle = [&](const std::vector<double>& x, std::array<std::vector<double>, N_RITZ>& wv,
                           int max_it, int n_keep, uint64_t seed) {
        Mat256 lO4, lWP, lWB; Op12 lO6, lW6; lO6.init(pt12); lW6.init(pt12);
        std::vector<double> lMPP; std::array<std::vector<double>, NQ> lMPQ; std::array<double, 6> lmQQ;
        double lcvD = 0.0, lcvR = 0.0, lbeta = 0.0;
        unpack(x, lO4, lWP, lWB, lMPP, lMPQ, lmQQ, lO6, lW6, lcvD, lcvR, lbeta);

        // L1 matvec (C_2-sym Diamond11_3D)
        Mat256 M_sq[4];
        for (int q = 0; q < 4; ++q)
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M_sq[q][i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + lO4[i][j];
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            M_sq[0][i][j] -= 0.125 * lWP[i][j]; M_sq[1][i][j] -= 0.125 * lWP[i][j];
            M_sq[2][i][j] -= 0.25 * lWB[i][j];  M_sq[3][i][j] -= 0.25 * lWB[i][j];
        }
        SparseMat256 sm_sq[4]; for (int q = 0; q < 4; ++q) sm_sq[q] = SparseMat256::from_dense(M_sq[q]);
        Op12 R1_0 = lO6, R1_2 = lO6;
        for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < lO6.blk[pc].size(); ++i) {
            R1_0.blk[pc][i] = +lO6.blk[pc][i] - 0.25 * lW6.blk[pc][i];
            R1_2.blk[pc][i] = -lO6.blk[pc][i] - 0.25 * lW6.blk[pc][i];
        }
        const double h_d11 = (1.0 - lbeta) * h_tot;
        auto make_mv1 = [&](int Se) {
            return [&, Se](const std::vector<double>& vx, std::vector<double>& vy) {
                const auto& sp = sp_env[Se]; vy.assign(sp.dim, 0.0);
                double const_shift = (Se == 0 ? 0.0 : (Se == 1 ? 1.0 : 2.0)) * lcvD;
                double pt0_coeff = -2.0 * lcvD;
                int nt = 10; std::vector<std::thread> ts;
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
                                uint32_t s = sp.states_m[im][k];
                                double acc = const_shift * vx[off + k];
                                for (int q = 0; q < 4; ++q) {
                                    int p = sqs[q].extract(s); uint32_t base = s & sqs[q].mask_clear;
                                    for (const auto& [col, val] : sm_sq[q].rows[p])
                                        acc += val * vx[off + sp.state_to_idx_18[base | sqs[q].scatter[col]]];
                                }
                                int b0 = s & 1, b1 = (s >> 1) & 1;
                                if (b0 == b1) acc += pt0_coeff * vx[off + k];
                                else acc += 0.5 * pt0_coeff * (vx[off + k] + vx[off + sp.state_to_idx_18[s ^ 3u]]);
                                if (Se > 0) {
                                    double t0z = (b0 + b1) - 1.0;
                                    acc += 0.5 * h_d11 * t0z * M_env * vx[off + k];
                                    if (c_m > 0) {
                                        int off_m = sp.m_offset[im - 1];
                                        if (!b0) acc += 0.25 * h_d11 * c_m * vx[off_m + sp.state_to_idx_18[s | 1u]];
                                        if (!b1) acc += 0.25 * h_d11 * c_m * vx[off_m + sp.state_to_idx_18[s | 2u]];
                                    }
                                    if (c_p > 0) {
                                        int off_p = sp.m_offset[im + 1];
                                        if (b0) acc += 0.25 * h_d11 * c_p * vx[off_p + sp.state_to_idx_18[s ^ 1u]];
                                        if (b1) acc += 0.25 * h_d11 * c_p * vx[off_p + sp.state_to_idx_18[s ^ 2u]];
                                    }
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
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0,
                                    op.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                    }
                }
            };
        };

        // L2 matvec (Rect2x4_3D_asym)
        SparseMat256 sm_WP = SparseMat256::from_dense(lWP), sm_WB = SparseMat256::from_dense(lWB);
        std::array<std::vector<double>, 5> M_PP_sz;
        for (int dpc = 0; dpc < 5; ++dpc) {
            int npp = rpc[dpc].n_pp; M_PP_sz[dpc].resize(npp * npp);
            for (int r = 0; r < npp; ++r) for (int c = 0; c < npp; ++c)
                M_PP_sz[dpc][r * npp + c] = lMPP[(rpc[dpc].pp_sz[r].first * d + rpc[dpc].pp_sz[r].second) * d2 +
                                                 (rpc[dpc].pp_sz[c].first * d + rpc[dpc].pp_sz[c].second)];
        }
        std::array<std::vector<double>, NQ> lMQP;
        for (int q = 0; q < NQ; ++q) lMQP[q] = conj_d(pb.R180, lMPQ[q], false);
        std::array<std::array<std::vector<double>, 9>, NQ> MPQ_pc, MQP_pc;
        for (int q = 0; q < NQ; ++q) for (int pc = 0; pc <= 8; ++pc) {
            int na = static_cast<int>(pb.st_idx_pc[pc].size());
            MPQ_pc[q][pc].assign(na * na, 0.0); MQP_pc[q][pc].assign(na * na, 0.0);
            for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) {
                MPQ_pc[q][pc][r * na + c] = lMPQ[q][pb.st_idx_pc[pc][r] * d + pb.st_idx_pc[pc][c]];
                MQP_pc[q][pc][r * na + c] = lMQP[q][pb.st_idx_pc[pc][r] * d + pb.st_idx_pc[pc][c]];
            }
        }
        const double h_r = lbeta * h_tot;
        const double sqrt2 = std::sqrt(2.0);
        auto make_mv2 = [&](int sec) {
            return [&, sec](const std::vector<double>& vx, std::vector<double>& vy) {
                const auto& sp = sp_rect[sec]; vy.assign(sp.dim, 0.0);
                double const_shift = static_cast<double>(sp.Tu + sp.Td) * lcvR;
                int nt = 8; std::vector<std::thread> ts;
                for (int im = 0; im < sp.n_spec; ++im) {
                    int pc16 = sp.pc_m[im], off = sp.m_offset[im], Mu = sp.mu_m[im], Md = sp.md_m[im];
                    int imu = Mu + sp.Tu, imd = Md + sp.Td;
                    const auto& st_vec = pt16.states_by_pc[pc16];
                    int n = static_cast<int>(st_vec.size()), ch = (n + nt - 1) / nt;
                    ts.clear();
                    for (int t = 0; t < nt; ++t) {
                        int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                        ts.emplace_back([&, im, off, Mu, Md, imu, imd, lo, hi]() {
                            for (int k = lo; k < hi; ++k) {
                                uint32_t s = static_cast<uint32_t>(st_vec[k]);
                                double acc = const_shift * vx[off + k];
                                { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                                  for (const auto& [col, val] : sm_WP.rows[p]) acc += 0.25 * val * vx[off + pt16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                                { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                                  for (const auto& [col, val] : sm_WP.rows[p]) acc += 0.25 * val * vx[off + pt16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                                { int p = r2x4_mid.extract(s); uint32_t base = s & r2x4_mid.mask_clear;
                                  for (const auto& [col, val] : sm_WB.rows[p]) acc += val * vx[off + pt16.state_to_idx[base | r2x4_mid.scatter[col]]]; }
                                int b10 = (s >> 2) & 1, b11 = (s >> 3) & 1;
                                int b70 = (s >> 14) & 1, b71 = (s >> 15) & 1;
                                if (b10 == b11) acc -= lcvR * vx[off + k];
                                else acc -= 0.5 * lcvR * (vx[off + k] + vx[off + pt16.state_to_idx[s ^ (3u << 2)]]);
                                if (b70 == b71) acc -= lcvR * vx[off + k];
                                else acc -= 0.5 * lcvR * (vx[off + k] + vx[off + pt16.state_to_idx[s ^ (3u << 14)]]);
                                if (sp.Tu == 1) {
                                    double t1z = (b10 + b11) - 1.0;
                                    acc += h_r * t1z * Mu * vx[off + k];
                                    if (Mu > -1) {
                                        int off_m = sp.m_offset[(imu - 1) * sp.n_d + imd];
                                        if (!b10) acc += 0.5 * h_r * sqrt2 * vx[off_m + pt16.state_to_idx[s | (1u << 2)]];
                                        if (!b11) acc += 0.5 * h_r * sqrt2 * vx[off_m + pt16.state_to_idx[s | (1u << 3)]];
                                    }
                                    if (Mu < 1) {
                                        int off_p = sp.m_offset[(imu + 1) * sp.n_d + imd];
                                        if (b10) acc += 0.5 * h_r * sqrt2 * vx[off_p + pt16.state_to_idx[s ^ (1u << 2)]];
                                        if (b11) acc += 0.5 * h_r * sqrt2 * vx[off_p + pt16.state_to_idx[s ^ (1u << 3)]];
                                    }
                                }
                                if (sp.Td == 1) {
                                    double t7z = (b70 + b71) - 1.0;
                                    acc += h_r * t7z * Md * vx[off + k];
                                    if (Md > -1) {
                                        int off_m = sp.m_offset[imu * sp.n_d + (imd - 1)];
                                        if (!b70) acc += 0.5 * h_r * sqrt2 * vx[off_m + pt16.state_to_idx[s | (1u << 14)]];
                                        if (!b71) acc += 0.5 * h_r * sqrt2 * vx[off_m + pt16.state_to_idx[s | (1u << 15)]];
                                    }
                                    if (Md < 1) {
                                        int off_p = sp.m_offset[imu * sp.n_d + (imd + 1)];
                                        if (b70) acc += 0.5 * h_r * sqrt2 * vx[off_p + pt16.state_to_idx[s ^ (1u << 14)]];
                                        if (b71) acc += 0.5 * h_r * sqrt2 * vx[off_p + pt16.state_to_idx[s ^ (1u << 15)]];
                                    }
                                }
                                vy[off + k] = acc;
                            }
                        });
                    }
                    for (auto& th : ts) th.join();

                    // Apply -M_H on slice im
                    int dpc = pc16 - 6;
                    const auto& rd = rpc[dpc];
                    std::vector<double> x_pp(rd.n_pp, 0.0), y_pp(rd.n_pp, 0.0);
                    std::array<std::vector<double>, 9> Xblk, VX_arr, XV_arr;
                    for (int pcA = 0; pcA <= 8; ++pcA) {
                        int nA = rd.nA[pcA], nB = rd.nB[pcA]; if (nA == 0 || nB == 0) continue;
                        int pcB = pc16 - pcA;
                        int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
                        Xblk[pcA].resize(nA * nB);
                        for (int i = 0; i < nA * nB; ++i) Xblk[pcA][i] = vx[off + rd.tab[pcA][i]];
                        if (dA > 0) { VX_arr[pcA].assign(dA * nB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, Xblk[pcA].data(), nB, 0.0, VX_arr[pcA].data(), nB); }
                        if (dB > 0) { XV_arr[pcA].assign(nA * dB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, Xblk[pcA].data(), nB, pb.V_pc[pcB].data(), nB, 0.0, XV_arr[pcA].data(), dB); }
                        if (dA > 0 && dB > 0) {
                            std::vector<double> Xpp(dA * dB, 0.0);
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nB, 1.0, VX_arr[pcA].data(), nB, pb.V_pc[pcB].data(), nB, 0.0, Xpp.data(), dB);
                            for (int i = 0; i < dA * dB; ++i) x_pp[rd.pp_slot_of_ab[pcA][i]] = Xpp[i];
                        }
                    }
                    if (rd.n_pp > 0)
                        cblas_dgemv(CblasRowMajor, CblasNoTrans, rd.n_pp, rd.n_pp, 1.0, M_PP_sz[dpc].data(), rd.n_pp, x_pp.data(), 1, 0.0, y_pp.data(), 1);
                    for (int pcA = 0; pcA <= 8; ++pcA) {
                        int nA = rd.nA[pcA], nB = rd.nB[pcA]; if (nA == 0 || nB == 0) continue;
                        int pcB = pc16 - pcA;
                        int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
                        std::vector<double> Yblk(nA * nB, 0.0);
                        if (dA > 0 && dB > 0) {
                            std::vector<double> Ypp(dA * dB), t(dA * nB, 0.0);
                            for (int i = 0; i < dA * dB; ++i) Ypp[i] = y_pp[rd.pp_slot_of_ab[pcA][i]];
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
                            for (int qB = 0; qB < NQ; ++qB) if (pb.Q_nonzero[qB][pcB] && std::abs(lmQQ[qq_idx(qA, qB)]) > 1e-14) any_qB = true;
                            if (!any_qB) continue;
                            std::vector<double> QX(nA * nB, 0.0);
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 1.0, pb.Q_pc[qA][pcA].data(), nA, Xblk[pcA].data(), nB, 0.0, QX.data(), nB);
                            for (int qB = 0; qB < NQ; ++qB) if (pb.Q_nonzero[qB][pcB]) {
                                double c = lmQQ[qq_idx(qA, qB)];
                                if (std::abs(c) > 1e-14)
                                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nB, c, QX.data(), nB, pb.Q_pc[qB][pcB].data(), nB, 1.0, Yblk.data(), nB);
                            }
                        }
                        for (int i = 0; i < nA * nB; ++i) vy[off + rd.tab[pcA][i]] -= Yblk[i];
                    }
                }
                std::vector<double> Xbuf, Ybuf;
                for (int r = 0; r < 2; ++r) for (const auto& sl : rects2_w6[sec][r].slices) {
                    Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, lW6.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                }
            };
        };

        // L3 matvecs
        std::vector<double> tmpR(d4, 0.0), M_PP_V(d4, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, R90_2.data(), d2, lMPP.data(), d2, 0.0, tmpR.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d2, d2, d2, 1.0, tmpR.data(), d2, R90_2.data(), d2, 0.0, M_PP_V.data(), d2);
        std::array<std::array<std::vector<double>, 9>, 4> M4_blk;
        for (int e = 0; e < 4; ++e) {
            const auto& Mref = (edge_tp[e] == 0) ? lMPP : M_PP_V;
            for (int sidx = 0; sidx < 9; ++sidx) {
                int na = emaps4[e].n_act[sidx]; M4_blk[e][sidx].resize(na * na);
                const auto& pc = emaps4[e].pair_codes[sidx];
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) M4_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * d2 + pc[c]];
            }
        }
        auto mv3_kQ0 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            std::array<std::vector<double>, 4> y_e; std::vector<std::thread> ts;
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
        };

        std::array<std::array<std::vector<double>, 5>, 2> M3_blk;
        for (int e = 0; e < 2; ++e) {
            const auto& Mref = (e == 0) ? lMPP : M_PP_V;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = emaps3[e].n_act[sidx]; M3_blk[e][sidx].resize(na * na);
                const auto& pc = emaps3[e].pair_codes[sidx];
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) M3_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * d2 + pc[c]];
            }
        }
        std::array<std::vector<double>, NQ> MPQ_V;
        for (int q = 0; q < NQ; ++q) MPQ_V[q] = conj_d(pb.R90, lMPQ[q], false);
        auto make_mv3_kQ1 = [&](int qs) {
            std::array<std::array<std::vector<double>, 5>, 2> S3_blk;
            for (int ip = 0; ip < 2; ++ip) {
                const auto& Sref = (ip == 0) ? lMPQ[qs] : MPQ_V[qs];
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = smaps3[ip].n_act[sidx]; S3_blk[ip][sidx].resize(na * na);
                    const auto& ac = smaps3[ip].act_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) S3_blk[ip][sidx][r * na + c] = 0.5 * Sref[ac[r] * d + ac[c]];
                }
            }
            return [&, S3_blk](const std::vector<double>& vx, std::vector<double>& vy) {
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

        static bool checked_init = false;
        if (!checked_init) {
            std::vector<double> y1, y2;
            make_mv1(0)(sp_env[0].phi_d, y1);
            make_mv2(0)(sp_rect[0].phi_d, y2);
            auto nrm = [](const std::vector<double>& v) { return std::sqrt(cblas_ddot(static_cast<int>(v.size()), v.data(), 1, v.data(), 1)); };
            std::cout << "Sanity ||H|Phi_D>||: L1(S0)=" << std::scientific << nrm(y1)
                      << " L2(0,0)=" << nrm(y2) << std::fixed << std::endl;
            assert(nrm(y1) < 1e-12 && nrm(y2) < 1e-12);
            checked_init = true;
        }

        OracleOut out;
        for (int Se = 0; Se < 3; ++Se)
            out.ritz[Se] = lanczos_vec(sp_env[Se].dim, Se == 0 ? &sp_env[0].phi_d : nullptr, -1, make_mv1(Se), max_it, n_keep, wv[Se].empty() ? nullptr : &wv[Se], seed + Se);
        for (int sec = 0; sec < 3; ++sec)
            out.ritz[3 + sec] = lanczos_vec(sp_rect[sec].dim, sec == 0 ? &sp_rect[0].phi_d : nullptr, -1, make_mv2(sec), max_it, n_keep, wv[3 + sec].empty() ? nullptr : &wv[3 + sec], seed + 3 + sec);
        out.ritz[6] = lanczos_vec(dim4, nullptr, zero4, mv3_kQ0, max_it, n_keep, wv[6].empty() ? nullptr : &wv[6], seed + 6);
        for (int q = 0; q < NQ; ++q)
            out.ritz[7 + q] = lanczos_vec(dim3, nullptr, -1, make_mv3_kQ1(q), std::min(max_it, 55), 2, wv[7 + q].empty() ? nullptr : &wv[7 + q], seed + 7 + q);
        auto [mge2, cuts] = eval_kQ_ge2(lMPP, lMPQ, lmQQ);
        out.min_ge2 = mge2; out.ge2_cuts = std::move(cuts);
        return out;
    };

    auto save_state = [&](const std::string& fname, const std::vector<double>& x) {
        std::ofstream fout(fname, std::ios::binary);
        fout.write(reinterpret_cast<const char*>(&g_test), 8);
        fout.write(reinterpret_cast<const char*>(&h_tot), 8);
        size_t np = x.size();
        fout.write(reinterpret_cast<const char*>(&np), sizeof(size_t));
        fout.write(reinterpret_cast<const char*>(x.data()), np * sizeof(double));
    };

    std::cout << "\n=== PHASE 41: Diamond11_3D + Rect2x4_3D_asym + SuperPlaq4x4 (g=" << g_test
              << ", h=" << h_tot << ", N_P=" << N_P << ") ===" << std::endl;
    std::array<std::vector<double>, N_RITZ> wv;
    auto res0 = eval_oracle(theta_c, wv, 70, 4, 31415926535ULL);
    for (int k = 0; k < N_RITZ; ++k) wv[k] = res0.ritz[k].vecs[0];
    double f_c = res0.f_min();
    std::cout << "  init: S0=" << std::scientific << std::setprecision(3) << res0.ritz[0].lam_min
              << " S1=" << res0.ritz[1].lam_min << " S2=" << res0.ritz[2].lam_min
              << " R00=" << res0.ritz[3].lam_min << " R10=" << res0.ritz[4].lam_min << " R11=" << res0.ritz[5].lam_min
              << " Q0=" << res0.ritz[6].lam_min << " ge2=" << res0.min_ge2
              << " f_c=" << f_c << " cvD=" << std::fixed << std::setprecision(4) << (CVD_SCALE * theta_c[off_CVD])
              << " cvR=" << (CVR_SCALE * theta_c[off_CVR]) << " bt=" << (BETA_SCALE * theta_c[off_BETA]) << std::endl;

    std::vector<Cut> bundle;
    auto add_cuts_from = [&](const std::vector<double>& x_eval, const OracleOut& res, double ref_min) {
        for (int k = 0; k < N_RITZ; ++k) {
            for (size_t r = 0; r < res.ritz[k].evals.size(); ++r) {
                if (r == 0 || res.ritz[k].evals[r] < ref_min + 0.015) {
                    if (r > 0 && bundle.size() > 95) continue;
                    Cut ct;
                    if (k < 3) ct.g = grad_L1_Se(k, res.ritz[k].vecs[r]);
                    else if (k < 6) ct.g = grad_L2_sec(k - 3, res.ritz[k].vecs[r]);
                    else if (k == 6) ct.g = grad_L3_kQ0(res.ritz[k].vecs[r]);
                    else ct.g = grad_L3_kQ1(k - 7, res.ritz[k].vecs[r]);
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

    double mu = 10.0, last_saved = f_c;
    int consec_null = 0;
    for (int it = 1; it <= 180; ++it) {
        int B = static_cast<int>(bundle.size());
        std::vector<double> val_at_c(B, 0.0);
        for (int i = 0; i < B; ++i) {
            val_at_c[i] = bundle[i].c + cblas_ddot(static_cast<int>(N_P), bundle[i].g.data(), 1, theta_c.data(), 1);
            if (val_at_c[i] < f_c - 1e-12) { f_c = val_at_c[i]; mu = std::min(mu, 15.0); consec_null = 0; }
        }
        std::vector<double> Q(B * B, 0.0), e(B, 0.0);
        for (int i = 0; i < B; ++i) {
            e[i] = std::max(0.0, val_at_c[i] - f_c);
            for (int j = i; j < B; ++j) {
                double qij = cblas_ddot(static_cast<int>(N_P), bundle[i].g.data(), 1, bundle[j].g.data(), 1);
                Q[i * B + j] = Q[j * B + i] = qij;
            }
        }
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
            if (f_c > last_saved + 1.5e-4) { save_state("rect2x4_3d_asym_best.bin", theta_c); last_saved = f_c; }
        } else {
            consec_null++;
            if (consec_null >= 3) { mu = std::min(300.0, mu * 1.5); consec_null = 0; }
        }

        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  it " << std::setw(3) << it << (serious ? " [SER]" : " [nul]")
                  << " S0=" << std::scientific << std::setprecision(3) << res.ritz[0].lam_min
                  << " S1=" << res.ritz[1].lam_min << " S2=" << res.ritz[2].lam_min
                  << " R00=" << res.ritz[3].lam_min << " R10=" << res.ritz[4].lam_min << " R11=" << res.ritz[5].lam_min
                  << " Q0=" << res.ritz[6].lam_min << " ge2=" << res.min_ge2
                  << " f_c=" << f_c << " dm=" << delta_model
                  << " cvD=" << std::fixed << std::setprecision(4) << (CVD_SCALE * theta_c[off_CVD])
                  << " cvR=" << (CVR_SCALE * theta_c[off_CVR]) << " bt=" << (BETA_SCALE * theta_c[off_BETA])
                  << " mu=" << std::setprecision(1) << mu << " (t=" << el << "s)" << std::endl;

        if (bundle.size() >= 115) {
            std::vector<int> ord(B); std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int i, int j) {
                bool ai = alpha_qp[i] > 1e-6, aj = alpha_qp[j] > 1e-6;
                if (ai != aj) return ai > aj;
                return e[i] < e[j];
            });
            std::vector<Cut> nb; nb.reserve(72);
            nb.push_back({c_agg, std::move(g_agg)});
            for (int k = 0; k < std::min(B, 66); ++k) nb.push_back(std::move(bundle[ord[k]]));
            bundle = std::move(nb);
        }
        add_cuts_from(serious ? theta_c : theta_cand, res, f_new);

        if (f_c > 2.0e-4) {
            std::array<std::vector<double>, N_RITZ> dummy;
            auto vc = eval_oracle(theta_c, dummy, 95, 2, 987654321ULL);
            double vc_min = vc.f_min();
            if (vc_min > 5e-5) {
                save_state("rect2x4_3d_asym_positive_630_090.bin", theta_c);
                std::cout << "  >>> CONFIRMED Rect2x4_3D_asym COLD-95 POSITIVE AT (0.630, 0.090)!! "
                          << "(vc_min=" << std::scientific << vc_min << ") <<<" << std::endl;
                break;
            }
        }
    }
    save_state("rect2x4_3d_asym_best.bin", theta_c);
    std::cout << "  [FINAL] phase41 best f_c=" << std::scientific << f_c << std::endl;
    return 0;
}
