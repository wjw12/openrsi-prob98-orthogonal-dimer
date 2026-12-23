// Problem 98 Phase 33A: Exact 4-Cluster 3D Hybrid Proximal Bundle SDP Solver!
//   L1 = Diamond11_3D (Se=0,1,2): 2D + (1-alpha)*h/2*T0.(Tu+Td) + cv0*(PTu+PTd-2PT0) + 0.5*c_pair*PT0*(PTu+PTd)
//        - 0.25*(W_P + W_z256) on sqs[0], -0.25*W_B on sqs[2,3], -0.5*W_6 on rects[0,2]
//   L2 = Rect2x4 (dim=12870): +0.25*W_P(A,B) + W_B(mid) + W_6(0,1) - M2_H
//   L3 = SuperPlaq4x4 (RDM-adapted D=19, dim3=39409): 0.5*sum_e M2(e) - 0.25*sum_p W_z19(p)
//   L4 = Cube8_3D (dim=12870): +0.5*(W_z256 + W_z19^full)(A,B) + alpha*h*sum T_A.T_B - c_pair*sum PT_A*PT_B
//
// Exact zero-sum identity: L1 + L2 + L3 + L4 = H_3D(g, h) IDENTICALLY on every even periodic box >= (4,4,2)!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase33a_hybrid_d11_cube8_rdm19.cpp -o phase33a_hybrid_d11_cube8_rdm19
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
    void zero() { for (int pc = 0; pc <= 12; ++pc) std::fill(blk[pc].begin(), blk[pc].end(), 0.0); }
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

struct Plaq4Basis19 {
    static constexpr int d_eff = 18, D = 19, D2 = D * D;
    std::vector<double> V;
    std::array<int, D> sz{};
    std::array<std::vector<double>, 3> S_op;
    std::vector<double> R90;
    std::array<std::vector<int>, 9> st_idx_pc;
    std::array<std::vector<double>, 9> V_pc;

    void finalize_from_V(const PopTable& pt8, const std::array<int, 256>& r90) {
        for (int pc = 0; pc <= 8; ++pc) st_idx_pc[pc].clear();
        for (int k = 0; k < d_eff; ++k) {
            int found_pc = -1;
            for (int s = 0; s < 256; ++s) {
                if (std::abs(V[k * 256 + s]) > 1e-10) {
                    int pc = __builtin_popcount(s);
                    if (found_pc < 0) found_pc = pc;
                    else assert(found_pc == pc);
                }
            }
            assert(found_pc >= 0);
            sz[k] = found_pc - 4;
            st_idx_pc[found_pc].push_back(k);
        }
        sz[d_eff] = 0;
        for (int pc = 0; pc <= 8; ++pc) {
            int nr = static_cast<int>(st_idx_pc[pc].size()), nc = static_cast<int>(pt8.states_by_pc[pc].size());
            V_pc[pc].assign(nr * nc, 0.0);
            for (int r = 0; r < nr; ++r) {
                int k = st_idx_pc[pc][r];
                for (int c = 0; c < nc; ++c) V_pc[pc][r * nc + c] = V[k * 256 + pt8.states_by_pc[pc][c]];
            }
        }
        for (int tp = 0; tp < 3; ++tp) {
            std::vector<double> St256(256 * 256, 0.0);
            for (int sp = 0; sp < 8; ++sp) {
                auto m = make_spin_256(sp, tp);
                for (int i = 0; i < 65536; ++i) St256[i] += m[i];
            }
            std::vector<double> tmp(d_eff * 256, 0.0), eig(d_eff * d_eff, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d_eff, 256, 256, 1.0, V.data(), 256, St256.data(), 256, 0.0, tmp.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d_eff, d_eff, 256, 1.0, tmp.data(), 256, V.data(), 256, 0.0, eig.data(), d_eff);
            S_op[tp].assign(D * D, 0.0);
            for (int i = 0; i < d_eff; ++i) for (int j = 0; j < d_eff; ++j) S_op[tp][i * D + j] = eig[i * d_eff + j];
        }
        R90.assign(D * D, 0.0);
        for (int a = 0; a < d_eff; ++a) for (int b = 0; b < d_eff; ++b) {
            double s = 0.0;
            for (int x = 0; x < 256; ++x) s += V[a * 256 + r90[x]] * V[b * 256 + x];
            R90[a * D + b] = s;
        }
        R90[d_eff * D + d_eff] = 1.0;
    }
};

struct SU2Proj19 {
    static constexpr int d = Plaq4Basis19::d_eff, D = Plaq4Basis19::D, D2 = D * D;
    std::array<int, 2> mults{};
    std::array<std::vector<std::vector<double>>, 2> U;
    std::vector<double> R90;
    void init(const Plaq4Basis19& pb) {
        R90 = pb.R90;
        std::vector<double> Sp(d * d, 0.0), Sm(d * d, 0.0), S2(d * d, 0.0);
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
            Sp[r * d + c] = pb.S_op[1][r * D + c]; Sm[r * d + c] = pb.S_op[2][r * D + c];
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, d, d, 1.0, Sm.data(), d, Sp.data(), d, 0.0, S2.data(), d);
        for (int r = 0; r < d; ++r) S2[r * d + r] += pb.sz[r] * (pb.sz[r] + 1.0);
        for (int S = 0; S <= 1; ++S) {
            std::vector<int> hw_idx;
            for (int r = 0; r < d; ++r) if (pb.sz[r] == S) hw_idx.push_back(r);
            int nh = static_cast<int>(hw_idx.size());
            std::vector<double> A(nh * nh);
            for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) A[b * nh + a] = S2[hw_idx[a] * d + hw_idx[b]];
            std::vector<double> w(nh); char jobz = 'V', uplo = 'U'; __LAPACK_int N = nh, lwork = -1, info = 0; double wkopt = 0;
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
            lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(d, 0.0);
                for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
                hw_vecs.push_back(std::move(v));
            }
            int mult = static_cast<int>(hw_vecs.size()); mults[S] = mult;
            if (S == 0) {
                std::vector<std::vector<double>> gs;
                std::vector<double> e0(d, 0.0); e0[0] = 1.0; gs.push_back(e0);
                for (auto v : hw_vecs) {
                    for (const auto& u : gs) { double c = cblas_ddot(d, u.data(), 1, v.data(), 1); cblas_daxpy(d, -c, u.data(), 1, v.data(), 1); }
                    double nrm = std::sqrt(cblas_ddot(d, v.data(), 1, v.data(), 1));
                    if (nrm > 1e-6) { cblas_dscal(d, 1.0 / nrm, v.data(), 1); gs.push_back(v); }
                }
                hw_vecs = std::move(gs);
            }
            U[S].resize(2 * S + 1); U[S][2 * S].assign(mult * d, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < d; ++c) U[S][2 * S][a * d + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U[S][M + S].assign(mult * d, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, d, d, 1.0 / denom, Sm.data(), d,
                                &U[S][M + 1 + S][a * d], 1, 0.0, &U[S][M + S][a * d], 1);
            }
        }
    }
    void project(std::vector<double>& W19) const {
        std::vector<double> B(d * d, 0.0);
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) B[r * d + c] = 0.5 * (W19[r * D + c] + W19[c * D + r]);
        std::vector<double> out(d * d, 0.0), tmp, OS;
        for (int S = 0; S <= 1; ++S) {
            int mult = mults[S], nM = 2 * S + 1; OS.assign(mult * mult, 0.0); tmp.resize(mult * d);
            for (int M = -S; M <= S; ++M) {
                const double* Usm = U[S][M + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, d, 1.0, Usm, d, B.data(), d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d, 1.0 / nM, tmp.data(), d, Usm, d, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int M = -S; M <= S; ++M) {
                const double* Usm = U[S][M + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, mult, 1.0, OS.data(), mult, Usm, d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, mult, 1.0, Usm, d, tmp.data(), d, 1.0, out.data(), d);
            }
        }
        double wQ = W19[d * D + d];
        W19.assign(D2, 0.0);
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) W19[r * D + c] = out[r * d + c];
        W19[d * D + d] = wQ;
        std::vector<double> cur = W19, sum = W19, t1(D2), t2(D2);
        for (int k = 1; k < 4; ++k) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, D, D, 1.0, R90.data(), D, cur.data(), D, 0.0, t1.data(), D);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, D, D, D, 1.0, t1.data(), D, R90.data(), D, 0.0, t2.data(), D);
            cur = t2;
            for (int i = 0; i < D2; ++i) sum[i] += cur[i];
        }
        for (int i = 0; i < D2; ++i) W19[i] = 0.25 * sum[i];
        for (int i = 0; i < d; ++i) W19[i * D + d] = W19[d * D + i] = W19[i] = W19[i * D] = 0.0;
    }
};

struct SU2ProjD2 {
    static constexpr int D = Plaq4Basis19::D, d_eff = Plaq4Basis19::d_eff, D2 = D * D;
    int dim; std::vector<int> idx_map;
    std::array<int, 3> mults{};
    std::array<std::vector<std::vector<double>>, 3> U;
    void init(int btype, const std::array<int, D>& sz, const std::array<std::vector<double>, 3>& S_op) {
        idx_map.clear();
        for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j)
            if (((i == d_eff ? 2 : 0) + (j == d_eff ? 1 : 0)) == btype) idx_map.push_back(i * D + j);
        dim = static_cast<int>(idx_map.size());
        std::vector<int> szt(dim);
        for (int k = 0; k < dim; ++k) szt[k] = sz[idx_map[k] / D] + sz[idx_map[k] % D];
        std::vector<double> Sp(dim * dim, 0.0), Sm(dim * dim, 0.0), S2(dim * dim, 0.0);
        for (int r = 0; r < dim; ++r) {
            int i1 = idx_map[r] / D, j1 = idx_map[r] % D;
            for (int c = 0; c < dim; ++c) {
                int i2 = idx_map[c] / D, j2 = idx_map[c] % D;
                double vp = 0.0, vm = 0.0;
                if (j1 == j2) { vp += S_op[1][i1 * D + i2]; vm += S_op[2][i1 * D + i2]; }
                if (i1 == i2) { vp += S_op[1][j1 * D + j2]; vm += S_op[2][j1 * D + j2]; }
                Sp[r * dim + c] = vp; Sm[r * dim + c] = vm;
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, dim, dim, 1.0, Sm.data(), dim, Sp.data(), dim, 0.0, S2.data(), dim);
        for (int r = 0; r < dim; ++r) S2[r * dim + r] += szt[r] * (szt[r] + 1.0);
        for (int S = 0; S <= 2; ++S) {
            std::vector<int> hw_idx;
            for (int r = 0; r < dim; ++r) if (szt[r] == S) hw_idx.push_back(r);
            int nh = static_cast<int>(hw_idx.size());
            if (nh == 0) { mults[S] = 0; continue; }
            std::vector<double> A(nh * nh);
            for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) A[b * nh + a] = S2[hw_idx[a] * dim + hw_idx[b]];
            std::vector<double> w(nh); char jobz = 'V', uplo = 'U'; __LAPACK_int N = nh, lwork = -1, info = 0; double wkopt = 0;
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
            lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(dim, 0.0);
                for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
                hw_vecs.push_back(std::move(v));
            }
            int mult = static_cast<int>(hw_vecs.size()); mults[S] = mult;
            if (mult == 0) continue;
            if (btype == 0 && S == 0) {
                std::vector<std::vector<double>> gs;
                std::vector<double> e0(dim, 0.0); e0[0] = 1.0; gs.push_back(e0);
                for (auto v : hw_vecs) {
                    for (const auto& u : gs) { double c = cblas_ddot(dim, u.data(), 1, v.data(), 1); cblas_daxpy(dim, -c, u.data(), 1, v.data(), 1); }
                    double nrm = std::sqrt(cblas_ddot(dim, v.data(), 1, v.data(), 1));
                    if (nrm > 1e-6) { cblas_dscal(dim, 1.0 / nrm, v.data(), 1); gs.push_back(v); }
                }
                hw_vecs = std::move(gs);
            }
            U[S].resize(2 * S + 1); U[S][2 * S].assign(mult * dim, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < dim; ++c) U[S][2 * S][a * dim + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U[S][M + S].assign(mult * dim, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, dim, dim, 1.0 / denom, Sm.data(), dim,
                                &U[S][M + 1 + S][a * dim], 1, 0.0, &U[S][M + S][a * dim], 1);
            }
        }
    }
    void project(std::vector<double>& MD2, bool zero_00) const {
        std::vector<double> B(dim * dim, 0.0);
        for (int r = 0; r < dim; ++r) for (int c = 0; c < dim; ++c)
            B[r * dim + c] = 0.5 * (MD2[idx_map[r] * D2 + idx_map[c]] + MD2[idx_map[c] * D2 + idx_map[r]]);
        std::vector<double> out(dim * dim, 0.0), tmp, OS;
        for (int S = 0; S <= 2; ++S) {
            int mult = mults[S]; if (mult == 0) continue;
            int nM = 2 * S + 1; OS.assign(mult * mult, 0.0); tmp.resize(mult * dim);
            for (int M = -S; M <= S; ++M) {
                const double* Usm = U[S][M + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dim, dim, 1.0, Usm, dim, B.data(), dim, 0.0, tmp.data(), dim);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, dim, 1.0 / nM, tmp.data(), dim, Usm, dim, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b)
                OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (zero_00 && S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int M = -S; M <= S; ++M) {
                const double* Usm = U[S][M + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dim, mult, 1.0, OS.data(), mult, Usm, dim, 0.0, tmp.data(), dim);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dim, dim, mult, 1.0, Usm, dim, tmp.data(), dim, 1.0, out.data(), dim);
            }
        }
        for (int r = 0; r < dim; ++r) for (int c = 0; c < dim; ++c)
            MD2[idx_map[r] * D2 + idx_map[c]] = out[r * dim + c];
    }
};

static Mat256 expand_Wz19_to_256(const std::vector<double>& W19, const Plaq4Basis19& pb) {
    constexpr int d = Plaq4Basis19::d_eff, D = Plaq4Basis19::D;
    std::vector<double> Wpp(d * d, 0.0), tmp(d * 256, 0.0), M(256 * 256, 0.0);
    double wQ = W19[d * D + d];
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) Wpp[i * d + j] = W19[i * D + j] - (i == j ? wQ : 0.0);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, 256, d, 1.0, Wpp.data(), d, pb.V.data(), 256, 0.0, tmp.data(), 256);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, d, 1.0, pb.V.data(), 256, tmp.data(), 256, 0.0, M.data(), 256);
    Mat256 out = mat256_zero();
    for (int i = 0; i < 256; ++i) {
        M[i * 256 + i] += wQ;
        for (int j = 0; j < 256; ++j) out[i][j] = M[i * 256 + j];
    }
    return out;
}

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

    constexpr int D = Plaq4Basis19::D, d_eff = Plaq4Basis19::d_eff, D2 = D * D, D4 = D2 * D2;
    constexpr double CV_SCALE = 0.25, ALPHA_SCALE = 0.50, CP_SCALE = 0.25;
    const double g_test = 0.630, h_tot = 0.090;

    PopTable pt12(12), pt8(8), pt6(6), pt4(4);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);
    Sz0Space sp16(16);
    std::array<EnvSpace18, 3> sp_env = {EnvSpace18(0), EnvSpace18(1), EnvSpace18(2)};

    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
    r2x4_A.init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    r2x4_B.init({{{4,0}, {5,0}, {6,0}, {7,0}}});
    r2x4_mid.init({{{4,1}, {1,0}, {2,1}, {7,0}}});

    // Cube8_3D vertical pairs (matching 90-degree rotated stacked plaquettes)
    const int z_pairs[4][2] = {{0, 4}, {1, 7}, {2, 6}, {3, 5}};
    std::vector<std::pair<int, int>> z_bonds;
    for (auto& zp : z_pairs)
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b)
            z_bonds.emplace_back(2 * zp[0] + a, 2 * zp[1] + b);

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

    Mat256 H_plaq4 = mat256_zero();
    for (int d = 0; d < 4; ++d) {
        Mat256 pt = mat256_sdot(2*d, 2*d+1);
        for (int i = 0; i < 256; ++i) { pt[i][i] += 0.75; for (int j = 0; j < 256; ++j) H_plaq4[i][j] += pt[i][j]; }
    }
    int tris[4][2] = {{1, 1}, {3, 2}, {4, 3}, {6, 0}};
    for (auto& tr : tris) {
        Mat256 m1 = mat256_sdot(tr[0], 2*tr[1]), m2 = mat256_sdot(tr[0], 2*tr[1]+1);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_plaq4[i][j] += g_test * (m1[i][j] + m2[i][j]);
    }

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

    // Load RDM basis + warm-start from rg19_rdm_3d_best.bin
    Plaq4Basis19 pb; pb.V.resize(d_eff * 256);
    Mat256 O4 = mat256_zero(), W_P = mat256_zero(), W_B = mat256_zero(), W_z256 = mat256_zero();
    Op12 O6, W6; O6.init(pt12); W6.init(pt12);
    std::vector<double> M2_H(D4, 0.0), W_z19(D2, 0.0);
    double cv0_init = 0.010, alpha_init = 0.30, cpair_init = 0.0;
    {
        std::ifstream fin("rg19_rdm_3d_best.bin", std::ios::binary); assert(fin.good());
        double gs = 0, hs = 0;
        fin.read(reinterpret_cast<char*>(&gs), sizeof(double));
        fin.read(reinterpret_cast<char*>(&hs), sizeof(double));
        fin.read(reinterpret_cast<char*>(&cv0_init), sizeof(double));
        fin.read(reinterpret_cast<char*>(pb.V.data()), d_eff * 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_P[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_B[i].data()), 256 * sizeof(double));
        fin.read(reinterpret_cast<char*>(M2_H.data()), D4 * sizeof(double));
        for (int pc = 0; pc <= 12; ++pc) fin.read(reinterpret_cast<char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
        for (int pc = 0; pc <= 12; ++pc) fin.read(reinterpret_cast<char*>(W6.blk[pc].data()), W6.blk[pc].size() * sizeof(double));
        std::cout << "Loaded RDM-19 warm-start from rg19_rdm_3d_best.bin (cv0=" << cv0_init << ")" << std::endl;
    }
    pb.finalize_from_V(pt8, proj8.r90);
    // Smart init for Cube8_3D: alpha=0.30, W_z256 = 0.06 * H_plaq4 (so Cube8 starts near 0!)
    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) W_z256[i][j] = 0.06 * H_plaq4[i][j];
    W_z256 = proj8.project_c4_sym(W_z256);
    cv0_init = 0.012;

    SU2Proj19 proj19; proj19.init(pb);
    std::array<SU2ProjD2, 4> projM;
    for (int bt = 0; bt < 4; ++bt) projM[bt].init(bt, pb.sz, pb.S_op);
    auto project_MD2 = [&](std::vector<double>& M) {
        for (int r = 0; r < D2; ++r) {
            int btr = (r / D == d_eff ? 2 : 0) + (r % D == d_eff ? 1 : 0);
            for (int c = 0; c < D2; ++c) {
                int btc = (c / D == d_eff ? 2 : 0) + (c % D == d_eff ? 1 : 0);
                if (btr != btc) M[r * D2 + c] = 0.0;
            }
        }
        for (int bt = 0; bt < 4; ++bt) projM[bt].project(M, bt == 0);
    };

    std::vector<std::array<uint8_t, 4>> st3; st3.reserve(42000);
    std::vector<int> map3(D4, -1);
    for (int b0 = 0; b0 < D; ++b0) for (int b1 = 0; b1 < D; ++b1)
    for (int b2 = 0; b2 < D; ++b2) for (int b3 = 0; b3 < D; ++b3) {
        if (pb.sz[b0] + pb.sz[b1] + pb.sz[b2] + pb.sz[b3] == 0) {
            int code = (((b0 * D + b1) * D + b2) * D + b3);
            map3[code] = static_cast<int>(st3.size());
            st3.push_back({(uint8_t)b0, (uint8_t)b1, (uint8_t)b2, (uint8_t)b3});
        }
    }
    int dim3 = static_cast<int>(st3.size()), zero3 = map3[0];

    const int edge_u[4] = {0, 2, 0, 1}, edge_v[4] = {1, 3, 2, 3}, edge_tp[4] = {0, 0, 1, 1};
    struct EdgeMapL3 { std::array<std::vector<int>, 5> idx_tab, pair_codes; std::array<int, 5> n_act{}, n_env{}; };
    std::array<EdgeMapL3, 4> emaps;
    for (int e = 0; e < 4; ++e) {
        int u = edge_u[e], v = edge_v[e];
        std::array<int, 2> env_pos{}; int ep = 0;
        for (int p = 0; p < 4; ++p) if (p != u && p != v) env_pos[ep++] = p;
        for (int sp = -2; sp <= 2; ++sp) {
            int sidx = sp + 2;
            std::vector<std::pair<int, int>> act, env;
            for (int a = 0; a < D; ++a) for (int b = 0; b < D; ++b) {
                if (pb.sz[a] + pb.sz[b] == sp) act.emplace_back(a, b);
                if (pb.sz[a] + pb.sz[b] == -sp) env.emplace_back(a, b);
            }
            emaps[e].n_act[sidx] = static_cast<int>(act.size());
            emaps[e].n_env[sidx] = static_cast<int>(env.size());
            emaps[e].pair_codes[sidx].resize(act.size());
            for (size_t a = 0; a < act.size(); ++a) emaps[e].pair_codes[sidx][a] = act[a].first * D + act[a].second;
            emaps[e].idx_tab[sidx].resize(act.size() * env.size());
            for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                int cfg[4]; cfg[u] = act[a].first; cfg[v] = act[a].second;
                cfg[env_pos[0]] = env[b].first; cfg[env_pos[1]] = env[b].second;
                emaps[e].idx_tab[sidx][a * env.size() + b] = map3[(((cfg[0]*D+cfg[1])*D+cfg[2])*D+cfg[3])];
            }
        }
    }
    struct SiteMapL3 { std::array<std::vector<int>, 3> idx_tab, act_codes; std::array<int, 3> n_act{}, n_env{}; };
    std::array<SiteMapL3, 4> smaps;
    for (int p = 0; p < 4; ++p) {
        std::array<int, 3> env_pos{}; int ep = 0;
        for (int q = 0; q < 4; ++q) if (q != p) env_pos[ep++] = q;
        for (int sp = -1; sp <= 1; ++sp) {
            int sidx = sp + 1;
            std::vector<int> act; for (int a = 0; a < D; ++a) if (pb.sz[a] == sp) act.push_back(a);
            std::vector<std::array<int, 3>> env;
            for (int e0 = 0; e0 < D; ++e0) for (int e1 = 0; e1 < D; ++e1) for (int e2 = 0; e2 < D; ++e2)
                if (pb.sz[e0] + pb.sz[e1] + pb.sz[e2] == -sp) env.push_back({e0, e1, e2});
            smaps[p].n_act[sidx] = static_cast<int>(act.size());
            smaps[p].n_env[sidx] = static_cast<int>(env.size());
            smaps[p].act_codes[sidx] = act;
            smaps[p].idx_tab[sidx].resize(act.size() * env.size());
            for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                int cfg[4]; cfg[p] = act[a];
                cfg[env_pos[0]] = env[b][0]; cfg[env_pos[1]] = env[b][1]; cfg[env_pos[2]] = env[b][2];
                smaps[p].idx_tab[sidx][a * env.size() + b] = map3[(((cfg[0]*D+cfg[1])*D+cfg[2])*D+cfg[3])];
            }
        }
    }

    std::vector<double> R90_2(D4, 0.0);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j)
        for (int k = 0; k < D; ++k) for (int l = 0; l < D; ++l)
            R90_2[(i * D + j) * D2 + (k * D + l)] = pb.R90[i * D + k] * pb.R90[j * D + l];

    std::vector<std::pair<int,int>> pp_sz0;
    for (int a = 0; a < d_eff; ++a) for (int b = 0; b < d_eff; ++b) if (pb.sz[a] + pb.sz[b] == 0) pp_sz0.emplace_back(a, b);
    int n_pp0 = static_cast<int>(pp_sz0.size());
    std::array<std::vector<int>, 9> pp_slot_of_ab;
    for (int pcA = 0; pcA <= 8; ++pcA) {
        int pcB = 8 - pcA, na = static_cast<int>(pb.st_idx_pc[pcA].size()), nb = static_cast<int>(pb.st_idx_pc[pcB].size());
        pp_slot_of_ab[pcA].resize(na * nb);
        for (int ia = 0; ia < na; ++ia) for (int ib = 0; ib < nb; ++ib)
            for (int k = 0; k < n_pp0; ++k) if (pp_sz0[k].first == pb.st_idx_pc[pcA][ia] && pp_sz0[k].second == pb.st_idx_pc[pcB][ib]) pp_slot_of_ab[pcA][ia * nb + ib] = k;
    }
    static std::array<std::vector<int>, 9> pop8;
    for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p);

    // Parameter layout: O4, W_P, W_B, W_z256, M2_H, W_z19, O6, W6, x_cv0, x_alpha, x_cpair
    size_t op12_sz = 0; std::array<size_t, 13> op12_off{};
    for (int pc = 0; pc <= 12; ++pc) { op12_off[pc] = op12_sz; size_t d = pt12.states_by_pc[pc].size(); op12_sz += d * d; }
    const size_t off_O4 = 0, off_WP = 65536, off_WB = 131072, off_Wz256 = 196608;
    const size_t off_M = 262144, off_Wz19 = off_M + D4, off_O6 = off_Wz19 + D2, off_W6 = off_O6 + op12_sz;
    const size_t off_CV = off_W6 + op12_sz, off_AL = off_CV + 1, off_CP = off_AL + 1, N_P = off_CP + 1;

    auto pack = [&](const Mat256& O4, const Mat256& W_P, const Mat256& W_B, const Mat256& W_z256,
                    const std::vector<double>& M2_H, const std::vector<double>& W_z19,
                    const Op12& O6, const Op12& W6, double x_cv, double x_al, double x_cp) {
        std::vector<double> x(N_P, 0.0);
        for (int i = 0; i < 256; ++i) {
            std::copy(O4[i].begin(), O4[i].end(), x.begin() + off_O4 + i * 256);
            std::copy(W_P[i].begin(), W_P[i].end(), x.begin() + off_WP + i * 256);
            std::copy(W_B[i].begin(), W_B[i].end(), x.begin() + off_WB + i * 256);
            std::copy(W_z256[i].begin(), W_z256[i].end(), x.begin() + off_Wz256 + i * 256);
        }
        std::copy(M2_H.begin(), M2_H.end(), x.begin() + off_M);
        std::copy(W_z19.begin(), W_z19.end(), x.begin() + off_Wz19);
        for (int pc = 0; pc <= 12; ++pc) {
            std::copy(O6.blk[pc].begin(), O6.blk[pc].end(), x.begin() + off_O6 + op12_off[pc]);
            std::copy(W6.blk[pc].begin(), W6.blk[pc].end(), x.begin() + off_W6 + op12_off[pc]);
        }
        x[off_CV] = x_cv; x[off_AL] = x_al; x[off_CP] = x_cp;
        return x;
    };
    auto unpack = [&](const std::vector<double>& x, Mat256& O4, Mat256& W_P, Mat256& W_B, Mat256& W_z256,
                      std::vector<double>& M2_H, std::vector<double>& W_z19,
                      Op12& O6, Op12& W6, double& cv0, double& alpha, double& cpair) {
        for (int i = 0; i < 256; ++i) {
            std::copy(x.begin() + off_O4 + i * 256, x.begin() + off_O4 + (i+1) * 256, O4[i].begin());
            std::copy(x.begin() + off_WP + i * 256, x.begin() + off_WP + (i+1) * 256, W_P[i].begin());
            std::copy(x.begin() + off_WB + i * 256, x.begin() + off_WB + (i+1) * 256, W_B[i].begin());
            std::copy(x.begin() + off_Wz256 + i * 256, x.begin() + off_Wz256 + (i+1) * 256, W_z256[i].begin());
        }
        M2_H.assign(x.begin() + off_M, x.begin() + off_M + D4);
        W_z19.assign(x.begin() + off_Wz19, x.begin() + off_Wz19 + D2);
        for (int pc = 0; pc <= 12; ++pc) {
            size_t sz = O6.blk[pc].size();
            std::copy(x.begin() + off_O6 + op12_off[pc], x.begin() + off_O6 + op12_off[pc] + sz, O6.blk[pc].begin());
            std::copy(x.begin() + off_W6 + op12_off[pc], x.begin() + off_W6 + op12_off[pc] + sz, W6.blk[pc].begin());
        }
        cv0 = CV_SCALE * x[off_CV]; alpha = ALPHA_SCALE * x[off_AL]; cpair = CP_SCALE * x[off_CP];
    };

    O4 = proj8.project_c4_traceless(O4); W_P = proj8.project_c4_sym(W_P); W_B = proj8.project_c2_sym(W_B);
    W_z256 = proj8.project_c4_sym(W_z256); proj12.project_su2(O6); proj12.project_su2(W6);
    project_MD2(M2_H); proj19.project(W_z19);
    std::vector<double> theta_c = pack(O4, W_P, W_B, W_z256, M2_H, W_z19, O6, W6,
                                       cv0_init / CV_SCALE, alpha_init / ALPHA_SCALE, cpair_init / CP_SCALE);

    // Helper: apply P_T(d1)*P_T(d2) on sp16 state s
    // P_T(d) = 1 if b0==b1 else 0.5*(|s> + |s^flip>)
    auto apply_pt_pair = [&](uint32_t s, int d1, int d2, const std::vector<double>& vx) -> double {
        int b10 = (s >> (2*d1)) & 1, b11 = (s >> (2*d1+1)) & 1;
        int b20 = (s >> (2*d2)) & 1, b21 = (s >> (2*d2+1)) & 1;
        uint32_t m1 = 3u << (2*d1), m2 = 3u << (2*d2);
        if (b10 == b11 && b20 == b21) return vx[sp16.state_to_idx[s]];
        if (b10 == b11) return 0.5 * (vx[sp16.state_to_idx[s]] + vx[sp16.state_to_idx[s ^ m2]]);
        if (b20 == b21) return 0.5 * (vx[sp16.state_to_idx[s]] + vx[sp16.state_to_idx[s ^ m1]]);
        return 0.25 * (vx[sp16.state_to_idx[s]] + vx[sp16.state_to_idx[s ^ m1]]
                     + vx[sp16.state_to_idx[s ^ m2]] + vx[sp16.state_to_idx[s ^ m1 ^ m2]]);
    };

    // Exact single-vector gradient builders for S0, S1, S2 (k=0,1,2), L2 (k=3), L3 (k=4), L4=Cube8_3D (k=5)
    auto grad_L1_Se = [&](int Se, const std::vector<double>& v) {
        Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GWz256 = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GM_H(D4, 0.0), GWz19(D2, 0.0), Vbuf, Gtmp;
        const auto& sp = sp_env[Se];
        for (int q = 0; q < 4; ++q) {
            double s_o6 = rects_env[Se][q].sign;
            for (const auto& sl : rects_env[Se][q].slices) {
                Vbuf.resize(sl.na * sl.ne); Gtmp.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 1.0, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gtmp.data(), sl.na);
                for (int i = 0; i < sl.na * sl.na; ++i) {
                    G6.blk[sl.pc][i] += s_o6 * Gtmp[i];
                    if (q == 0 || q == 2) GW6.blk[sl.pc][i] -= 0.5 * Gtmp[i];
                }
            }
        }
        int nt = 10;
        std::vector<Mat256> l4(nt, mat256_zero()), lWP(nt, mat256_zero()), lWB(nt, mat256_zero());
        std::vector<double> l_pt0(nt, 0.0), l_t0te(nt, 0.0);
        for (int im = 0; im <= 2 * Se; ++im) {
            int M_env = im - Se, off = sp.m_offset[im], n = static_cast<int>(sp.states_m[im].size());
            int ch = (n + nt - 1) / nt;
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, t, im, M_env, off, lo, hi]() {
                    auto& R4 = l4[t]; auto& RWP = lWP[t]; auto& RWB = lWB[t];
                    double pt0_acc = 0.0, t0te_acc = 0.0;
                    double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                    double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                    for (int k = lo; k < hi; ++k) {
                        double vk = v[off + k]; if (std::abs(vk) < 1e-16) continue;
                        uint32_t s = sp.states_m[im][k];
                        int b0 = s & 1, b1 = (s >> 1) & 1;
                        if (b0 == b1) pt0_acc += vk * vk;
                        else pt0_acc += 0.5 * vk * (vk + v[off + sp.state_to_idx_18[s ^ 3u]]);
                        if (Se > 0) {
                            double t0z = (b0 + b1) - 1.0;
                            t0te_acc += 0.5 * t0z * M_env * vk * vk;
                            if (c_m > 0) {
                                int off_m = sp.m_offset[im - 1];
                                if (!b0) t0te_acc += 0.25 * c_m * vk * v[off_m + sp.state_to_idx_18[s | 1u]];
                                if (!b1) t0te_acc += 0.25 * c_m * vk * v[off_m + sp.state_to_idx_18[s | 2u]];
                            }
                            if (c_p > 0) {
                                int off_p = sp.m_offset[im + 1];
                                if (b0) t0te_acc += 0.25 * c_p * vk * v[off_p + sp.state_to_idx_18[s ^ 1u]];
                                if (b1) t0te_acc += 0.25 * c_p * vk * v[off_p + sp.state_to_idx_18[s ^ 2u]];
                            }
                        }
                        for (int q = 0; q < 4; ++q) {
                            int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                            uint32_t base = s & sqs[q].mask_clear;
                            for (int p2 : pop8[pc]) {
                                double val = vk * v[off + sp.state_to_idx_18[base | sqs[q].scatter[p2]]];
                                R4[p][p2] += val;
                                if (q == 0) RWP[p][p2] -= 0.25 * val;
                                else if (q == 2 || q == 3) RWB[p][p2] -= 0.25 * val;
                            }
                        }
                    }
                    l_pt0[t] += pt0_acc; l_t0te[t] += t0te_acc;
                });
            }
            for (auto& th : ts) th.join();
        }
        double pt0_tot = 0.0, t0te_tot = 0.0;
        for (int t = 0; t < nt; ++t) {
            pt0_tot += l_pt0[t]; t0te_tot += l_t0te[t];
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                G4[i][j] += l4[t][i][j]; GWP[i][j] += lWP[t][i][j]; GWz256[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
            }
        }
        double c_se = (Se == 0 ? 0.0 : (Se == 1 ? 1.0 : 2.0));
        double g_xcv = CV_SCALE * (c_se - 2.0 * pt0_tot);
        double g_xal = ALPHA_SCALE * (-h_tot * t0te_tot); // coeff of (1-alpha)*h in L1
        double g_xcp = CP_SCALE * (0.5 * c_se * pt0_tot); // 0 on Se=0, 0.5*pt0 on Se=1, 1.0*pt0 on Se=2
        G4 = proj8.project_c4_traceless(G4); GWP = proj8.project_c4_sym(GWP);
        GWz256 = proj8.project_c4_sym(GWz256); GWB = proj8.project_c2_sym(GWB);
        proj12.project_su2(G6); proj12.project_su2(GW6);
        return pack(G4, GWP, GWB, GWz256, GM_H, GWz19, G6, GW6, g_xcv, g_xal, g_xcp);
    };

    auto grad_L2 = [&](const std::vector<double>& v) {
        Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GWz256 = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GM_H(D4, 0.0), GWz19(D2, 0.0), Vbuf;
        for (int q = 0; q < 2; ++q) {
            for (const auto& sl : rects2_w6[q].slices) {
                Vbuf.resize(sl.na * sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 1.0, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, GW6.blk[sl.pc].data(), sl.na);
            }
        }
        const int dim2 = static_cast<int>(sp16.states.size());
        int nt = 8; std::vector<Mat256> lWP(nt, mat256_zero()), lWB(nt, mat256_zero());
        std::vector<std::thread> ts; int ch = (dim2 + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            int lo = t * ch, hi = std::min(dim2, lo + ch); if (lo >= hi) break;
            ts.emplace_back([&, t, lo, hi]() {
                auto& RWP = lWP[t]; auto& RWB = lWB[t];
                for (int k = lo; k < hi; ++k) {
                    double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                    uint32_t s = sp16.states[k];
                    { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                      for (int p2 : pop8[pc]) RWP[p][p2] += 0.25 * vk * v[sp16.state_to_idx[base | r2x4_A.scatter[p2]]]; }
                    { int p = r2x4_B.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                      for (int p2 : pop8[pc]) RWP[p][p2] += 0.25 * vk * v[sp16.state_to_idx[base | r2x4_B.scatter[p2]]]; }
                    { int p = r2x4_mid.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_mid.mask_clear;
                      for (int p2 : pop8[pc]) RWB[p][p2] += vk * v[sp16.state_to_idx[base | r2x4_mid.scatter[p2]]]; }
                }
            });
        }
        for (auto& th : ts) th.join();
        for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            GWP[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
        }
        std::vector<double> v_pp0(n_pp0, 0.0); double gQQ = 0.0;
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
            std::vector<double> Xblk(nA * nB), Xpq, Xqp, Xpp;
            for (int i = 0; i < nA * nB; ++i) Xblk[i] = v[r2x4_tab[pcA][i]];
            if (dA > 0) { Xpq.assign(dA * nB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, Xblk.data(), nB, 0.0, Xpq.data(), nB); }
            if (dB > 0) { Xqp.assign(nA * dB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, Xblk.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, Xqp.data(), dB); }
            if (dA > 0 && dB > 0) {
                Xpp.assign(dA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nB, 1.0, Xpq.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, Xpp.data(), dB);
                for (int i = 0; i < dA * dB; ++i) v_pp0[pp_slot_of_ab[pcA][i]] = Xpp[i];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, -1.0, Xpp.data(), dB, pb.V_pc[pcB].data(), nB, 1.0, Xpq.data(), nB);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, dB, dA, -1.0, pb.V_pc[pcA].data(), nA, Xpp.data(), dB, 1.0, Xqp.data(), dB);
            }
            if (dA > 0) {
                std::vector<double> GPQ(dA * dA, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dA, nB, -1.0, Xpq.data(), nB, Xpq.data(), nB, 0.0, GPQ.data(), dA);
                for (int a = 0; a < dA; ++a) for (int b = 0; b < dA; ++b)
                    GM_H[(pb.st_idx_pc[pcA][a] * D + d_eff) * D2 + (pb.st_idx_pc[pcA][b] * D + d_eff)] += GPQ[a * dA + b];
            }
            if (dB > 0) {
                std::vector<double> GQP(dB * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dB, dB, nA, -1.0, Xqp.data(), dB, Xqp.data(), dB, 0.0, GQP.data(), dB);
                for (int a = 0; a < dB; ++a) for (int b = 0; b < dB; ++b)
                    GM_H[(d_eff * D + pb.st_idx_pc[pcB][a]) * D2 + (d_eff * D + pb.st_idx_pc[pcB][b])] += GQP[a * dB + b];
            }
            std::vector<double> Xqq = Xblk;
            if (dA > 0) cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, -1.0, pb.V_pc[pcA].data(), nA, Xpq.data(), nB, 1.0, Xqq.data(), nB);
            if (dB > 0) cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, dB, -1.0, Xqp.data(), dB, pb.V_pc[pcB].data(), nB, 1.0, Xqq.data(), nB);
            if (dA > 0 && dB > 0) {
                std::vector<double> t(dA * nB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, 1.0, Xpp.data(), dB, pb.V_pc[pcB].data(), nB, 0.0, t.data(), nB);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, -1.0, pb.V_pc[pcA].data(), nA, t.data(), nB, 1.0, Xqq.data(), nB);
            }
            gQQ += cblas_ddot(nA * nB, Xqq.data(), 1, Xqq.data(), 1);
        }
        for (int a = 0; a < n_pp0; ++a) for (int b = 0; b < n_pp0; ++b)
            GM_H[(pp_sz0[a].first * D + pp_sz0[a].second) * D2 + (pp_sz0[b].first * D + pp_sz0[b].second)] -= v_pp0[a] * v_pp0[b];
        GM_H[(D2 - 1) * D2 + (D2 - 1)] -= gQQ;
        GWP = proj8.project_c4_sym(GWP); GWB = proj8.project_c2_sym(GWB);
        proj12.project_su2(GW6); project_MD2(GM_H);
        return pack(G4, GWP, GWB, GWz256, GM_H, GWz19, G6, GW6, 0.0, 0.0, 0.0);
    };

    auto grad_L3 = [&](const std::vector<double>& v) {
        Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GWz256 = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GM_H(D4, 0.0), GM_V(D4, 0.0), GWz19(D2, 0.0), tmpR(D4, 0.0), Vbuf, Gblk;
        for (int e = 0; e < 4; ++e) {
            auto& Gdst = (edge_tp[e] == 0) ? GM_H : GM_V;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps[e].idx_tab[sidx]; const auto& pc = emaps[e].pair_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * D2 + pc[b]] += Gblk[a * na + b];
            }
        }
        for (int p = 0; p < 4; ++p) for (int sidx = 0; sidx < 3; ++sidx) {
            int na = smaps[p].n_act[sidx], ne = smaps[p].n_env[sidx]; if (na == 0 || ne == 0) continue;
            const auto& tab = smaps[p].idx_tab[sidx]; const auto& ac = smaps[p].act_codes[sidx];
            Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
            for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, -0.25, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
            for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) GWz19[ac[a] * D + ac[b]] += Gblk[a * na + b];
        }
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D2, D2, D2, 1.0, R90_2.data(), D2, GM_V.data(), D2, 0.0, tmpR.data(), D2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D2, D2, D2, 1.0, tmpR.data(), D2, R90_2.data(), D2, 1.0, GM_H.data(), D2);
        project_MD2(GM_H); proj19.project(GWz19);
        return pack(G4, GWP, GWB, GWz256, GM_H, GWz19, G6, GW6, 0.0, 0.0, 0.0);
    };

    auto grad_L4 = [&](const std::vector<double>& v) {
        Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GWz256 = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GM_H(D4, 0.0), GWz19(D2, 0.0);
        const int dim4 = static_cast<int>(sp16.states.size());
        int nt = 8; std::vector<Mat256> lWz(nt, mat256_zero());
        std::vector<double> l_hz(nt, 0.0), l_ptp(nt, 0.0);
        std::vector<std::thread> ts; int ch = (dim4 + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            int lo = t * ch, hi = std::min(dim4, lo + ch); if (lo >= hi) break;
            ts.emplace_back([&, t, lo, hi]() {
                auto& RW = lWz[t]; double hz_acc = 0.0, ptp_acc = 0.0;
                for (int k = lo; k < hi; ++k) {
                    double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                    uint32_t s = sp16.states[k];
                    { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                      for (int p2 : pop8[pc]) RW[p][p2] += 0.5 * vk * v[sp16.state_to_idx[base | r2x4_A.scatter[p2]]]; }
                    { int p = r2x4_B.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                      for (int p2 : pop8[pc]) RW[p][p2] += 0.5 * vk * v[sp16.state_to_idx[base | r2x4_B.scatter[p2]]]; }
                    for (const auto& [u, w] : z_bonds) {
                        uint32_t mu = 1u << u, mw = 1u << w;
                        if (((s & mu) != 0) == ((s & mw) != 0)) hz_acc += 0.25 * vk * vk;
                        else { hz_acc += -0.25 * vk * vk + 0.5 * vk * v[sp16.state_to_idx[s ^ mu ^ mw]]; }
                    }
                    for (auto& zp : z_pairs) ptp_acc += vk * apply_pt_pair(s, zp[0], zp[1], v);
                }
                l_hz[t] = hz_acc; l_ptp[t] = ptp_acc;
            });
        }
        for (auto& th : ts) th.join();
        double hz_tot = 0.0, ptp_tot = 0.0;
        for (int t = 0; t < nt; ++t) {
            hz_tot += l_hz[t]; ptp_tot += l_ptp[t];
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) GWz256[i][j] += lWz[t][i][j];
        }
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
            std::vector<double> Xblk(nA * nB);
            for (int i = 0; i < nA * nB; ++i) Xblk[i] = v[r2x4_tab[pcA][i]];
            double nrm2 = cblas_ddot(nA * nB, Xblk.data(), 1, Xblk.data(), 1), pA_nrm2 = 0.0, pB_nrm2 = 0.0;
            if (dA > 0) {
                std::vector<double> VX(dA * nB, 0.0), Gp(dA * dA, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, Xblk.data(), nB, 0.0, VX.data(), nB);
                pA_nrm2 = cblas_ddot(dA * nB, VX.data(), 1, VX.data(), 1);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dA, nB, 0.5, VX.data(), nB, VX.data(), nB, 0.0, Gp.data(), dA);
                for (int a = 0; a < dA; ++a) for (int b = 0; b < dA; ++b) GWz19[pb.st_idx_pc[pcA][a] * D + pb.st_idx_pc[pcA][b]] += Gp[a * dA + b];
            }
            GWz19[d_eff * D + d_eff] += 0.5 * (nrm2 - pA_nrm2);
            if (dB > 0) {
                std::vector<double> XV(nA * dB, 0.0), Gp(dB * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, Xblk.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, XV.data(), dB);
                pB_nrm2 = cblas_ddot(nA * dB, XV.data(), 1, XV.data(), 1);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dB, dB, nA, 0.5, XV.data(), dB, XV.data(), dB, 0.0, Gp.data(), dB);
                for (int a = 0; a < dB; ++a) for (int b = 0; b < dB; ++b) GWz19[pb.st_idx_pc[pcB][a] * D + pb.st_idx_pc[pcB][b]] += Gp[a * dB + b];
            }
            GWz19[d_eff * D + d_eff] += 0.5 * (nrm2 - pB_nrm2);
        }
        GWz256 = proj8.project_c4_sym(GWz256); proj19.project(GWz19);
        double g_xal = ALPHA_SCALE * (h_tot * hz_tot);
        double g_xcp = CP_SCALE * (-ptp_tot);
        return pack(G4, GWP, GWB, GWz256, GM_H, GWz19, G6, GW6, 0.0, g_xal, g_xcp);
    };

    auto eval_oracle = [&](const std::vector<double>& x,
                           std::array<std::vector<double>, 6>& wv,
                           int max_it, int n_keep, uint64_t seed) {
        Mat256 lO4, lWP, lWB, lWz256; Op12 lO6, lW6; lO6.init(pt12); lW6.init(pt12);
        std::vector<double> lM, lWz19; double lcv0 = 0.0, lal = 0.0, lcp = 0.0;
        unpack(x, lO4, lWP, lWB, lWz256, lM, lWz19, lO6, lW6, lcv0, lal, lcp);

        Mat256 M_sq[4];
        for (int q = 0; q < 4; ++q)
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M_sq[q][i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + lO4[i][j];
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            M_sq[0][i][j] -= 0.25 * (lWP[i][j] + lWz256[i][j]);
            M_sq[2][i][j] -= 0.25 * lWB[i][j]; M_sq[3][i][j] -= 0.25 * lWB[i][j];
        }
        SparseMat256 sm_sq[4]; for (int q = 0; q < 4; ++q) sm_sq[q] = SparseMat256::from_dense(M_sq[q]);
        Op12 R1_0 = lO6, R1_2 = lO6;
        for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < lO6.blk[pc].size(); ++i) {
            R1_0.blk[pc][i] = +lO6.blk[pc][i] - 0.5 * lW6.blk[pc][i];
            R1_2.blk[pc][i] = -lO6.blk[pc][i] - 0.5 * lW6.blk[pc][i];
        }
        double h_d11 = (1.0 - lal) * h_tot;

        auto make_mv1 = [&](int Se) {
            return [&, Se](const std::vector<double>& vx, std::vector<double>& vy) {
                const auto& sp = sp_env[Se]; vy.assign(sp.dim, 0.0);
                double c_se = (Se == 0 ? 0.0 : (Se == 1 ? 1.0 : 2.0));
                double const_shift = c_se * lcv0;
                double pt0_coeff = -2.0 * lcv0 + 0.5 * c_se * lcp;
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
                                if (Se > 0 && std::abs(h_d11) > 1e-15) {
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
                    const Op12& op = (r == 0) ? R1_0 : (r == 2 ? R1_2 : lO6);
                    double sgn = (r == 0 || r == 2) ? 1.0 : rects_env[Se][r].sign;
                    for (const auto& sl : rects_env[Se][r].slices) {
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, sgn,
                                    op.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                    }
                }
            };
        };

        SparseMat256 sm_WP = SparseMat256::from_dense(lWP), sm_WB = SparseMat256::from_dense(lWB);
        std::vector<double> M_PP0(n_pp0 * n_pp0, 0.0);
        for (int r = 0; r < n_pp0; ++r) for (int c = 0; c < n_pp0; ++c)
            M_PP0[r * n_pp0 + c] = lM[(pp_sz0[r].first * D + pp_sz0[r].second) * D2 + (pp_sz0[c].first * D + pp_sz0[c].second)];
        std::array<std::vector<double>, 9> M_PQ_pc, M_QP_pc;
        for (int pc = 0; pc <= 8; ++pc) {
            int na = static_cast<int>(pb.st_idx_pc[pc].size());
            M_PQ_pc[pc].assign(na * na, 0.0); M_QP_pc[pc].assign(na * na, 0.0);
            for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) {
                int ir = pb.st_idx_pc[pc][r], ic = pb.st_idx_pc[pc][c];
                M_PQ_pc[pc][r * na + c] = lM[(ir * D + d_eff) * D2 + (ic * D + d_eff)];
                M_QP_pc[pc][r * na + c] = lM[(d_eff * D + ir) * D2 + (d_eff * D + ic)];
            }
        }
        double mQQ = lM[(D2 - 1) * D2 + (D2 - 1)];
        auto mv2 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            const int dim = static_cast<int>(sp16.states.size()); vy.assign(dim, 0.0);
            int nt = 8; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, lo, hi]() {
                    for (int k = lo; k < hi; ++k) {
                        uint32_t s = sp16.states[k]; double acc = 0.0;
                        { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                          for (const auto& [col, val] : sm_WP.rows[p]) acc += 0.25 * val * vx[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                        { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                          for (const auto& [col, val] : sm_WP.rows[p]) acc += 0.25 * val * vx[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                        { int p = r2x4_mid.extract(s); uint32_t base = s & r2x4_mid.mask_clear;
                          for (const auto& [col, val] : sm_WB.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_mid.scatter[col]]]; }
                        vy[k] = acc;
                    }
                });
            }
            for (auto& th : ts) th.join();
            std::vector<double> Xbuf, Ybuf;
            for (int r = 0; r < 2; ++r) for (const auto& sl : rects2_w6[r].slices) {
                Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, lW6.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
            }
            std::vector<double> x_pp0(n_pp0, 0.0), y_pp0(n_pp0, 0.0);
            std::array<std::vector<double>, 9> Xblk, Xpp, Xpq, Xqp;
            for (int pcA = 0; pcA <= 8; ++pcA) {
                int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
                int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
                Xblk[pcA].resize(nA * nB);
                for (int i = 0; i < nA * nB; ++i) Xblk[pcA][i] = vx[r2x4_tab[pcA][i]];
                if (dA > 0) { Xpq[pcA].assign(dA * nB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, Xblk[pcA].data(), nB, 0.0, Xpq[pcA].data(), nB); }
                if (dB > 0) { Xqp[pcA].assign(nA * dB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, Xblk[pcA].data(), nB, pb.V_pc[pcB].data(), nB, 0.0, Xqp[pcA].data(), dB); }
                if (dA > 0 && dB > 0) {
                    Xpp[pcA].assign(dA * dB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nB, 1.0, Xpq[pcA].data(), nB, pb.V_pc[pcB].data(), nB, 0.0, Xpp[pcA].data(), dB);
                    for (int i = 0; i < dA * dB; ++i) x_pp0[pp_slot_of_ab[pcA][i]] = Xpp[pcA][i];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, -1.0, Xpp[pcA].data(), dB, pb.V_pc[pcB].data(), nB, 1.0, Xpq[pcA].data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, dB, dA, -1.0, pb.V_pc[pcA].data(), nA, Xpp[pcA].data(), dB, 1.0, Xqp[pcA].data(), dB);
                }
            }
            cblas_dgemv(CblasRowMajor, CblasNoTrans, n_pp0, n_pp0, 1.0, M_PP0.data(), n_pp0, x_pp0.data(), 1, 0.0, y_pp0.data(), 1);
            for (int pcA = 0; pcA <= 8; ++pcA) {
                int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
                int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
                std::vector<double> Yblk(nA * nB, 0.0);
                if (std::abs(mQQ) > 1e-14) {
                    std::vector<double> Xqq = Xblk[pcA];
                    if (dA > 0) cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, -1.0, pb.V_pc[pcA].data(), nA, Xpq[pcA].data(), nB, 1.0, Xqq.data(), nB);
                    if (dB > 0) cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, dB, -1.0, Xqp[pcA].data(), dB, pb.V_pc[pcB].data(), nB, 1.0, Xqq.data(), nB);
                    if (dA > 0 && dB > 0) {
                        std::vector<double> t(dA * nB, 0.0);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, 1.0, Xpp[pcA].data(), dB, pb.V_pc[pcB].data(), nB, 0.0, t.data(), nB);
                        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, -1.0, pb.V_pc[pcA].data(), nA, t.data(), nB, 1.0, Xqq.data(), nB);
                    }
                    cblas_daxpy(nA * nB, mQQ, Xqq.data(), 1, Yblk.data(), 1);
                }
                if (dA > 0) {
                    std::vector<double> Ypq(dA * nB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dA, 1.0, M_PQ_pc[pcA].data(), dA, Xpq[pcA].data(), nB, 0.0, Ypq.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, 1.0, pb.V_pc[pcA].data(), nA, Ypq.data(), nB, 1.0, Yblk.data(), nB);
                }
                if (dB > 0) {
                    std::vector<double> Yqp(nA * dB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, dB, 1.0, Xqp[pcA].data(), dB, M_QP_pc[pcB].data(), dB, 0.0, Yqp.data(), dB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, dB, 1.0, Yqp.data(), dB, pb.V_pc[pcB].data(), nB, 1.0, Yblk.data(), nB);
                }
                if (dA > 0 && dB > 0) {
                    std::vector<double> Ypp(dA * dB, 0.0), t(dA * nB, 0.0);
                    for (int i = 0; i < dA * dB; ++i) Ypp[i] = y_pp0[pp_slot_of_ab[pcA][i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, 1.0, Ypp.data(), dB, pb.V_pc[pcB].data(), nB, 0.0, t.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, 1.0, pb.V_pc[pcA].data(), nA, t.data(), nB, 1.0, Yblk.data(), nB);
                }
                for (int i = 0; i < nA * nB; ++i) vy[r2x4_tab[pcA][i]] -= Yblk[i];
            }
        };

        std::vector<double> tmpR(D4, 0.0), M2_V(D4, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D2, D2, D2, 1.0, R90_2.data(), D2, lM.data(), D2, 0.0, tmpR.data(), D2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, D2, D2, D2, 1.0, tmpR.data(), D2, R90_2.data(), D2, 0.0, M2_V.data(), D2);
        std::array<std::array<std::vector<double>, 5>, 4> M_blk;
        for (int e = 0; e < 4; ++e) {
            const auto& Mref = (edge_tp[e] == 0) ? lM : M2_V;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = emaps[e].n_act[sidx]; M_blk[e][sidx].resize(na * na);
                const auto& pc = emaps[e].pair_codes[sidx];
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) M_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * D2 + pc[c]];
            }
        }
        std::array<std::vector<double>, 3> Wz_blk;
        for (int sidx = 0; sidx < 3; ++sidx) {
            int na = smaps[0].n_act[sidx]; Wz_blk[sidx].resize(na * na);
            const auto& ac = smaps[0].act_codes[sidx];
            for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) Wz_blk[sidx][r * na + c] = -0.25 * lWz19[ac[r] * D + ac[c]];
        }
        auto mv3 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            vy.assign(dim3, 0.0); std::vector<double> Xbuf, Ybuf;
            for (int e = 0; e < 4; ++e) for (int sidx = 0; sidx < 5; ++sidx) {
                int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps[e].idx_tab[sidx]; Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                for (int i = 0; i < na * ne; ++i) Xbuf[i] = vx[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, M_blk[e][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                for (int i = 0; i < na * ne; ++i) vy[tab[i]] += Ybuf[i];
            }
            for (int p = 0; p < 4; ++p) for (int sidx = 0; sidx < 3; ++sidx) {
                int na = smaps[p].n_act[sidx], ne = smaps[p].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = smaps[p].idx_tab[sidx]; Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                for (int i = 0; i < na * ne; ++i) Xbuf[i] = vx[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, Wz_blk[sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                for (int i = 0; i < na * ne; ++i) vy[tab[i]] += Ybuf[i];
            }
        };

        Mat256 Wz_tot = expand_Wz19_to_256(lWz19, pb);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) Wz_tot[i][j] += lWz256[i][j];
        SparseMat256 sm_Wz = SparseMat256::from_dense(Wz_tot);
        double h_cube = lal * h_tot;
        auto mv4 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            const int dim = static_cast<int>(sp16.states.size()); vy.assign(dim, 0.0);
            int nt = 8; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, lo, hi]() {
                    for (int k = lo; k < hi; ++k) {
                        uint32_t s = sp16.states[k]; double acc = 0.0;
                        { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                          for (const auto& [col, val] : sm_Wz.rows[p]) acc += 0.5 * val * vx[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                        { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                          for (const auto& [col, val] : sm_Wz.rows[p]) acc += 0.5 * val * vx[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                        if (std::abs(h_cube) > 1e-15) {
                            for (const auto& [u, w] : z_bonds) {
                                uint32_t mu = 1u << u, mw = 1u << w;
                                if (((s & mu) != 0) == ((s & mw) != 0)) acc += 0.25 * h_cube * vx[k];
                                else { acc -= 0.25 * h_cube * vx[k]; acc += 0.5 * h_cube * vx[sp16.state_to_idx[s ^ mu ^ mw]]; }
                            }
                        }
                        if (std::abs(lcp) > 1e-15) {
                            for (auto& zp : z_pairs) acc -= lcp * apply_pt_pair(s, zp[0], zp[1], vx);
                        }
                        vy[k] = acc;
                    }
                });
            }
            for (auto& th : ts) th.join();
        };

        std::array<RitzResult, 6> out;
        for (int Se = 0; Se < 3; ++Se)
            out[Se] = lanczos_vec(sp_env[Se].dim, Se == 0 ? &sp_env[0].phi_d : nullptr, -1, make_mv1(Se), max_it, n_keep, wv[Se].empty() ? nullptr : &wv[Se], seed + Se);
        out[3] = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv2, max_it, n_keep, wv[3].empty() ? nullptr : &wv[3], seed + 3);
        out[4] = lanczos_vec(dim3, nullptr, zero3, mv3, max_it, n_keep, wv[4].empty() ? nullptr : &wv[4], seed + 4);
        out[5] = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv4, max_it, n_keep, wv[5].empty() ? nullptr : &wv[5], seed + 5);
        return out;
    };

    auto save_state = [&](const std::string& fname, const std::vector<double>& x) {
        Mat256 sO4, sWP, sWB, sWz256; Op12 sO6, sW6; sO6.init(pt12); sW6.init(pt12);
        std::vector<double> sM, sWz19; double scv = 0.0, sal = 0.0, scp = 0.0;
        unpack(x, sO4, sWP, sWB, sWz256, sM, sWz19, sO6, sW6, scv, sal, scp);
        std::ofstream fout(fname, std::ios::binary);
        fout.write(reinterpret_cast<const char*>(&g_test), sizeof(double));
        fout.write(reinterpret_cast<const char*>(&h_tot), sizeof(double));
        fout.write(reinterpret_cast<const char*>(&scv), sizeof(double));
        fout.write(reinterpret_cast<const char*>(&sal), sizeof(double));
        fout.write(reinterpret_cast<const char*>(&scp), sizeof(double));
        fout.write(reinterpret_cast<const char*>(pb.V.data()), d_eff * 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(sO4[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(sWP[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(sWB[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(sWz256[i].data()), 256 * sizeof(double));
        fout.write(reinterpret_cast<const char*>(sM.data()), D4 * sizeof(double));
        fout.write(reinterpret_cast<const char*>(sWz19.data()), D2 * sizeof(double));
        for (int pc = 0; pc <= 12; ++pc) fout.write(reinterpret_cast<const char*>(sO6.blk[pc].data()), sO6.blk[pc].size() * sizeof(double));
        for (int pc = 0; pc <= 12; ++pc) fout.write(reinterpret_cast<const char*>(sW6.blk[pc].data()), sW6.blk[pc].size() * sizeof(double));
    };

    std::cout << "\n=== PHASE 33A: HYBRID Diamond11 + Cube8_3D + W_6 + RDM-RG19 (g=" << g_test << ", h=" << h_tot << ") ===" << std::endl;
    std::array<std::vector<double>, 6> wv;
    auto res0 = eval_oracle(theta_c, wv, 70, 4, 31415926535ULL);
    for (int k = 0; k < 6; ++k) wv[k] = res0[k].vecs[0];
    double f_c = res0[0].lam_min; for (int k = 1; k < 6; ++k) f_c = std::min(f_c, res0[k].lam_min);
    std::cout << "  init: S0=" << std::scientific << std::setprecision(3) << res0[0].lam_min
              << " S1=" << res0[1].lam_min << " S2=" << res0[2].lam_min
              << " L2=" << res0[3].lam_min << " L3=" << res0[4].lam_min << " C8=" << res0[5].lam_min
              << " f_c=" << f_c << " al=" << std::fixed << std::setprecision(3) << (ALPHA_SCALE*theta_c[off_AL])
              << " cv0=" << (CV_SCALE*theta_c[off_CV]) << " cp=" << (CP_SCALE*theta_c[off_CP]) << std::endl;

    std::vector<Cut> bundle;
    auto add_cuts_from = [&](const std::vector<double>& x_eval, const std::array<RitzResult, 6>& res, double ref_min) {
        for (int k = 0; k < 6; ++k) {
            for (size_t r = 0; r < res[k].evals.size(); ++r) {
                if (r == 0 || res[k].evals[r] < ref_min + 0.015) {
                    if (r > 0 && bundle.size() > 76) continue;
                    Cut ct;
                    if (k < 3) ct.g = grad_L1_Se(k, res[k].vecs[r]);
                    else if (k == 3) ct.g = grad_L2(res[k].vecs[r]);
                    else if (k == 4) ct.g = grad_L3(res[k].vecs[r]);
                    else ct.g = grad_L4(res[k].vecs[r]);
                    double gx = cblas_ddot(static_cast<int>(N_P), ct.g.data(), 1, x_eval.data(), 1);
                    ct.c = res[k].evals[r] - gx;
                    bundle.push_back(std::move(ct));
                }
            }
        }
    };
    add_cuts_from(theta_c, res0, f_c);

    double mu = 8.0, last_saved = f_c;
    int consec_null = 0;
    for (int it = 1; it <= 120; ++it) {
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

        if (delta_model < 5e-6 && mu < 200.0) {
            std::cout << "  [CONVERGED] it=" << it << " f_c=" << std::scientific << f_c << " dm=" << delta_model << std::fixed << std::endl;
            break;
        }

        std::vector<double> theta_cand = theta_c;
        cblas_daxpy(static_cast<int>(N_P), 1.0 / mu, g_agg.data(), 1, theta_cand.data(), 1);
        uint64_t seed_it = 31415926535ULL + 1000003ULL * it;
        auto res = eval_oracle(theta_cand, wv, 70, 4, seed_it);
        double f_new = res[0].lam_min; for (int k = 1; k < 6; ++k) f_new = std::min(f_new, res[k].lam_min);
        double gain = f_new - f_c;
        bool serious = (gain >= 0.10 * delta_model);

        if (serious) {
            theta_c = std::move(theta_cand);
            f_c = f_new;
            for (int k = 0; k < 6; ++k) wv[k] = res[k].vecs[0];
            consec_null = 0;
            if (gain > 0.35 * delta_model) mu = std::max(0.5, mu * 0.72);
            if (f_c > last_saved + 2e-4) { save_state("hybrid33a_3d_best.bin", theta_c); last_saved = f_c; }
        } else {
            consec_null++;
            if (consec_null >= 3) { mu = std::min(250.0, mu * 1.5); consec_null = 0; }
        }

        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  it " << std::setw(3) << it << (serious ? " [SER]" : " [nul]")
                  << " S0=" << std::scientific << std::setprecision(3) << res[0].lam_min
                  << " S1=" << res[1].lam_min << " S2=" << res[2].lam_min
                  << " L2=" << res[3].lam_min << " L3=" << res[4].lam_min << " C8=" << res[5].lam_min
                  << " f_c=" << f_c << " dm=" << delta_model
                  << " al=" << std::fixed << std::setprecision(3) << (ALPHA_SCALE*theta_c[off_AL])
                  << " cv=" << (CV_SCALE*theta_c[off_CV]) << " cp=" << (CP_SCALE*theta_c[off_CP])
                  << " mu=" << std::setprecision(1) << mu << " (t=" << el << "s)" << std::endl;

        if (bundle.size() >= 88) {
            std::vector<int> ord(B); std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int i, int j) {
                bool ai = alpha_qp[i] > 1e-6, aj = alpha_qp[j] > 1e-6;
                if (ai != aj) return ai > aj;
                return e[i] < e[j];
            });
            std::vector<Cut> nb; nb.reserve(56);
            nb.push_back({c_agg, std::move(g_agg)});
            for (int k = 0; k < std::min(B, 50); ++k) nb.push_back(std::move(bundle[ord[k]]));
            bundle = std::move(nb);
        }
        add_cuts_from(serious ? theta_c : theta_cand, res, f_new);

        if (f_c > 2e-4) {
            std::array<std::vector<double>, 6> dummy;
            auto vc = eval_oracle(theta_c, dummy, 95, 2, 987654321ULL);
            double vc_min = vc[0].lam_min; for (int k = 1; k < 6; ++k) vc_min = std::min(vc_min, vc[k].lam_min);
            if (vc_min > 1e-4) {
                save_state("hybrid33a_3d_positive_630_090.bin", theta_c);
                std::cout << "  >>> CONFIRMED 3D HYBRID D11+CUBE8+RDM19 COLD-95 POSITIVE AT (0.630, 0.090)!! "
                          << "(S0=" << std::scientific << vc[0].lam_min << ", S1=" << vc[1].lam_min
                          << ", S2=" << vc[2].lam_min << ", L2=" << vc[3].lam_min
                          << ", L3=" << vc[4].lam_min << ", C8=" << vc[5].lam_min << ") <<<" << std::endl;
                break;
            }
        }
    }
    save_state("hybrid33a_3d_best.bin", theta_c);
    std::cout << "  [FINAL] phase33a best f_c=" << std::scientific << f_c << std::endl;
    return 0;
}
