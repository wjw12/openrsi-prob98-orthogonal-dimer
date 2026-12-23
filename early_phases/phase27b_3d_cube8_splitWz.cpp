// Problem 98 Phase 27B: Exact 4-Cluster 3D RG with Split W_z = W_z16 (from L3) + W_z256 (from L1)!
//   L1 = C_diamond9 (pure 2D, 9 dimers = 18 spins, -0.25*(W_P + W_z256) on sqs[0])
//   L2 = Rect2x4    (pure 2D, 8 dimers = 16 spins, +0.25*W_P(A,B) + W_B(mid) + W_6 - M2_H)
//   L3 = SuperPlaq4x4 (2D RG D=16, 4 plaquettes: 0.5*sum_e M2(e) - 0.25*sum_p W_z16(p))
//   L4 = Cube8_3D   (exact 3D vertical pair of Plaq4s, 8 dimers = 16 spins:
//                    0.5*(W_z16^full + W_z256)(A) + 0.5*(W_z16^full + W_z256)(B) + h * sum_{d=0}^3 T_{A,d}.T_{B,d})
//
// Exact zero-sum identity on every even periodic 3D box (Lx, Ly, Lz) >= (4, 4, 2):
//   L1 + L2 + L3 + L4 = H_3D(g, h)  IDENTICALLY!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase27b_3d_cube8_splitWz.cpp -o phase27b_3d_cube8_splitWz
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
                if (b0) ns |= (1 << (2*d));
                if (b1) ns |= (1 << (2*d+1));
            }
            r90[s] = ns;
        }
        for (int s = 0; s < 256; ++s) r180[s] = r90[r90[s]];
        for (int s = 0; s < 256; ++s) r270[s] = r90[r180[s]];
    }
    Mat256 project_su2(const Mat256& Min) const {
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

struct Rect6Map {
    double sign = 1.0;
    struct Slice { int pc, na, ne; std::vector<int> tab; };
    std::vector<Slice> slices;
    void init(const Sz0Space& sp, const PopTable& pt12, const PopTable& pt_env,
              const std::array<std::pair<int, int>, 6>& rect, double sgn) {
        sign = sgn;
        int nb = sp.n_spins, n_env = nb - 12, half = nb / 2;
        std::array<int, 12> act_bits{}; std::vector<bool> used(nb, false);
        for (int d = 0; d < 6; ++d) {
            int id = rect[d].first, fl = rect[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0); act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::vector<int> env_bits;
        for (int b = 0; b < nb; ++b) if (!used[b]) env_bits.push_back(b);
        for (int pc = std::max(0, half - n_env); pc <= std::min(12, half); ++pc) {
            int epc = half - pc;
            Slice sl; sl.pc = pc;
            sl.na = static_cast<int>(pt12.states_by_pc[pc].size());
            sl.ne = static_cast<int>(pt_env.states_by_pc[epc].size());
            sl.tab.resize(sl.na * sl.ne);
            for (int a = 0; a < sl.na; ++a) {
                int as = pt12.states_by_pc[pc][a]; uint32_t base_a = 0;
                for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                for (int e = 0; e < sl.ne; ++e) {
                    int es = pt_env.states_by_pc[epc][e]; uint32_t s_all = base_a;
                    for (int b = 0; b < n_env; ++b) if ((es >> b) & 1) s_all |= (1u << env_bits[b]);
                    sl.tab[a * sl.ne + e] = sp.state_to_idx[s_all];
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
                              int max_iter = 55, int n_keep = 6,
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
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.05 * q0[i];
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
    for (int i = 0; i < m; ++i) { T[i * m + i] = alphas[i]; if (i + 1 < m) T[i * m + (i + 1)] = T[(i + 1) * m + i] = betas[i]; }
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

struct Plaq4Basis {
    static constexpr int d_eff = 15, D = 16;
    std::vector<double> V; // 15 x 256
    Mat256 H_plaq;
    std::array<int, 16> sz16{}, s_val16{};
    std::array<std::vector<double>, 3> S16;
    std::vector<double> R90_16;
    std::array<std::vector<int>, 9> st_idx_pc;
    std::array<std::vector<double>, 9> V_pc;

    void init(double g, const PopTable& pt8, const std::array<int, 256>& r90) {
        H_plaq = mat256_zero();
        for (int d = 0; d < 4; ++d) {
            Mat256 pt = mat256_sdot(2*d, 2*d+1);
            for (int i = 0; i < 256; ++i) { pt[i][i] += 0.75; for (int j = 0; j < 256; ++j) H_plaq[i][j] += pt[i][j]; }
        }
        int tris[4][2] = {{1, 1}, {3, 2}, {4, 3}, {6, 0}};
        for (auto& tr : tris) {
            Mat256 m1 = mat256_sdot(tr[0], 2*tr[1]), m2 = mat256_sdot(tr[0], 2*tr[1]+1);
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_plaq[i][j] += g * (m1[i][j] + m2[i][j]);
        }
        struct St { double e; int pc; std::vector<double> v; };
        std::vector<St> all;
        for (int pc = 0; pc <= 8; ++pc) {
            const auto& st = pt8.states_by_pc[pc]; int n = static_cast<int>(st.size());
            std::vector<double> A(n * n);
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A[j * n + i] = H_plaq[st[i]][st[j]];
            std::vector<double> w(n); char jobz = 'V', uplo = 'U'; __LAPACK_int N = n, lwork = -1, info = 0; double wkopt = 0;
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
            lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
            for (int k = 0; k < n; ++k) {
                std::vector<double> fv(256, 0.0);
                for (int i = 0; i < n; ++i) fv[st[i]] = A[k * n + i];
                all.push_back({w[k], pc, std::move(fv)});
            }
        }
        std::sort(all.begin(), all.end(), [](const St& a, const St& b) {
            if (std::abs(a.e - b.e) > 1e-8) return a.e < b.e;
            return a.pc < b.pc;
        });
        assert(all[d_eff].e - all[d_eff - 1].e > 1e-4);
        V.assign(d_eff * 256, 0.0);
        for (int pc = 0; pc <= 8; ++pc) st_idx_pc[pc].clear();
        for (int k = 0; k < d_eff; ++k) {
            sz16[k] = all[k].pc - 4;
            for (int s = 0; s < 256; ++s) V[k * 256 + s] = all[k].v[s];
            st_idx_pc[all[k].pc].push_back(k);
        }
        sz16[d_eff] = 0;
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
            S16[tp].assign(D * D, 0.0);
            for (int i = 0; i < d_eff; ++i) for (int j = 0; j < d_eff; ++j) S16[tp][i * D + j] = eig[i * d_eff + j];
        }
        std::vector<double> S2(D * D, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, D, D, 1.0, S16[2].data(), D, S16[1].data(), D, 0.0, S2.data(), D);
        for (int k = 0; k < d_eff; ++k) {
            double s2 = S2[k * D + k] + sz16[k] * (sz16[k] + 1.0);
            s_val16[k] = static_cast<int>(std::round(0.5 * (-1.0 + std::sqrt(1.0 + 4.0 * std::max(0.0, s2)))));
        }
        s_val16[d_eff] = -1;

        R90_16.assign(D * D, 0.0);
        for (int a = 0; a < d_eff; ++a) for (int b = 0; b < d_eff; ++b) {
            double s = 0.0;
            for (int x = 0; x < 256; ++x) s += V[a * 256 + r90[x]] * V[b * 256 + x];
            R90_16[a * D + b] = s;
        }
        R90_16[d_eff * D + d_eff] = 1.0;
    }
};

struct SU2Proj16 {
    std::array<int, 2> mults{};
    std::array<std::vector<std::vector<double>>, 2> U;
    std::vector<double> R90;
    void init(const Plaq4Basis& pb) {
        R90 = pb.R90_16;
        const int d = 15;
        std::vector<double> Sp(d * d, 0.0), Sm(d * d, 0.0), S2(d * d, 0.0);
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
            Sp[r * d + c] = pb.S16[1][r * 16 + c];
            Sm[r * d + c] = pb.S16[2][r * 16 + c];
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, d, d, 1.0, Sm.data(), d, Sp.data(), d, 0.0, S2.data(), d);
        for (int r = 0; r < d; ++r) S2[r * d + r] += pb.sz16[r] * (pb.sz16[r] + 1.0);
        for (int S = 0; S <= 1; ++S) {
            std::vector<int> hw_idx;
            for (int r = 0; r < d; ++r) if (pb.sz16[r] == S) hw_idx.push_back(r);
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
    void project(std::vector<double>& W16) const {
        const int d = 15;
        std::vector<double> B(d * d, 0.0);
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c)
            B[r * d + c] = 0.5 * (W16[r * 16 + c] + W16[c * 16 + r]);
        std::vector<double> out(d * d, 0.0), tmp, OS;
        for (int S = 0; S <= 1; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
            OS.assign(mult * mult, 0.0); tmp.resize(mult * d);
            for (int M = -S; M <= S; ++M) {
                const double* Usm = U[S][M + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, d, 1.0, Usm, d, B.data(), d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d, 1.0 / nM, tmp.data(), d, Usm, d, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b)
                OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int M = -S; M <= S; ++M) {
                const double* Usm = U[S][M + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, mult, 1.0, OS.data(), mult, Usm, d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, mult, 1.0, Usm, d, tmp.data(), d, 1.0, out.data(), d);
            }
        }
        double wQ = W16[15 * 16 + 15];
        W16.assign(256, 0.0);
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) W16[r * 16 + c] = out[r * d + c];
        W16[15 * 16 + 15] = wQ;
        std::vector<double> cur = W16, sum = W16, t1(256), t2(256);
        for (int k = 1; k < 4; ++k) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 16, 16, 16, 1.0, R90.data(), 16, cur.data(), 16, 0.0, t1.data(), 16);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 16, 16, 16, 1.0, t1.data(), 16, R90.data(), 16, 0.0, t2.data(), 16);
            cur = t2;
            for (int i = 0; i < 256; ++i) sum[i] += cur[i];
        }
        for (int i = 0; i < 256; ++i) W16[i] = 0.25 * sum[i];
        for (int i = 0; i < 15; ++i) W16[i * 16 + 15] = W16[15 * 16 + i] = W16[i] = W16[i * 16] = 0.0;
    }
};

struct SU2Proj256 {
    int dim; std::vector<int> idx_map;
    std::array<int, 3> mults{};
    std::array<std::vector<std::vector<double>>, 3> U;
    void init(int btype, const std::array<int, 16>& sz16, const std::array<std::vector<double>, 3>& S16) {
        idx_map.clear();
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j)
            if (((i == 15 ? 2 : 0) + (j == 15 ? 1 : 0)) == btype) idx_map.push_back(i * 16 + j);
        dim = static_cast<int>(idx_map.size());
        std::vector<int> szt(dim);
        for (int k = 0; k < dim; ++k) szt[k] = sz16[idx_map[k] / 16] + sz16[idx_map[k] % 16];
        std::vector<double> Sp(dim * dim, 0.0), Sm(dim * dim, 0.0), S2(dim * dim, 0.0);
        for (int r = 0; r < dim; ++r) {
            int i1 = idx_map[r] / 16, j1 = idx_map[r] % 16;
            for (int c = 0; c < dim; ++c) {
                int i2 = idx_map[c] / 16, j2 = idx_map[c] % 16;
                double vp = 0.0, vm = 0.0;
                if (j1 == j2) { vp += S16[1][i1 * 16 + i2]; vm += S16[2][i1 * 16 + i2]; }
                if (i1 == i2) { vp += S16[1][j1 * 16 + j2]; vm += S16[2][j1 * 16 + j2]; }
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
    void project(std::vector<double>& M256, bool zero_00) const {
        std::vector<double> B(dim * dim, 0.0);
        for (int r = 0; r < dim; ++r) for (int c = 0; c < dim; ++c)
            B[r * dim + c] = 0.5 * (M256[idx_map[r] * 256 + idx_map[c]] + M256[idx_map[c] * 256 + idx_map[r]]);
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
            M256[idx_map[r] * 256 + idx_map[c]] = out[r * dim + c];
    }
};

static Mat256 expand_Wz_to_256(const std::vector<double>& W16, const Plaq4Basis& pb) {
    const int d = 15;
    std::vector<double> Wpp(d * d, 0.0), tmp(d * 256, 0.0), M(256 * 256, 0.0);
    double wQ = W16[15 * 16 + 15];
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j)
        Wpp[i * d + j] = W16[i * 16 + j] - (i == j ? wQ : 0.0);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, 256, d, 1.0, Wpp.data(), d, pb.V.data(), 256, 0.0, tmp.data(), 256);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, d, 1.0, pb.V.data(), 256, tmp.data(), 256, 0.0, M.data(), 256);
    Mat256 out = mat256_zero();
    for (int i = 0; i < 256; ++i) {
        M[i * 256 + i] += wQ;
        for (int j = 0; j < 256; ++j) out[i][j] = M[i * 256 + j];
    }
    return out;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    PopTable pt12(12), pt8(8), pt6(6), pt4(4);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);
    Sz0Space sp18(18), sp16(16);

    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
    r2x4_A.init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    r2x4_B.init({{{4,0}, {5,0}, {6,0}, {7,0}}});
    r2x4_mid.init({{{4,1}, {1,0}, {2,1}, {7,0}}});

    std::vector<std::pair<int, int>> z_bonds;
    const int z_pairs[4][2] = {{0, 4}, {1, 7}, {2, 6}, {3, 5}};
    for (auto& zp : z_pairs)
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b)
            z_bonds.emplace_back(2 * zp[0] + a, 2 * zp[1] + b);

    std::array<Rect6Map, 4> rects1;
    rects1[0].init(sp18, pt12, pt6, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
    rects1[1].init(sp18, pt12, pt6, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
    rects1[2].init(sp18, pt12, pt6, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
    rects1[3].init(sp18, pt12, pt6, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);

    std::array<Rect6Map, 2> rects2_w6;
    rects2_w6[0].init(sp16, pt12, pt4, {{{1,0},{4,0},{5,0},{2,0},{7,0},{6,0}}}, +1.0);
    rects2_w6[1].init(sp16, pt12, pt4, {{{7,1},{2,1},{3,1},{4,1},{1,1},{0,1}}}, +1.0);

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
            for (int b = 0; b < r2x4_nB[pcA]; ++b) {
                uint32_t sB = pt8.states_by_pc[pcB][b];
                r2x4_tab[pcA][a * r2x4_nB[pcA] + b] = sp16.state_to_idx[sA | (sB << 8)];
            }
        }
    }

    Plaq4Basis pb; pb.init(0.650, pt8, proj8.r90);
    const int D = Plaq4Basis::D;
    SU2Proj16 proj16; proj16.init(pb);
    std::array<SU2Proj256, 4> projM;
    for (int bt = 0; bt < 4; ++bt) projM[bt].init(bt, pb.sz16, pb.S16);
    auto project_M256 = [&](std::vector<double>& M) {
        for (int r = 0; r < 256; ++r) {
            int btr = (r / 16 == 15 ? 2 : 0) + (r % 16 == 15 ? 1 : 0);
            for (int c = 0; c < 256; ++c) {
                int btc = (c / 16 == 15 ? 2 : 0) + (c % 16 == 15 ? 1 : 0);
                if (btr != btc) M[r * 256 + c] = 0.0;
            }
        }
        for (int bt = 0; bt < 4; ++bt) projM[bt].project(M, bt == 0);
    };

    std::vector<std::array<uint8_t, 4>> st3; st3.reserve(20000);
    std::vector<int> map3(65536, -1);
    for (int b0 = 0; b0 < D; ++b0) for (int b1 = 0; b1 < D; ++b1)
    for (int b2 = 0; b2 < D; ++b2) for (int b3 = 0; b3 < D; ++b3) {
        if (pb.sz16[b0] + pb.sz16[b1] + pb.sz16[b2] + pb.sz16[b3] == 0) {
            int code = (((b0 * 16 + b1) * 16 + b2) * 16 + b3);
            map3[code] = static_cast<int>(st3.size());
            st3.push_back({(uint8_t)b0, (uint8_t)b1, (uint8_t)b2, (uint8_t)b3});
        }
    }
    int dim3 = static_cast<int>(st3.size()), zero3 = map3[0];

    const int edge_u[4] = {0, 2, 0, 1}, edge_v[4] = {1, 3, 2, 3}, edge_tp[4] = {0, 0, 1, 1};
    struct EdgeMapL3 {
        std::array<std::vector<int>, 5> idx_tab, pair_codes;
        std::array<int, 5> n_act{}, n_env{};
    };
    std::array<EdgeMapL3, 4> emaps;
    for (int e = 0; e < 4; ++e) {
        int u = edge_u[e], v = edge_v[e];
        std::array<int, 2> env_pos{}; int ep = 0;
        for (int p = 0; p < 4; ++p) if (p != u && p != v) env_pos[ep++] = p;
        for (int sp = -2; sp <= 2; ++sp) {
            int sidx = sp + 2;
            std::vector<std::pair<int, int>> act, env;
            for (int a = 0; a < D; ++a) for (int b = 0; b < D; ++b) {
                if (pb.sz16[a] + pb.sz16[b] == sp) act.emplace_back(a, b);
                if (pb.sz16[a] + pb.sz16[b] == -sp) env.emplace_back(a, b);
            }
            emaps[e].n_act[sidx] = static_cast<int>(act.size());
            emaps[e].n_env[sidx] = static_cast<int>(env.size());
            emaps[e].pair_codes[sidx].resize(act.size());
            for (size_t a = 0; a < act.size(); ++a) emaps[e].pair_codes[sidx][a] = act[a].first * D + act[a].second;
            emaps[e].idx_tab[sidx].resize(act.size() * env.size());
            for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                int cfg[4]; cfg[u] = act[a].first; cfg[v] = act[a].second;
                cfg[env_pos[0]] = env[b].first; cfg[env_pos[1]] = env[b].second;
                emaps[e].idx_tab[sidx][a * env.size() + b] = map3[(((cfg[0]*16+cfg[1])*16+cfg[2])*16+cfg[3])];
            }
        }
    }

    struct SiteMapL3 {
        std::array<std::vector<int>, 3> idx_tab, act_codes;
        std::array<int, 3> n_act{}, n_env{};
    };
    std::array<SiteMapL3, 4> smaps;
    for (int p = 0; p < 4; ++p) {
        std::array<int, 3> env_pos{}; int ep = 0;
        for (int q = 0; q < 4; ++q) if (q != p) env_pos[ep++] = q;
        for (int sp = -1; sp <= 1; ++sp) {
            int sidx = sp + 1;
            std::vector<int> act;
            for (int a = 0; a < D; ++a) if (pb.sz16[a] == sp) act.push_back(a);
            std::vector<std::array<int, 3>> env;
            for (int e0 = 0; e0 < D; ++e0) for (int e1 = 0; e1 < D; ++e1) for (int e2 = 0; e2 < D; ++e2)
                if (pb.sz16[e0] + pb.sz16[e1] + pb.sz16[e2] == -sp) env.push_back({e0, e1, e2});
            smaps[p].n_act[sidx] = static_cast<int>(act.size());
            smaps[p].n_env[sidx] = static_cast<int>(env.size());
            smaps[p].act_codes[sidx] = act;
            smaps[p].idx_tab[sidx].resize(act.size() * env.size());
            for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                int cfg[4]; cfg[p] = act[a];
                cfg[env_pos[0]] = env[b][0]; cfg[env_pos[1]] = env[b][1]; cfg[env_pos[2]] = env[b][2];
                smaps[p].idx_tab[sidx][a * env.size() + b] = map3[(((cfg[0]*16+cfg[1])*16+cfg[2])*16+cfg[3])];
            }
        }
    }

    std::vector<double> R90_2(256 * 256, 0.0);
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j)
        for (int k = 0; k < 16; ++k) for (int l = 0; l < 16; ++l)
            R90_2[(i * 16 + j) * 256 + (k * 16 + l)] = pb.R90_16[i * 16 + k] * pb.R90_16[j * 16 + l];

    std::vector<std::pair<int,int>> pp_sz0;
    for (int a = 0; a < 15; ++a) for (int b = 0; b < 15; ++b)
        if (pb.sz16[a] + pb.sz16[b] == 0) pp_sz0.emplace_back(a, b);
    int n_pp0 = static_cast<int>(pp_sz0.size());
    std::array<std::vector<int>, 9> pp_slot_of_ab;
    for (int pcA = 0; pcA <= 8; ++pcA) {
        int pcB = 8 - pcA;
        int na = static_cast<int>(pb.st_idx_pc[pcA].size()), nb = static_cast<int>(pb.st_idx_pc[pcB].size());
        pp_slot_of_ab[pcA].resize(na * nb);
        for (int ia = 0; ia < na; ++ia) for (int ib = 0; ib < nb; ++ib) {
            int a = pb.st_idx_pc[pcA][ia], b = pb.st_idx_pc[pcB][ib];
            int pos = -1;
            for (int k = 0; k < n_pp0; ++k) if (pp_sz0[k].first == a && pp_sz0[k].second == b) { pos = k; break; }
            pp_slot_of_ab[pcA][ia * nb + ib] = pos;
        }
    }

    // Load 2D warm-start from rg16_2d_best.bin
    Mat256 O4 = mat256_zero(), W_P = mat256_zero(), W_B = mat256_zero(), W_z256 = mat256_zero();
    Op12 O6, W6; O6.init(pt12); W6.init(pt12);
    std::vector<double> M2_H(65536, 0.0);
    std::vector<double> W_z16(256, 0.0);
    {
        std::ifstream fin("rg16_2d_best.bin", std::ios::binary); assert(fin.good());
        double g_saved = 0; fin.read(reinterpret_cast<char*>(&g_saved), sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_P[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_B[i].data()), 256 * sizeof(double));
        fin.read(reinterpret_cast<char*>(M2_H.data()), 65536 * sizeof(double));
        for (int pc = 0; pc <= 12; ++pc) fin.read(reinterpret_cast<char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
        std::cout << "Loaded 2D warm-start from rg16_2d_best.bin (g=" << g_saved << ")" << std::endl;
    }

    // Smart initialization:
    // W_z256 = 0.20 * P_Q * H_plaq * P_Q  (handles high-spin S=2,3,4 in Q directly from L1!)
    // W_z16  = diag(0, w0=0.05 on S=0 exc, w1=0.22 on S=1 triplets, wQ=0.0) (handled by L3!)
    {
        std::vector<double> P_P(65536, 0.0), P_Q(65536, 0.0), Hflat(65536, 0.0), t1(65536, 0.0), t2(65536, 0.0);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, 15, 1.0, pb.V.data(), 256, pb.V.data(), 256, 0.0, P_P.data(), 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            P_Q[i * 256 + j] = (i == j ? 1.0 : 0.0) - P_P[i * 256 + j];
            Hflat[i * 256 + j] = pb.H_plaq[i][j];
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, P_Q.data(), 256, Hflat.data(), 256, 0.0, t1.data(), 256);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 0.22, t1.data(), 256, P_Q.data(), 256, 0.0, t2.data(), 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) W_z256[i][j] = t2[i * 256 + j];
        W_z256 = proj8.project_c4_sym(W_z256);
        for (int k = 1; k < 15; ++k) W_z16[k * 16 + k] = (pb.s_val16[k] == 0) ? 0.05 : 0.22;
        W_z16[15 * 16 + 15] = 0.0;
        proj16.project(W_z16);
    }

    static std::array<std::vector<int>, 9> pop8;
    for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p);

    const double h_tot = 0.090;
    for (double g_test : {0.630, 0.635, 0.640}) {
        std::cout << "\n=== PHASE 27B: 3D EXACT 4-CLUSTER RG (SPLIT W_z16 + W_z256) g=" << g_test << ", h=" << h_tot << " ===" << std::endl;
        Mat256 vel4 = mat256_zero(), velWP = mat256_zero(), velWB = mat256_zero(), velWz256 = mat256_zero();
        Mat256 best_O4 = O4, best_WP = W_P, best_WB = W_B, best_Wz256 = W_z256;
        Op12 vel6 = O6, velW6 = W6; vel6.zero(); velW6.zero();
        Op12 best_O6 = O6, best_W6 = W6;
        std::vector<double> velM(65536, 0.0), best_M = M2_H;
        std::vector<double> velWz16(256, 0.0), best_Wz16 = W_z16;
        double best_min = -1e9, lr = 0.012;
        int no_imp = 0;
        std::vector<double> wv1, wv2, wv3, wv4;

        for (int step = 1; step <= 600; ++step) {
            // L1: C_diamond9 (pure 2D, -0.25*(W_P + W_z256) on sqs[0])
            Mat256 M_sq[4];
            for (int q = 0; q < 4; ++q)
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                    M_sq[q][i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + O4[i][j];
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                M_sq[0][i][j] -= 0.25 * (W_P[i][j] + W_z256[i][j]);
                M_sq[2][i][j] -= 0.25 * W_B[i][j];
                M_sq[3][i][j] -= 0.25 * W_B[i][j];
            }
            SparseMat256 sm_sq[4];
            for (int q = 0; q < 4; ++q) sm_sq[q] = SparseMat256::from_dense(M_sq[q]);

            Op12 R1_0 = O6, R1_2 = O6;
            for (int pc = 0; pc <= 12; ++pc) {
                for (size_t i = 0; i < O6.blk[pc].size(); ++i) {
                    R1_0.blk[pc][i] = +O6.blk[pc][i] - 0.5 * W6.blk[pc][i];
                    R1_2.blk[pc][i] = -O6.blk[pc][i] - 0.5 * W6.blk[pc][i];
                }
            }

            auto mv1 = [&](const std::vector<double>& x, std::vector<double>& y) {
                const int dim = static_cast<int>(sp18.states.size());
                y.assign(dim, 0.0);
                int nt = 10; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, lo, hi]() {
                        for (int k = lo; k < hi; ++k) {
                            uint32_t s = sp18.states[k]; double acc = 0.0;
                            for (int q = 0; q < 4; ++q) {
                                int p = sqs[q].extract(s); uint32_t base = s & sqs[q].mask_clear;
                                for (const auto& [col, val] : sm_sq[q].rows[p])
                                    acc += val * x[sp18.state_to_idx[base | sqs[q].scatter[col]]];
                            }
                            y[k] = acc;
                        }
                    });
                }
                for (auto& th : ts) th.join();
                std::vector<double> Xbuf, Ybuf;
                for (int r = 0; r < 4; ++r) {
                    const Op12& op = (r == 0) ? R1_0 : (r == 2 ? R1_2 : O6);
                    double sgn = (r == 0 || r == 2) ? 1.0 : rects1[r].sign;
                    for (const auto& sl : rects1[r].slices) {
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = x[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, sgn,
                                    op.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) y[sl.tab[i]] += Ybuf[i];
                    }
                }
            };

            // L2: Rect2x4 (pure 2D)
            SparseMat256 sm_WP = SparseMat256::from_dense(W_P);
            SparseMat256 sm_WB = SparseMat256::from_dense(W_B);
            std::vector<double> M_PP0(n_pp0 * n_pp0, 0.0);
            for (int r = 0; r < n_pp0; ++r) for (int c = 0; c < n_pp0; ++c)
                M_PP0[r * n_pp0 + c] = M2_H[(pp_sz0[r].first * 16 + pp_sz0[r].second) * 256 + (pp_sz0[c].first * 16 + pp_sz0[c].second)];
            std::array<std::vector<double>, 9> M_PQ_pc, M_QP_pc;
            for (int pc = 0; pc <= 8; ++pc) {
                int na = static_cast<int>(pb.st_idx_pc[pc].size());
                M_PQ_pc[pc].assign(na * na, 0.0); M_QP_pc[pc].assign(na * na, 0.0);
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) {
                    int ir = pb.st_idx_pc[pc][r], ic = pb.st_idx_pc[pc][c];
                    M_PQ_pc[pc][r * na + c] = M2_H[(ir * 16 + 15) * 256 + (ic * 16 + 15)];
                    M_QP_pc[pc][r * na + c] = M2_H[(15 * 16 + ir) * 256 + (15 * 16 + ic)];
                }
            }
            double mQQ = M2_H[255 * 256 + 255];

            auto mv2 = [&](const std::vector<double>& x, std::vector<double>& y) {
                const int dim = static_cast<int>(sp16.states.size());
                y.assign(dim, 0.0);
                int nt = 8; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, lo, hi]() {
                        for (int k = lo; k < hi; ++k) {
                            uint32_t s = sp16.states[k]; double acc = 0.0;
                            { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                              for (const auto& [col, val] : sm_WP.rows[p]) acc += 0.25 * val * x[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                            { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                              for (const auto& [col, val] : sm_WP.rows[p]) acc += 0.25 * val * x[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                            { int p = r2x4_mid.extract(s); uint32_t base = s & r2x4_mid.mask_clear;
                              for (const auto& [col, val] : sm_WB.rows[p]) acc += val * x[sp16.state_to_idx[base | r2x4_mid.scatter[col]]]; }
                            y[k] = acc;
                        }
                    });
                }
                for (auto& th : ts) th.join();
                std::vector<double> Xbuf, Ybuf;
                for (int r = 0; r < 2; ++r) {
                    for (const auto& sl : rects2_w6[r].slices) {
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = x[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0,
                                    W6.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) y[sl.tab[i]] += Ybuf[i];
                    }
                }
                std::vector<double> x_pp0(n_pp0, 0.0), y_pp0(n_pp0, 0.0);
                std::array<std::vector<double>, 9> Xblk, Xpp, Xpq, Xqp;
                for (int pcA = 0; pcA <= 8; ++pcA) {
                    int pcB = 8 - pcA;
                    int nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
                    int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
                    Xblk[pcA].resize(nA * nB);
                    for (int i = 0; i < nA * nB; ++i) Xblk[pcA][i] = x[r2x4_tab[pcA][i]];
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
                    int pcB = 8 - pcA;
                    int nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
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
                    for (int i = 0; i < nA * nB; ++i) y[r2x4_tab[pcA][i]] -= Yblk[i];
                }
            };

            // L3: SuperPlaq4x4 = 0.5*sum_e M2(e) - 0.25*sum_p W_z16(p)
            std::vector<double> tmpR(65536, 0.0), M2_V(65536, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, R90_2.data(), 256, M2_H.data(), 256, 0.0, tmpR.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 256, 256, 256, 1.0, tmpR.data(), 256, R90_2.data(), 256, 0.0, M2_V.data(), 256);
            std::array<std::array<std::vector<double>, 5>, 4> M_blk;
            for (int e = 0; e < 4; ++e) {
                const auto& Mref = (edge_tp[e] == 0) ? M2_H : M2_V;
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps[e].n_act[sidx]; M_blk[e][sidx].resize(na * na);
                    const auto& pc = emaps[e].pair_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c)
                        M_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * 256 + pc[c]];
                }
            }
            std::array<std::vector<double>, 3> Wz_blk;
            for (int sidx = 0; sidx < 3; ++sidx) {
                int na = smaps[0].n_act[sidx]; Wz_blk[sidx].resize(na * na);
                const auto& ac = smaps[0].act_codes[sidx];
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c)
                    Wz_blk[sidx][r * na + c] = -0.25 * W_z16[ac[r] * 16 + ac[c]];
            }
            auto mv3 = [&](const std::vector<double>& x, std::vector<double>& y) {
                y.assign(dim3, 0.0);
                std::vector<double> Xbuf, Ybuf;
                for (int e = 0; e < 4; ++e) for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx];
                    if (na == 0 || ne == 0) continue;
                    const auto& tab = emaps[e].idx_tab[sidx];
                    Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                    for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, M_blk[e][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                    for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
                }
                for (int p = 0; p < 4; ++p) for (int sidx = 0; sidx < 3; ++sidx) {
                    int na = smaps[p].n_act[sidx], ne = smaps[p].n_env[sidx];
                    if (na == 0 || ne == 0) continue;
                    const auto& tab = smaps[p].idx_tab[sidx];
                    Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                    for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, Wz_blk[sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                    for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
                }
            };

            // L4: Cube8_3D = 0.5*(W_z16^full + W_z256)(A) + 0.5*(W_z16^full + W_z256)(B) + h_tot * H_z
            Mat256 Wz_tot = expand_Wz_to_256(W_z16, pb);
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) Wz_tot[i][j] += W_z256[i][j];
            SparseMat256 sm_Wz = SparseMat256::from_dense(Wz_tot);
            auto mv4 = [&](const std::vector<double>& x, std::vector<double>& y) {
                const int dim = static_cast<int>(sp16.states.size());
                y.assign(dim, 0.0);
                int nt = 8; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, lo, hi]() {
                        for (int k = lo; k < hi; ++k) {
                            uint32_t s = sp16.states[k]; double acc = 0.0;
                            { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                              for (const auto& [col, val] : sm_Wz.rows[p]) acc += 0.5 * val * x[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                            { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                              for (const auto& [col, val] : sm_Wz.rows[p]) acc += 0.5 * val * x[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                            for (const auto& [u, v] : z_bonds) {
                                uint32_t mu = 1u << u, mv = 1u << v;
                                if (((s & mu) != 0) == ((s & mv) != 0)) acc += 0.25 * h_tot * x[k];
                                else { acc -= 0.25 * h_tot * x[k]; acc += 0.5 * h_tot * x[sp16.state_to_idx[s ^ mu ^ mv]]; }
                            }
                            y[k] = acc;
                        }
                    });
                }
                for (auto& th : ts) th.join();
            };

            auto r1 = lanczos_vec(static_cast<int>(sp18.states.size()), &sp18.phi_d, -1, mv1, 50, 5, wv1.empty() ? nullptr : &wv1);
            auto r2 = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv2, 50, 5, wv2.empty() ? nullptr : &wv2);
            auto r3 = lanczos_vec(dim3, nullptr, zero3, mv3, 50, 5, wv3.empty() ? nullptr : &wv3);
            auto r4 = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv4, 50, 5, wv4.empty() ? nullptr : &wv4);
            wv1 = r1.vecs[0]; wv2 = r2.vecs[0]; wv3 = r3.vecs[0]; wv4 = r4.vecs[0];

            double cur_min = std::min({r1.lam_min, r2.lam_min, r3.lam_min, r4.lam_min});
            if (cur_min > best_min + 1e-7) {
                best_min = cur_min; best_O4 = O4; best_O6 = O6; best_W6 = W6; best_WP = W_P; best_WB = W_B;
                best_M = M2_H; best_Wz16 = W_z16; best_Wz256 = W_z256; no_imp = 0;
            } else no_imp++;

            if (step == 1 || step % 15 == 0 || cur_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  step " << std::setw(4) << step
                          << ": L1=" << std::scientific << std::setprecision(3) << r1.lam_min
                          << " L2=" << r2.lam_min << " L3=" << r3.lam_min << " L4=" << r4.lam_min
                          << " (best=" << best_min << ") wQ=" << std::fixed << std::setprecision(3) << W_z16[15*16+15]
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (best_min > 5e-4) {
                auto v1 = lanczos_vec(static_cast<int>(sp18.states.size()), &sp18.phi_d, -1, mv1, 80, 2, nullptr, 987654321ULL);
                auto v2 = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv2, 80, 2, nullptr, 987654321ULL);
                auto v3 = lanczos_vec(dim3, nullptr, zero3, mv3, 80, 2, nullptr, 987654321ULL);
                auto v4 = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv4, 80, 2, nullptr, 987654321ULL);
                if (std::min({v1.lam_min, v2.lam_min, v3.lam_min, v4.lam_min}) > 3e-4) {
                    std::cout << "  >>> CONFIRMED 3D PHASE 27B COLD-80 POSITIVE AT g=" << g_test << ", h=" << h_tot
                              << "!! (L1=" << std::scientific << v1.lam_min << ", L2=" << v2.lam_min
                              << ", L3=" << v3.lam_min << ", L4=" << v4.lam_min << ") <<<" << std::endl;
                    O4 = best_O4; O6 = best_O6; W6 = best_W6; W_P = best_WP; W_B = best_WB; M2_H = best_M;
                    W_z16 = best_Wz16; W_z256 = best_Wz256;
                    std::string fname = "rg3d_27b_g" + std::to_string(int(std::round(g_test * 1000))) + ".bin";
                    std::ofstream fout(fname, std::ios::binary);
                    fout.write(reinterpret_cast<const char*>(&g_test), sizeof(double));
                    fout.write(reinterpret_cast<const char*>(&h_tot), sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(O4[i].data()), 256 * sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(W_P[i].data()), 256 * sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(W_B[i].data()), 256 * sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(W_z256[i].data()), 256 * sizeof(double));
                    fout.write(reinterpret_cast<const char*>(M2_H.data()), 65536 * sizeof(double));
                    fout.write(reinterpret_cast<const char*>(W_z16.data()), 256 * sizeof(double));
                    for (int pc = 0; pc <= 12; ++pc) fout.write(reinterpret_cast<const char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
                    for (int pc = 0; pc <= 12; ++pc) fout.write(reinterpret_cast<const char*>(W6.blk[pc].data()), W6.blk[pc].size() * sizeof(double));
                    break;
                }
            }

            double beta = std::min(1200.0, std::max(80.0, 3.0 / std::max(5e-4, -cur_min)));
            double sw = 0.0;
            auto mk_w = [&](const std::vector<double>& ev) {
                std::vector<double> w(ev.size());
                for (size_t r = 0; r < ev.size(); ++r) { double d = ev[r] - cur_min; w[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w[r]; }
                return w;
            };
            auto w1 = mk_w(r1.evals), w2 = mk_w(r2.evals), w3 = mk_w(r3.evals), w4 = mk_w(r4.evals);
            for (double& x : w1) x /= sw; for (double& x : w2) x /= sw; for (double& x : w3) x /= sw; for (double& x : w4) x /= sw;

            Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GWz256 = mat256_zero();
            Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
            std::vector<double> GM_H(65536, 0.0), GM_V(65536, 0.0), GWz16(256, 0.0);

            // Grad from L1
            for (size_t r = 0; r < w1.size(); ++r) if (w1[r] > 1e-4) {
                const auto& v = r1.vecs[r]; double wt = w1[r];
                std::vector<double> Vbuf, Gtmp;
                for (int q = 0; q < 4; ++q) {
                    for (const auto& sl : rects1[q].slices) {
                        Vbuf.resize(sl.na * sl.ne); Gtmp.assign(sl.na * sl.na, 0.0);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, wt, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gtmp.data(), sl.na);
                        double s_o6 = rects1[q].sign;
                        for (int i = 0; i < sl.na * sl.na; ++i) {
                            G6.blk[sl.pc][i] += s_o6 * Gtmp[i];
                            if (q == 0 || q == 2) GW6.blk[sl.pc][i] -= 0.5 * Gtmp[i];
                        }
                    }
                }
                const int dim1 = static_cast<int>(sp18.states.size());
                int nt = 10; std::vector<Mat256> l4(nt, mat256_zero()), lWP(nt, mat256_zero()), lWB(nt, mat256_zero());
                std::vector<std::thread> ts; int ch = (dim1 + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim1, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, t, lo, hi]() {
                        auto& R4 = l4[t]; auto& RWP = lWP[t]; auto& RWB = lWB[t];
                        for (int k = lo; k < hi; ++k) {
                            double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                            uint32_t s = sp18.states[k];
                            for (int q = 0; q < 4; ++q) {
                                int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                                uint32_t base = s & sqs[q].mask_clear;
                                for (int p2 : pop8[pc]) {
                                    double val = wt * vk * v[sp18.state_to_idx[base | sqs[q].scatter[p2]]];
                                    R4[p][p2] += val;
                                    if (q == 0) RWP[p][p2] -= 0.25 * val;
                                    else if (q == 2 || q == 3) RWB[p][p2] -= 0.25 * val;
                                }
                            }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                    G4[i][j] += l4[t][i][j];
                    GWP[i][j] += lWP[t][i][j];
                    GWz256[i][j] += lWP[t][i][j]; // identical -0.25 on sqs[0]!
                    GWB[i][j] += lWB[t][i][j];
                }
            }

            // Grad from L2
            for (size_t r = 0; r < w2.size(); ++r) if (w2[r] > 1e-4) {
                const auto& v = r2.vecs[r]; double wt = w2[r];
                std::vector<double> Vbuf;
                for (int q = 0; q < 2; ++q) {
                    for (const auto& sl : rects2_w6[q].slices) {
                        Vbuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, wt, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, GW6.blk[sl.pc].data(), sl.na);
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
                              for (int p2 : pop8[pc]) RWP[p][p2] += 0.25 * wt * vk * v[sp16.state_to_idx[base | r2x4_A.scatter[p2]]]; }
                            { int p = r2x4_B.extract(s); int pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                              for (int p2 : pop8[pc]) RWP[p][p2] += 0.25 * wt * vk * v[sp16.state_to_idx[base | r2x4_B.scatter[p2]]]; }
                            { int p = r2x4_mid.extract(s); int pc = __builtin_popcount(p); uint32_t base = s & r2x4_mid.mask_clear;
                              for (int p2 : pop8[pc]) RWB[p][p2] += wt * vk * v[sp16.state_to_idx[base | r2x4_mid.scatter[p2]]]; }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                    GWP[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
                }
                std::vector<double> v_pp0(n_pp0, 0.0); double gQQ = 0.0;
                for (int pcA = 0; pcA <= 8; ++pcA) {
                    int pcB = 8 - pcA;
                    int nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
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
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dA, nB, -wt, Xpq.data(), nB, Xpq.data(), nB, 0.0, GPQ.data(), dA);
                        for (int a = 0; a < dA; ++a) for (int b = 0; b < dA; ++b)
                            GM_H[(pb.st_idx_pc[pcA][a] * 16 + 15) * 256 + (pb.st_idx_pc[pcA][b] * 16 + 15)] += GPQ[a * dA + b];
                    }
                    if (dB > 0) {
                        std::vector<double> GQP(dB * dB, 0.0);
                        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dB, dB, nA, -wt, Xqp.data(), dB, Xqp.data(), dB, 0.0, GQP.data(), dB);
                        for (int a = 0; a < dB; ++a) for (int b = 0; b < dB; ++b)
                            GM_H[(15 * 16 + pb.st_idx_pc[pcB][a]) * 256 + (15 * 16 + pb.st_idx_pc[pcB][b])] += GQP[a * dB + b];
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
                    GM_H[(pp_sz0[a].first * 16 + pp_sz0[a].second) * 256 + (pp_sz0[b].first * 16 + pp_sz0[b].second)] -= wt * v_pp0[a] * v_pp0[b];
                GM_H[255 * 256 + 255] -= wt * gQQ;
            }

            // Grad from L3
            for (size_t r = 0; r < w3.size(); ++r) if (w3[r] > 1e-4) {
                const auto& v = r3.vecs[r]; double wt = w3[r];
                std::vector<double> Vbuf, Gblk;
                for (int e = 0; e < 4; ++e) {
                    auto& Gdst = (edge_tp[e] == 0) ? GM_H : GM_V;
                    for (int sidx = 0; sidx < 5; ++sidx) {
                        int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx];
                        if (na == 0 || ne == 0) continue;
                        const auto& tab = emaps[e].idx_tab[sidx]; const auto& pc = emaps[e].pair_codes[sidx];
                        Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                        for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5 * wt, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                        for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * 256 + pc[b]] += Gblk[a * na + b];
                    }
                }
                for (int p = 0; p < 4; ++p) for (int sidx = 0; sidx < 3; ++sidx) {
                    int na = smaps[p].n_act[sidx], ne = smaps[p].n_env[sidx];
                    if (na == 0 || ne == 0) continue;
                    const auto& tab = smaps[p].idx_tab[sidx]; const auto& ac = smaps[p].act_codes[sidx];
                    Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                    for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, -0.25 * wt, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                    for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) GWz16[ac[a] * 16 + ac[b]] += Gblk[a * na + b];
                }
            }
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, 256, 1.0, R90_2.data(), 256, GM_V.data(), 256, 0.0, tmpR.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, tmpR.data(), 256, R90_2.data(), 256, 1.0, GM_H.data(), 256);

            // Grad from L4 (Cube8_3D): +0.5*(W_z16^full + W_z256)(A) + 0.5*(W_z16^full + W_z256)(B)
            for (size_t r = 0; r < w4.size(); ++r) if (w4[r] > 1e-4) {
                const auto& v = r4.vecs[r]; double wt = w4[r];
                const int dim4 = static_cast<int>(sp16.states.size());
                int nt = 8; std::vector<Mat256> lWz(nt, mat256_zero());
                std::vector<std::thread> ts; int ch = (dim4 + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim4, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, t, lo, hi]() {
                        auto& RW = lWz[t];
                        for (int k = lo; k < hi; ++k) {
                            double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                            uint32_t s = sp16.states[k];
                            { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                              for (int p2 : pop8[pc]) RW[p][p2] += 0.5 * wt * vk * v[sp16.state_to_idx[base | r2x4_A.scatter[p2]]]; }
                            { int p = r2x4_B.extract(s); int pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                              for (int p2 : pop8[pc]) RW[p][p2] += 0.5 * wt * vk * v[sp16.state_to_idx[base | r2x4_B.scatter[p2]]]; }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                    GWz256[i][j] += lWz[t][i][j];

                for (int pcA = 0; pcA <= 8; ++pcA) {
                    int pcB = 8 - pcA;
                    int nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
                    int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
                    std::vector<double> Xblk(nA * nB);
                    for (int i = 0; i < nA * nB; ++i) Xblk[i] = v[r2x4_tab[pcA][i]];
                    double nrm2 = cblas_ddot(nA * nB, Xblk.data(), 1, Xblk.data(), 1);
                    double pA_nrm2 = 0.0;
                    if (dA > 0) {
                        std::vector<double> VX(dA * nB, 0.0), Gp(dA * dA, 0.0);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, Xblk.data(), nB, 0.0, VX.data(), nB);
                        pA_nrm2 = cblas_ddot(dA * nB, VX.data(), 1, VX.data(), 1);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dA, nB, 0.5 * wt, VX.data(), nB, VX.data(), nB, 0.0, Gp.data(), dA);
                        for (int a = 0; a < dA; ++a) for (int b = 0; b < dA; ++b)
                            GWz16[pb.st_idx_pc[pcA][a] * 16 + pb.st_idx_pc[pcA][b]] += Gp[a * dA + b];
                    }
                    GWz16[15 * 16 + 15] += 0.5 * wt * (nrm2 - pA_nrm2);
                    double pB_nrm2 = 0.0;
                    if (dB > 0) {
                        std::vector<double> XV(nA * dB, 0.0), Gp(dB * dB, 0.0);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, Xblk.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, XV.data(), dB);
                        pB_nrm2 = cblas_ddot(nA * dB, XV.data(), 1, XV.data(), 1);
                        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dB, dB, nA, 0.5 * wt, XV.data(), dB, XV.data(), dB, 0.0, Gp.data(), dB);
                        for (int a = 0; a < dB; ++a) for (int b = 0; b < dB; ++b)
                            GWz16[pb.st_idx_pc[pcB][a] * 16 + pb.st_idx_pc[pcB][b]] += Gp[a * dB + b];
                    }
                    GWz16[15 * 16 + 15] += 0.5 * wt * (nrm2 - pB_nrm2);
                }
            }

            G4 = proj8.project_c4_traceless(G4);
            proj12.project_su2(G6);
            proj12.project_su2(GW6);
            GWP = proj8.project_c4_sym(GWP);
            GWB = proj8.project_c2_sym(GWB);
            GWz256 = proj8.project_c4_sym(GWz256);
            project_M256(GM_H);
            proj16.project(GWz16);

            auto upd_mat = [&](Mat256& X, Mat256& vel, const Mat256& G, double mult) {
                double n = std::sqrt(mat256_norm2(G)); if (n < 1e-12) return;
                double sc = mult * lr / n;
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) { vel[i][j] = 0.5*vel[i][j] + sc*G[i][j]; X[i][j] += vel[i][j]; }
            };
            upd_mat(O4, vel4, G4, 1.0);
            upd_mat(W_P, velWP, GWP, 1.5);
            upd_mat(W_B, velWB, GWB, 1.5);
            upd_mat(W_z256, velWz256, GWz256, 1.5);
            { double n6 = std::sqrt(G6.norm2()); if (n6 > 1e-12) { double s6 = lr / n6;
              for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < O6.blk[pc].size(); ++i) {
                  vel6.blk[pc][i] = 0.5*vel6.blk[pc][i] + s6*G6.blk[pc][i]; O6.blk[pc][i] += vel6.blk[pc][i]; } } }
            { double nw6 = std::sqrt(GW6.norm2()); if (nw6 > 1e-12) { double sw6 = lr / nw6;
              for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < W6.blk[pc].size(); ++i) {
                  velW6.blk[pc][i] = 0.5*velW6.blk[pc][i] + sw6*GW6.blk[pc][i]; W6.blk[pc][i] += velW6.blk[pc][i]; } } }
            { double nM = std::sqrt(cblas_ddot(65536, GM_H.data(), 1, GM_H.data(), 1)); if (nM > 1e-12) { double sM = 1.5 * lr / nM;
              for (int i = 0; i < 65536; ++i) { velM[i] = 0.5*velM[i] + sM*GM_H[i]; M2_H[i] += velM[i]; } } }
            { double nW = std::sqrt(cblas_ddot(256, GWz16.data(), 1, GWz16.data(), 1)); if (nW > 1e-12) { double sW = 1.5 * lr / nW;
              for (int i = 0; i < 256; ++i) { velWz16[i] = 0.5*velWz16[i] + sW*GWz16[i]; W_z16[i] += velWz16[i]; } } }

            if (no_imp >= 35) {
                lr *= 0.65; O4 = best_O4; O6 = best_O6; W6 = best_W6; W_P = best_WP; W_B = best_WB; M2_H = best_M;
                W_z16 = best_Wz16; W_z256 = best_Wz256;
                vel4 = mat256_zero(); vel6.zero(); velW6.zero(); velWP = mat256_zero(); velWB = mat256_zero(); velWz256 = mat256_zero();
                std::fill(velM.begin(), velM.end(), 0.0); std::fill(velWz16.begin(), velWz16.end(), 0.0);
                no_imp = 0;
                if (lr < 5e-5) break;
            }
        }
        if (best_min < 0) {
            std::cout << "  [DIAG] Stalled at g=" << g_test << ", best_min=" << std::scientific << best_min << std::endl;
            break;
        }
    }
    return 0;
}
