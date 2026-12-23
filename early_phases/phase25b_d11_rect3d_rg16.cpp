// Problem 98 Phase 25B: Split-h 3D RG: Diamond11_3D(h1, Se=0,1,2) + Rect2x4_3D(h2, Se=0,1,2) + SuperPlaq4x4
// Exact 3D Koga Hamiltonian at (g, h) = (0.630, 0.090) with h1 + h2 = h!
// Exact zero-sum tiling on every even periodic 3D box >= (4, 4, 2):
//   - Diamond11_3D carries 0.5*h1*T_0.(T_{z+}+T_{z-}) + cv0*(PT(z+)+PT(z-)-2*PT(0))
//   - Rect2x4_3D = 0.5*Rect2x4_3D^(1) + 0.5*Rect2x4_3D^(7), unitarily equivalent via C2 = Swap(A,B)*(R180 x R180)
//     when M2_H is C2-symmetric. Rect2x4_3D^(1) carries 1.0*h2*T_1.(T_{1,z+}+T_{1,z-}) + 2*cv2*(PT(z+)+PT(z-)-2*PT(1)).
//   - Both L1 and L2 decompose EXACTLY into Se=0, 1, 2 (plus trivially dominated |tt; S=0>, |tt; S=1> for cv0, cv2 >= 0).
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase25b_d11_rect3d_rg16.cpp -o phase25b_d11_rect3d_rg16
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

struct EnvSpaceN {
    int n_spins, S_env, dim = 0;
    std::vector<int> m_offset;
    std::vector<std::vector<uint32_t>> states_m;
    std::vector<int> state_to_idx;
    std::vector<double> phi_d;

    EnvSpaceN(int n, int Se) : n_spins(n), S_env(Se), m_offset(2 * Se + 2, 0), states_m(2 * Se + 1), state_to_idx(1u << n, -1) {
        int half = n / 2;
        for (int im = 0; im <= 2 * Se; ++im) {
            int M_env = im - Se;
            int pc = half - M_env;
            m_offset[im] = dim;
            for (uint32_t s = 0; s < (1u << n); ++s) {
                if (__builtin_popcount(s) == pc) {
                    state_to_idx[s] = static_cast<int>(states_m[im].size());
                    states_m[im].push_back(s);
                }
            }
            dim += static_cast<int>(states_m[im].size());
        }
        m_offset[2 * Se + 1] = dim;
        if (Se == 0) {
            phi_d.assign(dim, 0.0);
            int nd = n / 2;
            double inv_norm = std::pow(2.0, -0.5 * nd);
            for (int k = 0; k < dim; ++k) {
                uint32_t s = states_m[0][k]; bool ok = true; int sgn = 1;
                for (int a = 0; a < nd; ++a) {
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
    void init(const EnvSpaceN& sp, const PopTable& pt12, const PopTable& pt6,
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
            int pc18 = 9 - (im - sp.S_env);
            int off = sp.m_offset[im];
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
                        sl.tab[a * sl.ne + e] = off + sp.state_to_idx[s18];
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
                              int max_iter = 50, int n_keep = 5,
                              const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
    };
    auto proj_zero = [&](std::vector<double>& v) {
        if (phi_d && !phi_d->empty()) { double ov = dot(v, *phi_d); cblas_daxpy(dim, -ov, phi_d->data(), 1, v.data(), 1); }
        else if (zero_idx >= 0) v[zero_idx] = 0.0;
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
    std::vector<double> V;
    std::array<int, 16> sz16{};
    std::array<std::vector<double>, 3> S16;
    std::vector<double> R90_16, R180_16;
    std::array<std::vector<int>, 9> st_idx_pc;
    std::array<std::vector<double>, 9> V_pc;

    void init(double g, const PopTable& pt8, const std::array<int, 256>& r90, const std::array<int, 256>& r180) {
        Mat256 H = mat256_zero();
        for (int d = 0; d < 4; ++d) {
            Mat256 pt = mat256_sdot(2*d, 2*d+1);
            for (int i = 0; i < 256; ++i) { pt[i][i] += 0.75; for (int j = 0; j < 256; ++j) H[i][j] += pt[i][j]; }
        }
        int tris[4][2] = {{1, 1}, {3, 2}, {4, 3}, {6, 0}};
        for (auto& tr : tris) {
            Mat256 m1 = mat256_sdot(tr[0], 2*tr[1]), m2 = mat256_sdot(tr[0], 2*tr[1]+1);
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H[i][j] += g * (m1[i][j] + m2[i][j]);
        }
        struct St { double e; int pc; std::vector<double> v; };
        std::vector<St> all;
        for (int pc = 0; pc <= 8; ++pc) {
            const auto& st = pt8.states_by_pc[pc]; int n = static_cast<int>(st.size());
            std::vector<double> A(n * n);
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A[j * n + i] = H[st[i]][st[j]];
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
        R90_16.assign(D * D, 0.0); R180_16.assign(D * D, 0.0);
        for (int a = 0; a < d_eff; ++a) for (int b = 0; b < d_eff; ++b) {
            double s90 = 0.0, s180 = 0.0;
            for (int x = 0; x < 256; ++x) {
                s90 += V[a * 256 + r90[x]] * V[b * 256 + x];
                s180 += V[a * 256 + r180[x]] * V[b * 256 + x];
            }
            R90_16[a * D + b] = s90;
            R180_16[a * D + b] = s180;
        }
        R90_16[d_eff * D + d_eff] = 1.0;
        R180_16[d_eff * D + d_eff] = 1.0;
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

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    PopTable pt12(12), pt8(8), pt6(6);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);

    std::array<EnvSpaceN, 3> sp1 = {EnvSpaceN(18, 0), EnvSpaceN(18, 1), EnvSpaceN(18, 2)};
    std::array<EnvSpaceN, 3> sp2 = {EnvSpaceN(16, 0), EnvSpaceN(16, 1), EnvSpaceN(16, 2)};

    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
    r2x4_A.init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    r2x4_B.init({{{4,0}, {5,0}, {6,0}, {7,0}}});
    r2x4_mid.init({{{4,1}, {1,0}, {2,1}, {7,0}}});

    std::array<std::array<Rect6MapEnv, 4>, 3> rects_env;
    for (int Se = 0; Se < 3; ++Se) {
        rects_env[Se][0].init(sp1[Se], pt12, pt6, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
        rects_env[Se][1].init(sp1[Se], pt12, pt6, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
        rects_env[Se][2].init(sp1[Se], pt12, pt6, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
        rects_env[Se][3].init(sp1[Se], pt12, pt6, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);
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

    Plaq4Basis pb; pb.init(0.650, pt8, proj8.r90, proj8.r180);
    const int D = Plaq4Basis::D;
    std::array<SU2Proj256, 4> projM;
    for (int bt = 0; bt < 4; ++bt) projM[bt].init(bt, pb.sz16, pb.S16);

    // C2 = Swap(A, B) * (R180_A x R180_B) on 256-dim Plaq4 x Plaq4 space
    std::vector<double> C2_256(65536, 0.0), R90_2(65536, 0.0);
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j)
        for (int k = 0; k < 16; ++k) for (int l = 0; l < 16; ++l) {
            R90_2[(i * 16 + j) * 256 + (k * 16 + l)] = pb.R90_16[i * 16 + k] * pb.R90_16[j * 16 + l];
            C2_256[(i * 16 + j) * 256 + (k * 16 + l)] = pb.R180_16[i * 16 + l] * pb.R180_16[j * 16 + k];
        }

    auto project_M256 = [&](std::vector<double>& M) {
        // Enforce C2 symmetry: M = 0.5*(M + C2*M*C2^T)
        std::vector<double> tmp(65536, 0.0), mc2(65536, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, C2_256.data(), 256, M.data(), 256, 0.0, tmp.data(), 256);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 256, 256, 256, 1.0, tmp.data(), 256, C2_256.data(), 256, 0.0, mc2.data(), 256);
        for (int i = 0; i < 65536; ++i) M[i] = 0.5 * (M[i] + mc2[i]);
        for (int r = 0; r < 256; ++r) {
            int btr = (r / 16 == 15 ? 2 : 0) + (r % 16 == 15 ? 1 : 0);
            for (int c = 0; c < 256; ++c) {
                int btc = (c / 16 == 15 ? 2 : 0) + (c % 16 == 15 ? 1 : 0);
                if (btr != btc) M[r * 256 + c] = 0.0;
            }
        }
        for (int bt = 0; bt < 4; ++bt) projM[bt].project(M, bt == 0);
    };

    // Precompute M_PP_sz tables for Sz_AB in {-2, -1, 0, +1, +2} (for Rect2x4_3D with M_env in {-2..+2}!)
    std::array<std::vector<std::pair<int,int>>, 5> pp_sz;
    std::array<int, 5> n_pp{};
    for (int sidx = 0; sidx < 5; ++sidx) {
        int sp_val = sidx - 2;
        for (int a = 0; a < 15; ++a) for (int b = 0; b < 15; ++b)
            if (pb.sz16[a] + pb.sz16[b] == sp_val) pp_sz[sidx].emplace_back(a, b);
        n_pp[sidx] = static_cast<int>(pp_sz[sidx].size());
    }

    // For each (pc16 = 6..10), precompute r2x4 tables and pp_slot_of_ab
    struct R2x4Slice {
        int pcA, pcB, nA, nB, dA, dB;
        std::vector<int> tab;
        std::vector<int> pp_slot;
    };
    std::array<std::vector<R2x4Slice>, 5> r2x4_slices; // indexed by sidx = (pc16 - 8) + 2 in 0..4
    for (int sidx = 0; sidx < 5; ++sidx) {
        int pc16 = 8 + (sidx - 2); // 6..10
        for (int pcA = std::max(0, pc16 - 8); pcA <= std::min(8, pc16); ++pcA) {
            int pcB = pc16 - pcA;
            R2x4Slice sl;
            sl.pcA = pcA; sl.pcB = pcB;
            sl.nA = static_cast<int>(pt8.states_by_pc[pcA].size());
            sl.nB = static_cast<int>(pt8.states_by_pc[pcB].size());
            sl.dA = static_cast<int>(pb.st_idx_pc[pcA].size());
            sl.dB = static_cast<int>(pb.st_idx_pc[pcB].size());
            sl.tab.resize(sl.nA * sl.nB);
            for (int a = 0; a < sl.nA; ++a) {
                uint32_t sA = pt8.states_by_pc[pcA][a];
                for (int b = 0; b < sl.nB; ++b) {
                    uint32_t sB = pt8.states_by_pc[pcB][b];
                    sl.tab[a * sl.nB + b] = sp2[2].state_to_idx[sA | (sB << 8)]; // same local index within im!
                }
            }
            if (sl.dA > 0 && sl.dB > 0) {
                sl.pp_slot.resize(sl.dA * sl.dB);
                for (int ia = 0; ia < sl.dA; ++ia) for (int ib = 0; ib < sl.dB; ++ib) {
                    int a = pb.st_idx_pc[pcA][ia], b = pb.st_idx_pc[pcB][ib];
                    int pos = -1;
                    for (int k = 0; k < n_pp[sidx]; ++k) if (pp_sz[sidx][k].first == a && pp_sz[sidx][k].second == b) { pos = k; break; }
                    assert(pos >= 0);
                    sl.pp_slot[ia * sl.dB + ib] = pos;
                }
            }
            r2x4_slices[sidx].push_back(std::move(sl));
        }
    }

    // L3 SuperPlaq4x4 setup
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

    // Load 2D warm-start from rg16_2d_best.bin
    Mat256 O4 = mat256_zero(), W_P = mat256_zero(), W_B = mat256_zero();
    Op12 O6; O6.init(pt12);
    std::vector<double> M2_H(65536, 0.0);
    {
        std::ifstream fin("rg16_2d_best.bin", std::ios::binary); assert(fin.good());
        double g_saved = 0; fin.read(reinterpret_cast<char*>(&g_saved), sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_P[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_B[i].data()), 256 * sizeof(double));
        fin.read(reinterpret_cast<char*>(M2_H.data()), 65536 * sizeof(double));
        for (int pc = 0; pc <= 12; ++pc) fin.read(reinterpret_cast<char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
        project_M256(M2_H);
        std::cout << "Loaded rg16_2d_best.bin (g=" << g_saved << "), symmetrized M2_H under C2" << std::endl;
    }

    static std::array<std::vector<int>, 9> pop8;
    for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p);

    const double g_test = 0.630, h_val = 0.090;
    double h2 = 0.030, cv0 = 0.012, cv2 = 0.008;
    std::cout << "\n=== PHASE 25B: Diamond11_3D(h1) + Rect2x4_3D(h2) + SuperPlaq4x4  g=" << g_test << ", h=" << h_val << " ===" << std::endl;

    Mat256 vel4 = mat256_zero(), velWP = mat256_zero(), velWB = mat256_zero();
    Mat256 best_O4 = O4, best_WP = W_P, best_WB = W_B;
    Op12 vel6 = O6; vel6.zero(); Op12 best_O6 = O6;
    std::vector<double> velM(65536, 0.0), best_M = M2_H;
    double vel_cv0 = 0.0, vel_cv2 = 0.0, vel_h2 = 0.0;
    double best_cv0 = cv0, best_cv2 = cv2, best_h2 = h2;
    double best_min = -1e9, lr = 0.012;
    int no_imp = 0;
    std::array<std::vector<double>, 3> wv1, wv2;
    std::vector<double> wv3;

    for (int step = 1; step <= 800; ++step) {
        double h1 = h_val - h2;
        Mat256 M_sq[4];
        for (int q = 0; q < 4; ++q)
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M_sq[q][i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + O4[i][j];
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            M_sq[0][i][j] -= 0.25 * W_P[i][j];
            M_sq[2][i][j] -= 0.25 * W_B[i][j];
            M_sq[3][i][j] -= 0.25 * W_B[i][j];
        }
        SparseMat256 sm_sq[4];
        for (int q = 0; q < 4; ++q) sm_sq[q] = SparseMat256::from_dense(M_sq[q]);

        auto make_mv1 = [&](int Se) {
            return [&, Se, h1](const std::vector<double>& x, std::vector<double>& y) {
                const auto& sp = sp1[Se];
                y.assign(sp.dim, 0.0);
                double const_shift = (Se == 0 ? 0.0 : (Se == 1 ? cv0 : 2.0 * cv0));
                int nt = 10; std::vector<std::thread> ts;
                for (int im = 0; im <= 2 * Se; ++im) {
                    int M_env = im - Se, off = sp.m_offset[im];
                    int n = static_cast<int>(sp.states_m[im].size());
                    int ch = (n + nt - 1) / nt;
                    ts.clear();
                    for (int t = 0; t < nt; ++t) {
                        int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                        ts.emplace_back([&, im, M_env, off, lo, hi]() {
                            double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                            double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                            for (int k = lo; k < hi; ++k) {
                                uint32_t s = sp.states_m[im][k];
                                double acc = const_shift * x[off + k];
                                for (int q = 0; q < 4; ++q) {
                                    int p = sqs[q].extract(s); uint32_t base = s & sqs[q].mask_clear;
                                    for (const auto& [col, val] : sm_sq[q].rows[p])
                                        acc += val * x[off + sp.state_to_idx[base | sqs[q].scatter[col]]];
                                }
                                int b0 = s & 1, b1 = (s >> 1) & 1;
                                if (b0 == b1) acc -= 2.0 * cv0 * x[off + k];
                                else acc -= cv0 * (x[off + k] + x[off + sp.state_to_idx[s ^ 3u]]);
                                if (Se > 0 && h1 > 0) {
                                    double t0z = (b0 + b1) - 1.0;
                                    acc += 0.5 * h1 * t0z * M_env * x[off + k];
                                    if (c_m > 0) {
                                        int off_m = sp.m_offset[im - 1];
                                        if (!b0) acc += 0.25 * h1 * c_m * x[off_m + sp.state_to_idx[s | 1u]];
                                        if (!b1) acc += 0.25 * h1 * c_m * x[off_m + sp.state_to_idx[s | 2u]];
                                    }
                                    if (c_p > 0) {
                                        int off_p = sp.m_offset[im + 1];
                                        if (b0) acc += 0.25 * h1 * c_p * x[off_p + sp.state_to_idx[s ^ 1u]];
                                        if (b1) acc += 0.25 * h1 * c_p * x[off_p + sp.state_to_idx[s ^ 2u]];
                                    }
                                }
                                y[off + k] = acc;
                            }
                        });
                    }
                    for (auto& th : ts) th.join();
                }
                std::vector<double> Xbuf, Ybuf;
                for (int r = 0; r < 4; ++r) {
                    for (const auto& sl : rects_env[Se][r].slices) {
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = x[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, rects_env[Se][r].sign,
                                    O6.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) y[sl.tab[i]] += Ybuf[i];
                    }
                }
            };
        };

        SparseMat256 sm_WP = SparseMat256::from_dense(W_P);
        SparseMat256 sm_WB = SparseMat256::from_dense(W_B);

        // Precompute M_PP_sz, M_PQ_pc, M_QP_pc for L2 (Rect2x4_3D)
        std::array<std::vector<double>, 5> M_PP_sz;
        for (int sidx = 0; sidx < 5; ++sidx) {
            int np = n_pp[sidx]; M_PP_sz[sidx].assign(np * np, 0.0);
            for (int r = 0; r < np; ++r) for (int c = 0; c < np; ++c)
                M_PP_sz[sidx][r * np + c] = M2_H[(pp_sz[sidx][r].first * 16 + pp_sz[sidx][r].second) * 256 + (pp_sz[sidx][c].first * 16 + pp_sz[sidx][c].second)];
        }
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

        // L2: Rect2x4_3D (vertical neighbors attached to dimer 1 -> bits 2 and 3!)
        auto make_mv2 = [&](int Se) {
            return [&, Se, h2](const std::vector<double>& x, std::vector<double>& y) {
                const auto& sp = sp2[Se];
                y.assign(sp.dim, 0.0);
                double const_shift = (Se == 0 ? 0.0 : (Se == 1 ? 2.0 * cv2 : 4.0 * cv2));
                int nt = 8; std::vector<std::thread> ts;
                for (int im = 0; im <= 2 * Se; ++im) {
                    int M_env = im - Se, off = sp.m_offset[im];
                    int n = static_cast<int>(sp.states_m[im].size());
                    int ch = (n + nt - 1) / nt;
                    ts.clear();
                    for (int t = 0; t < nt; ++t) {
                        int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                        ts.emplace_back([&, im, M_env, off, lo, hi]() {
                            double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                            double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                            for (int k = lo; k < hi; ++k) {
                                uint32_t s = sp.states_m[im][k];
                                double acc = const_shift * x[off + k];
                                { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                                  for (const auto& [col, val] : sm_WP.rows[p]) acc += 0.25 * val * x[off + sp.state_to_idx[base | r2x4_A.scatter[col]]]; }
                                { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                                  for (const auto& [col, val] : sm_WP.rows[p]) acc += 0.25 * val * x[off + sp.state_to_idx[base | r2x4_B.scatter[col]]]; }
                                { int p = r2x4_mid.extract(s); uint32_t base = s & r2x4_mid.mask_clear;
                                  for (const auto& [col, val] : sm_WB.rows[p]) acc += val * x[off + sp.state_to_idx[base | r2x4_mid.scatter[col]]]; }
                                // Dimer 1 = bits 2 and 3 (masks 4u and 8u, xor 12u)
                                int b0 = (s >> 2) & 1, b1 = (s >> 3) & 1;
                                if (b0 == b1) acc -= 4.0 * cv2 * x[off + k];
                                else acc -= 2.0 * cv2 * (x[off + k] + x[off + sp.state_to_idx[s ^ 12u]]);
                                if (Se > 0 && h2 > 0) {
                                    double t1z = (b0 + b1) - 1.0;
                                    acc += h2 * t1z * M_env * x[off + k];
                                    if (c_m > 0) {
                                        int off_m = sp.m_offset[im - 1];
                                        if (!b0) acc += 0.5 * h2 * c_m * x[off_m + sp.state_to_idx[s | 4u]];
                                        if (!b1) acc += 0.5 * h2 * c_m * x[off_m + sp.state_to_idx[s | 8u]];
                                    }
                                    if (c_p > 0) {
                                        int off_p = sp.m_offset[im + 1];
                                        if (b0) acc += 0.5 * h2 * c_p * x[off_p + sp.state_to_idx[s ^ 4u]];
                                        if (b1) acc += 0.5 * h2 * c_p * x[off_p + sp.state_to_idx[s ^ 8u]];
                                    }
                                }
                                y[off + k] = acc;
                            }
                        });
                    }
                    for (auto& th : ts) th.join();

                    // Subtract M2_H on this im slice (pc16 = 8 - M_env -> sidx = 2 - M_env)
                    int sidx = 2 - M_env;
                    int np = n_pp[sidx];
                    std::vector<double> x_pp(np, 0.0), y_pp(np, 0.0);
                    const auto& slices = r2x4_slices[sidx];
                    std::vector<std::vector<double>> Xblk(slices.size()), Xpp(slices.size()), Xpq(slices.size()), Xqp(slices.size());
                    for (size_t si = 0; si < slices.size(); ++si) {
                        const auto& sl = slices[si];
                        Xblk[si].resize(sl.nA * sl.nB);
                        for (int i = 0; i < sl.nA * sl.nB; ++i) Xblk[si][i] = x[off + sl.tab[i]];
                        if (sl.dA > 0) { Xpq[si].assign(sl.dA * sl.nB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.dA, sl.nB, sl.nA, 1.0, pb.V_pc[sl.pcA].data(), sl.nA, Xblk[si].data(), sl.nB, 0.0, Xpq[si].data(), sl.nB); }
                        if (sl.dB > 0) { Xqp[si].assign(sl.nA * sl.dB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.nA, sl.dB, sl.nB, 1.0, Xblk[si].data(), sl.nB, pb.V_pc[sl.pcB].data(), sl.nB, 0.0, Xqp[si].data(), sl.dB); }
                        if (sl.dA > 0 && sl.dB > 0) {
                            Xpp[si].assign(sl.dA * sl.dB, 0.0);
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.dA, sl.dB, sl.nB, 1.0, Xpq[si].data(), sl.nB, pb.V_pc[sl.pcB].data(), sl.nB, 0.0, Xpp[si].data(), sl.dB);
                            for (int i = 0; i < sl.dA * sl.dB; ++i) x_pp[sl.pp_slot[i]] = Xpp[si][i];
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.dA, sl.nB, sl.dB, -1.0, Xpp[si].data(), sl.dB, pb.V_pc[sl.pcB].data(), sl.nB, 1.0, Xpq[si].data(), sl.nB);
                            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, sl.nA, sl.dB, sl.dA, -1.0, pb.V_pc[sl.pcA].data(), sl.nA, Xpp[si].data(), sl.dB, 1.0, Xqp[si].data(), sl.dB);
                        }
                    }
                    if (np > 0) cblas_dgemv(CblasRowMajor, CblasNoTrans, np, np, 1.0, M_PP_sz[sidx].data(), np, x_pp.data(), 1, 0.0, y_pp.data(), 1);
                    for (size_t si = 0; si < slices.size(); ++si) {
                        const auto& sl = slices[si];
                        std::vector<double> Yblk(sl.nA * sl.nB, 0.0);
                        if (std::abs(mQQ) > 1e-14) {
                            std::vector<double> Xqq = Xblk[si];
                            if (sl.dA > 0) cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, sl.nA, sl.nB, sl.dA, -1.0, pb.V_pc[sl.pcA].data(), sl.nA, Xpq[si].data(), sl.nB, 1.0, Xqq.data(), sl.nB);
                            if (sl.dB > 0) cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.nA, sl.nB, sl.dB, -1.0, Xqp[si].data(), sl.dB, pb.V_pc[sl.pcB].data(), sl.nB, 1.0, Xqq.data(), sl.nB);
                            if (sl.dA > 0 && sl.dB > 0) {
                                std::vector<double> t(sl.dA * sl.nB, 0.0);
                                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.dA, sl.nB, sl.dB, 1.0, Xpp[si].data(), sl.dB, pb.V_pc[sl.pcB].data(), sl.nB, 0.0, t.data(), sl.nB);
                                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, sl.nA, sl.nB, sl.dA, -1.0, pb.V_pc[sl.pcA].data(), sl.nA, t.data(), sl.nB, 1.0, Xqq.data(), sl.nB);
                            }
                            cblas_daxpy(sl.nA * sl.nB, mQQ, Xqq.data(), 1, Yblk.data(), 1);
                        }
                        if (sl.dA > 0) {
                            std::vector<double> Ypq(sl.dA * sl.nB, 0.0);
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.dA, sl.nB, sl.dA, 1.0, M_PQ_pc[sl.pcA].data(), sl.dA, Xpq[si].data(), sl.nB, 0.0, Ypq.data(), sl.nB);
                            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, sl.nA, sl.nB, sl.dA, 1.0, pb.V_pc[sl.pcA].data(), sl.nA, Ypq.data(), sl.nB, 1.0, Yblk.data(), sl.nB);
                        }
                        if (sl.dB > 0) {
                            std::vector<double> Yqp(sl.nA * sl.dB, 0.0);
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.nA, sl.dB, sl.dB, 1.0, Xqp[si].data(), sl.dB, M_QP_pc[sl.pcB].data(), sl.dB, 0.0, Yqp.data(), sl.dB);
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.nA, sl.nB, sl.dB, 1.0, Yqp.data(), sl.dB, pb.V_pc[sl.pcB].data(), sl.nB, 1.0, Yblk.data(), sl.nB);
                        }
                        if (sl.dA > 0 && sl.dB > 0) {
                            std::vector<double> Ypp(sl.dA * sl.dB, 0.0), t(sl.dA * sl.nB, 0.0);
                            for (int i = 0; i < sl.dA * sl.dB; ++i) Ypp[i] = y_pp[sl.pp_slot[i]];
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.dA, sl.nB, sl.dB, 1.0, Ypp.data(), sl.dB, pb.V_pc[sl.pcB].data(), sl.nB, 0.0, t.data(), sl.nB);
                            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, sl.nA, sl.nB, sl.dA, 1.0, pb.V_pc[sl.pcA].data(), sl.nA, t.data(), sl.nB, 1.0, Yblk.data(), sl.nB);
                        }
                        for (int i = 0; i < sl.nA * sl.nB; ++i) y[off + sl.tab[i]] -= Yblk[i];
                    }
                }
            };
        };

        // L3: SuperPlaq4x4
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
        };

        std::array<RitzResult, 3> r1, r2;
        for (int Se = 0; Se < 3; ++Se) {
            r1[Se] = lanczos_vec(sp1[Se].dim, Se == 0 ? &sp1[0].phi_d : nullptr, -1, make_mv1(Se), 50, 5, wv1[Se].empty() ? nullptr : &wv1[Se]);
            wv1[Se] = r1[Se].vecs[0];
            r2[Se] = lanczos_vec(sp2[Se].dim, Se == 0 ? &sp2[0].phi_d : nullptr, -1, make_mv2(Se), 50, 5, wv2[Se].empty() ? nullptr : &wv2[Se]);
            wv2[Se] = r2[Se].vecs[0];
        }
        auto r3 = lanczos_vec(dim3, nullptr, zero3, mv3, 50, 5, wv3.empty() ? nullptr : &wv3);
        wv3 = r3.vecs[0];

        double l1_min = std::min({r1[0].lam_min, r1[1].lam_min, r1[2].lam_min});
        double l2_min = std::min({r2[0].lam_min, r2[1].lam_min, r2[2].lam_min});
        double cur_min = std::min({l1_min, l2_min, r3.lam_min});
        if (cur_min > best_min + 1e-7) {
            best_min = cur_min; best_O4 = O4; best_O6 = O6; best_WP = W_P; best_WB = W_B; best_M = M2_H;
            best_cv0 = cv0; best_cv2 = cv2; best_h2 = h2; no_imp = 0;
        } else no_imp++;

        if (step == 1 || step % 15 == 0 || cur_min > 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  step " << std::setw(4) << step
                      << ": L1(" << std::scientific << std::setprecision(3) << r1[0].lam_min << "," << r1[1].lam_min << "," << r1[2].lam_min << ")"
                      << " L2(" << r2[0].lam_min << "," << r2[1].lam_min << "," << r2[2].lam_min << ")"
                      << " L3=" << r3.lam_min << " best=" << best_min
                      << std::fixed << std::setprecision(4) << " h2=" << h2 << " cv0=" << cv0 << " cv2=" << cv2
                      << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
        }
        if (best_min > 2e-4) {
            double vmin = 1e9;
            for (int Se = 0; Se < 3; ++Se) {
                vmin = std::min(vmin, lanczos_vec(sp1[Se].dim, Se == 0 ? &sp1[0].phi_d : nullptr, -1, make_mv1(Se), 80, 2, nullptr, 987654321ULL).lam_min);
                vmin = std::min(vmin, lanczos_vec(sp2[Se].dim, Se == 0 ? &sp2[0].phi_d : nullptr, -1, make_mv2(Se), 80, 2, nullptr, 987654321ULL).lam_min);
            }
            vmin = std::min(vmin, lanczos_vec(dim3, nullptr, zero3, mv3, 80, 2, nullptr, 987654321ULL).lam_min);
            if (vmin > 1e-4) {
                std::cout << "  >>> CONFIRMED 3D PHASE 25B COLD-80 POSITIVE AT g=" << g_test << ", h=" << h_val
                          << "!! vmin=" << std::scientific << vmin << std::fixed
                          << " (h2=" << best_h2 << ", cv0=" << best_cv0 << ", cv2=" << best_cv2 << ") <<<" << std::endl;
                std::ofstream fout("rg3d_25b_g630_h090.bin", std::ios::binary);
                fout.write(reinterpret_cast<const char*>(&g_test), sizeof(double));
                fout.write(reinterpret_cast<const char*>(&h_val), sizeof(double));
                fout.write(reinterpret_cast<const char*>(&best_h2), sizeof(double));
                fout.write(reinterpret_cast<const char*>(&best_cv0), sizeof(double));
                fout.write(reinterpret_cast<const char*>(&best_cv2), sizeof(double));
                for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(best_O4[i].data()), 256 * sizeof(double));
                for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(best_WP[i].data()), 256 * sizeof(double));
                for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(best_WB[i].data()), 256 * sizeof(double));
                fout.write(reinterpret_cast<const char*>(best_M.data()), 65536 * sizeof(double));
                for (int pc = 0; pc <= 12; ++pc) fout.write(reinterpret_cast<const char*>(best_O6.blk[pc].data()), best_O6.blk[pc].size() * sizeof(double));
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
        std::array<std::vector<double>, 3> w1, w2;
        for (int Se = 0; Se < 3; ++Se) { w1[Se] = mk_w(r1[Se].evals); w2[Se] = mk_w(r2[Se].evals); }
        auto w3 = mk_w(r3.evals);
        for (int Se = 0; Se < 3; ++Se) { for (double& x : w1[Se]) x /= sw; for (double& x : w2[Se]) x /= sw; }
        for (double& x : w3) x /= sw;

        Mat256 G4 = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero();
        Op12 G6; G6.init(pt12);
        std::vector<double> GM_H(65536, 0.0), GM_V(65536, 0.0);
        double g_cv0 = 0.0, g_cv2 = 0.0, g_h2 = 0.0;

        // Gradients from L1 (Se=0, 1, 2)
        for (int Se = 0; Se < 3; ++Se) {
            const auto& sp = sp1[Se];
            for (size_t r = 0; r < w1[Se].size(); ++r) if (w1[Se][r] > 1e-4) {
                const auto& v = r1[Se].vecs[r]; double wt = w1[Se][r];
                std::vector<double> Vbuf;
                for (int q = 0; q < 4; ++q) {
                    double w = wt * rects_env[Se][q].sign;
                    for (const auto& sl : rects_env[Se][q].slices) {
                        Vbuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, w, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, G6.blk[sl.pc].data(), sl.na);
                    }
                }
                int nt = 10;
                std::vector<Mat256> l4(nt, mat256_zero()), lWP(nt, mat256_zero()), lWB(nt, mat256_zero());
                std::vector<double> l_pt0(nt, 0.0), l_hz1(nt, 0.0);
                for (int im = 0; im <= 2 * Se; ++im) {
                    int M_env = im - Se, off = sp.m_offset[im], n = static_cast<int>(sp.states_m[im].size());
                    int ch = (n + nt - 1) / nt;
                    double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                    double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                    std::vector<std::thread> ts;
                    for (int t = 0; t < nt; ++t) {
                        int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                        ts.emplace_back([&, t, im, M_env, off, lo, hi, c_p, c_m]() {
                            auto& R4 = l4[t]; auto& RWP = lWP[t]; auto& RWB = lWB[t];
                            double pt0_acc = 0.0, hz_acc = 0.0;
                            for (int k = lo; k < hi; ++k) {
                                double vk = v[off + k]; if (std::abs(vk) < 1e-16) continue;
                                uint32_t s = sp.states_m[im][k];
                                int b0 = s & 1, b1 = (s >> 1) & 1;
                                if (b0 == b1) pt0_acc += vk * vk;
                                else pt0_acc += 0.5 * vk * (vk + v[off + sp.state_to_idx[s ^ 3u]]);
                                if (Se > 0) {
                                    double t0z = (b0 + b1) - 1.0;
                                    hz_acc += 0.5 * t0z * M_env * vk * vk;
                                    if (c_m > 0) {
                                        int off_m = sp.m_offset[im - 1];
                                        if (!b0) hz_acc += 0.25 * c_m * vk * v[off_m + sp.state_to_idx[s | 1u]];
                                        if (!b1) hz_acc += 0.25 * c_m * vk * v[off_m + sp.state_to_idx[s | 2u]];
                                    }
                                    if (c_p > 0) {
                                        int off_p = sp.m_offset[im + 1];
                                        if (b0) hz_acc += 0.25 * c_p * vk * v[off_p + sp.state_to_idx[s ^ 1u]];
                                        if (b1) hz_acc += 0.25 * c_p * vk * v[off_p + sp.state_to_idx[s ^ 2u]];
                                    }
                                }
                                for (int q = 0; q < 4; ++q) {
                                    int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                                    uint32_t base = s & sqs[q].mask_clear;
                                    for (int p2 : pop8[pc]) {
                                        double val = wt * vk * v[off + sp.state_to_idx[base | sqs[q].scatter[p2]]];
                                        R4[p][p2] += val;
                                        if (q == 0) RWP[p][p2] -= 0.25 * val;
                                        else if (q == 2 || q == 3) RWB[p][p2] -= 0.25 * val;
                                    }
                                }
                            }
                            l_pt0[t] += pt0_acc; l_hz1[t] += hz_acc;
                        });
                    }
                    for (auto& th : ts) th.join();
                }
                double pt0_tot = 0.0, hz1_tot = 0.0;
                for (int t = 0; t < nt; ++t) {
                    pt0_tot += l_pt0[t]; hz1_tot += l_hz1[t];
                    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                        G4[i][j] += l4[t][i][j]; GWP[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
                    }
                }
                double c_se = (Se == 0 ? 0.0 : (Se == 1 ? 1.0 : 2.0));
                g_cv0 += wt * (c_se - 2.0 * pt0_tot);
                g_h2 -= wt * hz1_tot; // h1 = h_val - h2
            }
        }

        // Gradients from L2 (Rect2x4_3D, Se=0, 1, 2)
        for (int Se = 0; Se < 3; ++Se) {
            const auto& sp = sp2[Se];
            for (size_t r = 0; r < w2[Se].size(); ++r) if (w2[Se][r] > 1e-4) {
                const auto& v = r2[Se].vecs[r]; double wt = w2[Se][r];
                int nt = 8;
                std::vector<Mat256> lWP(nt, mat256_zero()), lWB(nt, mat256_zero());
                std::vector<double> l_pt1(nt, 0.0), l_hz2(nt, 0.0);
                for (int im = 0; im <= 2 * Se; ++im) {
                    int M_env = im - Se, off = sp.m_offset[im], n = static_cast<int>(sp.states_m[im].size());
                    int ch = (n + nt - 1) / nt;
                    double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                    double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                    std::vector<std::thread> ts;
                    for (int t = 0; t < nt; ++t) {
                        int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                        ts.emplace_back([&, t, im, M_env, off, lo, hi, c_p, c_m]() {
                            auto& RWP = lWP[t]; auto& RWB = lWB[t];
                            double pt1_acc = 0.0, hz_acc = 0.0;
                            for (int k = lo; k < hi; ++k) {
                                double vk = v[off + k]; if (std::abs(vk) < 1e-16) continue;
                                uint32_t s = sp.states_m[im][k];
                                int b0 = (s >> 2) & 1, b1 = (s >> 3) & 1;
                                if (b0 == b1) pt1_acc += vk * vk;
                                else pt1_acc += 0.5 * vk * (vk + v[off + sp.state_to_idx[s ^ 12u]]);
                                if (Se > 0) {
                                    double t1z = (b0 + b1) - 1.0;
                                    hz_acc += t1z * M_env * vk * vk;
                                    if (c_m > 0) {
                                        int off_m = sp.m_offset[im - 1];
                                        if (!b0) hz_acc += 0.5 * c_m * vk * v[off_m + sp.state_to_idx[s | 4u]];
                                        if (!b1) hz_acc += 0.5 * c_m * vk * v[off_m + sp.state_to_idx[s | 8u]];
                                    }
                                    if (c_p > 0) {
                                        int off_p = sp.m_offset[im + 1];
                                        if (b0) hz_acc += 0.5 * c_p * vk * v[off_p + sp.state_to_idx[s ^ 4u]];
                                        if (b1) hz_acc += 0.5 * c_p * vk * v[off_p + sp.state_to_idx[s ^ 8u]];
                                    }
                                }
                                { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                                  for (int p2 : pop8[pc]) RWP[p][p2] += 0.25 * wt * vk * v[off + sp.state_to_idx[base | r2x4_A.scatter[p2]]]; }
                                { int p = r2x4_B.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                                  for (int p2 : pop8[pc]) RWP[p][p2] += 0.25 * wt * vk * v[off + sp.state_to_idx[base | r2x4_B.scatter[p2]]]; }
                                { int p = r2x4_mid.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_mid.mask_clear;
                                  for (int p2 : pop8[pc]) RWB[p][p2] += wt * vk * v[off + sp.state_to_idx[base | r2x4_mid.scatter[p2]]]; }
                            }
                            l_pt1[t] += pt1_acc; l_hz2[t] += hz_acc;
                        });
                    }
                    for (auto& th : ts) th.join();

                    // Grad w.r.t. M2_H on this im slice
                    int sidx = 2 - M_env;
                    int np = n_pp[sidx];
                    std::vector<double> v_pp(np, 0.0); double gQQ = 0.0;
                    for (const auto& sl : r2x4_slices[sidx]) {
                        std::vector<double> Xblk(sl.nA * sl.nB), Xpq, Xqp, Xpp;
                        for (int i = 0; i < sl.nA * sl.nB; ++i) Xblk[i] = v[off + sl.tab[i]];
                        if (sl.dA > 0) { Xpq.assign(sl.dA * sl.nB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.dA, sl.nB, sl.nA, 1.0, pb.V_pc[sl.pcA].data(), sl.nA, Xblk.data(), sl.nB, 0.0, Xpq.data(), sl.nB); }
                        if (sl.dB > 0) { Xqp.assign(sl.nA * sl.dB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.nA, sl.dB, sl.nB, 1.0, Xblk.data(), sl.nB, pb.V_pc[sl.pcB].data(), sl.nB, 0.0, Xqp.data(), sl.dB); }
                        if (sl.dA > 0 && sl.dB > 0) {
                            Xpp.assign(sl.dA * sl.dB, 0.0);
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.dA, sl.dB, sl.nB, 1.0, Xpq.data(), sl.nB, pb.V_pc[sl.pcB].data(), sl.nB, 0.0, Xpp.data(), sl.dB);
                            for (int i = 0; i < sl.dA * sl.dB; ++i) v_pp[sl.pp_slot[i]] = Xpp[i];
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.dA, sl.nB, sl.dB, -1.0, Xpp.data(), sl.dB, pb.V_pc[sl.pcB].data(), sl.nB, 1.0, Xpq.data(), sl.nB);
                            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, sl.nA, sl.dB, sl.dA, -1.0, pb.V_pc[sl.pcA].data(), sl.nA, Xpp.data(), sl.dB, 1.0, Xqp.data(), sl.dB);
                        }
                        if (sl.dA > 0) {
                            std::vector<double> GPQ(sl.dA * sl.dA, 0.0);
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.dA, sl.dA, sl.nB, -wt, Xpq.data(), sl.nB, Xpq.data(), sl.nB, 0.0, GPQ.data(), sl.dA);
                            for (int a = 0; a < sl.dA; ++a) for (int b = 0; b < sl.dA; ++b)
                                GM_H[(pb.st_idx_pc[sl.pcA][a] * 16 + 15) * 256 + (pb.st_idx_pc[sl.pcA][b] * 16 + 15)] += GPQ[a * sl.dA + b];
                        }
                        if (sl.dB > 0) {
                            std::vector<double> GQP(sl.dB * sl.dB, 0.0);
                            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, sl.dB, sl.dB, sl.nA, -wt, Xqp.data(), sl.dB, Xqp.data(), sl.dB, 0.0, GQP.data(), sl.dB);
                            for (int a = 0; a < sl.dB; ++a) for (int b = 0; b < sl.dB; ++b)
                                GM_H[(15 * 16 + pb.st_idx_pc[sl.pcB][a]) * 256 + (15 * 16 + pb.st_idx_pc[sl.pcB][b])] += GQP[a * sl.dB + b];
                        }
                        std::vector<double> Xqq = Xblk;
                        if (sl.dA > 0) cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, sl.nA, sl.nB, sl.dA, -1.0, pb.V_pc[sl.pcA].data(), sl.nA, Xpq.data(), sl.nB, 1.0, Xqq.data(), sl.nB);
                        if (sl.dB > 0) cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.nA, sl.nB, sl.dB, -1.0, Xqp.data(), sl.dB, pb.V_pc[sl.pcB].data(), sl.nB, 1.0, Xqq.data(), sl.nB);
                        if (sl.dA > 0 && sl.dB > 0) {
                            std::vector<double> t(sl.dA * sl.nB, 0.0);
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.dA, sl.nB, sl.dB, 1.0, Xpp.data(), sl.dB, pb.V_pc[sl.pcB].data(), sl.nB, 0.0, t.data(), sl.nB);
                            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, sl.nA, sl.nB, sl.dA, -1.0, pb.V_pc[sl.pcA].data(), sl.nA, t.data(), sl.nB, 1.0, Xqq.data(), sl.nB);
                        }
                        gQQ += cblas_ddot(sl.nA * sl.nB, Xqq.data(), 1, Xqq.data(), 1);
                    }
                    for (int a = 0; a < np; ++a) for (int b = 0; b < np; ++b)
                        GM_H[(pp_sz[sidx][a].first * 16 + pp_sz[sidx][a].second) * 256 + (pp_sz[sidx][b].first * 16 + pp_sz[sidx][b].second)] -= wt * v_pp[a] * v_pp[b];
                    GM_H[255 * 256 + 255] -= wt * gQQ;
                }
                double pt1_tot = 0.0, hz2_tot = 0.0;
                for (int t = 0; t < nt; ++t) {
                    pt1_tot += l_pt1[t]; hz2_tot += l_hz2[t];
                    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                        GWP[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
                    }
                }
                double c_se = (Se == 0 ? 0.0 : (Se == 1 ? 2.0 : 4.0));
                g_cv2 += wt * (c_se - 4.0 * pt1_tot);
                g_h2 += wt * hz2_tot;
            }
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
        }
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, 256, 1.0, R90_2.data(), 256, GM_V.data(), 256, 0.0, tmpR.data(), 256);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, tmpR.data(), 256, R90_2.data(), 256, 1.0, GM_H.data(), 256);

        G4 = proj8.project_c4_traceless(G4);
        proj12.project_su2(G6);
        GWP = proj8.project_c4_sym(GWP);
        GWB = proj8.project_c2_sym(GWB);
        project_M256(GM_H);

        auto upd_mat = [&](Mat256& X, Mat256& vel, const Mat256& G, double mult) {
            double n = std::sqrt(mat256_norm2(G)); if (n < 1e-12) return;
            double sc = mult * lr / n;
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) { vel[i][j] = 0.5*vel[i][j] + sc*G[i][j]; X[i][j] += vel[i][j]; }
        };
        upd_mat(O4, vel4, G4, 1.0);
        upd_mat(W_P, velWP, GWP, 1.5);
        upd_mat(W_B, velWB, GWB, 1.5);
        { double n6 = std::sqrt(G6.norm2()); if (n6 > 1e-12) { double s6 = lr / n6;
          for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < O6.blk[pc].size(); ++i) {
              vel6.blk[pc][i] = 0.5*vel6.blk[pc][i] + s6*G6.blk[pc][i]; O6.blk[pc][i] += vel6.blk[pc][i]; } } }
        { double nM = std::sqrt(cblas_ddot(65536, GM_H.data(), 1, GM_H.data(), 1)); if (nM > 1e-12) { double sM = 1.5 * lr / nM;
          for (int i = 0; i < 65536; ++i) { velM[i] = 0.5*velM[i] + sM*GM_H[i]; M2_H[i] += velM[i]; } } }
        if (std::abs(g_cv0) > 1e-12) { vel_cv0 = 0.5*vel_cv0 + 0.3*lr*(g_cv0 > 0 ? 1.0 : -1.0); cv0 = std::max(0.0, cv0 + vel_cv0); }
        if (std::abs(g_cv2) > 1e-12) { vel_cv2 = 0.5*vel_cv2 + 0.3*lr*(g_cv2 > 0 ? 1.0 : -1.0); cv2 = std::max(0.0, cv2 + vel_cv2); }
        if (std::abs(g_h2)  > 1e-12) { vel_h2  = 0.5*vel_h2  + 0.3*lr*(g_h2  > 0 ? 1.0 : -1.0); h2  = std::clamp(h2 + vel_h2, 0.0, h_val); }

        if (no_imp >= 35) {
            lr *= 0.65; O4 = best_O4; O6 = best_O6; W_P = best_WP; W_B = best_WB; M2_H = best_M;
            cv0 = best_cv0; cv2 = best_cv2; h2 = best_h2;
            vel4 = mat256_zero(); vel6.zero(); velWP = mat256_zero(); velWB = mat256_zero();
            std::fill(velM.begin(), velM.end(), 0.0); vel_cv0 = vel_cv2 = vel_h2 = 0.0;
            no_imp = 0;
            if (lr < 5e-5) break;
        }
    }
    return 0;
}
