// Problem 98 Phase 25A: Direct 2-Cluster 2D RG (Rect2x4 carrying 100% of H_2D + SuperPlaq4x4, NO C_diamond9!)
// Tests whether eliminating the C_diamond9 bottleneck pushes 2D RG past g = 0.645 -> 0.655+!
// Exact zero-sum tiling of H_2D(g) on every even periodic box >= (4, 4):
//   H_Rect2x4(A, B) = 0.25*H_Plaq4(A) + 0.25*H_Plaq4(B) + H_bridge(A, B) + O_A(A) + O_B(B) - M2_H(A, B)
//   where O_A + O_B + R90(O_A + O_B)R90^T = 0 (exact zero-sum across the 4 Rect2x4s sharing each Plaq4).
//   H_SuperPlaq4x4 = 0.5*(M2_H(0,1) + M2_H(2,3) + M2_V(0,2) + M2_V(1,3))
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase25a_2d_direct_rg16.cpp -o phase25a_2d_direct_rg16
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
    // Project (GA, GB) onto { (OA, OB) : (OA + OB) + R90(OA + OB)R90^T = 0 }
    // Note: S = OA + OB must satisfy S + R90(S) = 0, while D = OA - OB is unconstrained!
    // Wait: S + R90(S) = 0 implies R180(S) = S and R90(S) = -S (exact B-irrep of C4!).
    // Orthogonal projection of S onto { S : S + R90(S) = 0 }:
    //   S_proj = 0.25 * (S - R90(S) + R180(S) - R270(S))
    void project_OA_OB(Mat256& GA, Mat256& GB) const {
        GA = project_su2(GA);
        GB = project_su2(GB);
        Mat256 S = mat256_zero(), D = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            S[i][j] = 0.5 * (GA[i][j] + GB[i][j]);
            D[i][j] = 0.5 * (GA[i][j] - GB[i][j]);
        }
        Mat256 Sp = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            Sp[i][j] = 0.25 * (S[i][j] - S[r90[i]][r90[j]] + S[r180[i]][r180[j]] - S[r270[i]][r270[j]]);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            GA[i][j] = Sp[i][j] + D[i][j];
            GB[i][j] = Sp[i][j] - D[i][j];
        }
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
        if (phi_d) { double ov = dot(v, *phi_d); cblas_daxpy(dim, -ov, phi_d->data(), 1, v.data(), 1); }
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

struct Plaq4Basis {
    static constexpr int d_eff = 15, D = 16;
    std::vector<double> V;
    std::array<int, 16> sz16{};
    std::array<std::vector<double>, 3> S16;
    std::vector<double> R90_16;
    std::array<std::vector<int>, 9> st_idx_pc;
    std::array<std::vector<double>, 9> V_pc;

    void init(double g, const PopTable& pt8, const std::array<int, 256>& r90) {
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
        R90_16.assign(D * D, 0.0);
        for (int a = 0; a < d_eff; ++a) for (int b = 0; b < d_eff; ++b) {
            double s = 0.0;
            for (int x = 0; x < 256; ++x) s += V[a * 256 + r90[x]] * V[b * 256 + x];
            R90_16[a * D + b] = s;
        }
        R90_16[d_eff * D + d_eff] = 1.0;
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

    PopTable pt8(8);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    Sz0Space sp16(16);

    SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
    r2x4_A.init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    r2x4_B.init({{{4,0}, {5,0}, {6,0}, {7,0}}});
    r2x4_mid.init({{{4,1}, {1,0}, {2,1}, {7,0}}});

    // Build H_Plaq4 (4 dimers + 4 intra-plaquette triangles) and H_bridge (2 inter-plaquette triangles on r2x4_mid)
    Mat256 H_plaq_pt = mat256_zero(), H_plaq_tri = mat256_zero(), H_mid_tri = mat256_zero();
    for (int d = 0; d < 4; ++d) {
        Mat256 pt = mat256_sdot(2*d, 2*d+1);
        for (int i = 0; i < 256; ++i) { pt[i][i] += 0.75; for (int j = 0; j < 256; ++j) H_plaq_pt[i][j] += pt[i][j]; }
    }
    int tris_plaq[4][2] = {{1, 1}, {3, 2}, {4, 3}, {6, 0}};
    for (auto& tr : tris_plaq) {
        Mat256 m1 = mat256_sdot(tr[0], 2*tr[1]), m2 = mat256_sdot(tr[0], 2*tr[1]+1);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_plaq_tri[i][j] += m1[i][j] + m2[i][j];
    }
    // On r2x4_mid = {{4,1}, {1,0}, {2,1}, {7,0}}, slots 0,3 are in B and slots 1,2 are in A.
    // Inter-plaquette triangles are {1, 1} (slot-spin 1 -> slot-dimer 1) and {4, 3} (slot-spin 4 -> slot-dimer 3)!
    int tris_mid[2][2] = {{1, 1}, {4, 3}};
    for (auto& tr : tris_mid) {
        Mat256 m1 = mat256_sdot(tr[0], 2*tr[1]), m2 = mat256_sdot(tr[0], 2*tr[1]+1);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_mid_tri[i][j] += m1[i][j] + m2[i][j];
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
            for (int b = 0; b < r2x4_nB[pcA]; ++b) {
                uint32_t sB = pt8.states_by_pc[pcB][b];
                r2x4_tab[pcA][a * r2x4_nB[pcA] + b] = sp16.state_to_idx[sA | (sB << 8)];
            }
        }
    }

    Plaq4Basis pb; pb.init(0.650, pt8, proj8.r90);
    const int D = Plaq4Basis::D;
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
    std::vector<double> R90_2(65536, 0.0);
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

    static std::array<std::vector<int>, 9> pop8;
    for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p);

    Mat256 OA = mat256_zero(), OB = mat256_zero();
    std::vector<double> M2_H(65536, 0.0);

    for (double g_test : {0.640, 0.645, 0.650, 0.655, 0.660}) {
        std::cout << "\n=== PHASE 25A: DIRECT 2-CLUSTER 2D RG (Rect2x4 + SuperPlaq4x4) g = " << g_test << " ===" << std::endl;
        Mat256 velA = mat256_zero(), velB = mat256_zero();
        Mat256 best_OA = OA, best_OB = OB;
        std::vector<double> velM(65536, 0.0), best_M = M2_H;
        double best_min = -1e9, lr = 0.015;
        int no_imp = 0;
        std::vector<double> wv2, wv3;

        for (int step = 1; step <= 600; ++step) {
            Mat256 HA = mat256_zero(), HB = mat256_zero(), Hmid = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                double hp = 0.25 * (H_plaq_pt[i][j] + g_test * H_plaq_tri[i][j]);
                HA[i][j] = hp + OA[i][j];
                HB[i][j] = hp + OB[i][j];
                Hmid[i][j] = g_test * H_mid_tri[i][j];
            }
            SparseMat256 sm_HA = SparseMat256::from_dense(HA);
            SparseMat256 sm_HB = SparseMat256::from_dense(HB);
            SparseMat256 sm_Hm = SparseMat256::from_dense(Hmid);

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
                              for (const auto& [col, val] : sm_HA.rows[p]) acc += val * x[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                            { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                              for (const auto& [col, val] : sm_HB.rows[p]) acc += val * x[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                            { int p = r2x4_mid.extract(s); uint32_t base = s & r2x4_mid.mask_clear;
                              for (const auto& [col, val] : sm_Hm.rows[p]) acc += val * x[sp16.state_to_idx[base | r2x4_mid.scatter[col]]]; }
                            y[k] = acc;
                        }
                    });
                }
                for (auto& th : ts) th.join();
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

            auto r2 = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv2, 55, 6, wv2.empty() ? nullptr : &wv2);
            auto r3 = lanczos_vec(dim3, nullptr, zero3, mv3, 55, 6, wv3.empty() ? nullptr : &wv3);
            wv2 = r2.vecs[0]; wv3 = r3.vecs[0];
            double cur_min = std::min(r2.lam_min, r3.lam_min);
            if (cur_min > best_min + 1e-7) {
                best_min = cur_min; best_OA = OA; best_OB = OB; best_M = M2_H; no_imp = 0;
            } else no_imp++;

            if (step == 1 || step % 25 == 0 || cur_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  step " << std::setw(4) << step
                          << ": L2=" << std::scientific << std::setprecision(4) << r2.lam_min
                          << " L3=" << r3.lam_min << " (best=" << best_min << ")"
                          << std::fixed << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (best_min > 2e-4) {
                auto v2 = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv2, 80, 2, nullptr, 987654321ULL);
                auto v3 = lanczos_vec(dim3, nullptr, zero3, mv3, 80, 2, nullptr, 987654321ULL);
                if (std::min(v2.lam_min, v3.lam_min) > 1e-4) {
                    std::cout << "  >>> CONFIRMED 2D DIRECT 2-CLUSTER RG COLD-80 POSITIVE AT g=" << g_test
                              << "!! (L2=" << std::scientific << v2.lam_min << ", L3=" << v3.lam_min << ") <<<" << std::fixed << std::endl;
                    OA = best_OA; OB = best_OB; M2_H = best_M;
                    std::string fname = "rg2d_direct_g" + std::to_string(int(std::round(g_test * 1000))) + ".bin";
                    std::ofstream fout(fname, std::ios::binary);
                    fout.write(reinterpret_cast<const char*>(&g_test), sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(OA[i].data()), 256 * sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(OB[i].data()), 256 * sizeof(double));
                    fout.write(reinterpret_cast<const char*>(M2_H.data()), 65536 * sizeof(double));
                    break;
                }
            }

            double beta = std::min(1200.0, std::max(80.0, 3.0 / std::max(5e-4, -cur_min)));
            double sw = 0.0;
            std::vector<double> w2(r2.evals.size()), w3(r3.evals.size());
            for (size_t r = 0; r < r2.evals.size(); ++r) { double d = r2.evals[r] - cur_min; w2[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w2[r]; }
            for (size_t r = 0; r < r3.evals.size(); ++r) { double d = r3.evals[r] - cur_min; w3[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w3[r]; }
            for (double& x : w2) x /= sw; for (double& x : w3) x /= sw;

            Mat256 GA = mat256_zero(), GB = mat256_zero();
            std::vector<double> GM_H(65536, 0.0), GM_V(65536, 0.0);

            for (size_t r = 0; r < w2.size(); ++r) if (w2[r] > 1e-4) {
                const auto& v = r2.vecs[r]; double wt = w2[r];
                const int dim2 = static_cast<int>(sp16.states.size());
                int nt = 8; std::vector<Mat256> lA(nt, mat256_zero()), lB(nt, mat256_zero());
                std::vector<std::thread> ts; int ch = (dim2 + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim2, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, t, lo, hi]() {
                        auto& RA = lA[t]; auto& RB = lB[t];
                        for (int k = lo; k < hi; ++k) {
                            double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                            uint32_t s = sp16.states[k];
                            { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                              for (int p2 : pop8[pc]) RA[p][p2] += wt * vk * v[sp16.state_to_idx[base | r2x4_A.scatter[p2]]]; }
                            { int p = r2x4_B.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                              for (int p2 : pop8[pc]) RB[p][p2] += wt * vk * v[sp16.state_to_idx[base | r2x4_B.scatter[p2]]]; }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                    GA[i][j] += lA[t][i][j]; GB[i][j] += lB[t][i][j];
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

            proj8.project_OA_OB(GA, GB);
            project_M256(GM_H);

            double nAB = std::sqrt(mat256_norm2(GA) + mat256_norm2(GB));
            double nM = std::sqrt(cblas_ddot(65536, GM_H.data(), 1, GM_H.data(), 1));
            double sAB = (nAB > 1e-12) ? (lr / nAB) : 0.0;
            double sM = (nM > 1e-12) ? (2.0 * lr / nM) : 0.0;
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                velA[i][j] = 0.5*velA[i][j] + sAB*GA[i][j]; OA[i][j] += velA[i][j];
                velB[i][j] = 0.5*velB[i][j] + sAB*GB[i][j]; OB[i][j] += velB[i][j];
            }
            for (int i = 0; i < 65536; ++i) { velM[i] = 0.5*velM[i] + sM*GM_H[i]; M2_H[i] += velM[i]; }

            if (no_imp >= 40) {
                lr *= 0.65; OA = best_OA; OB = best_OB; M2_H = best_M;
                velA = mat256_zero(); velB = mat256_zero(); std::fill(velM.begin(), velM.end(), 0.0);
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
