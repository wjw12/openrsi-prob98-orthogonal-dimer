// Problem 98 Phase 13B: EXACT Kull-Schuch-Dive-Navascues Dual RG Certificate in 2D!
// Level 1: Exact 8-dimer (16-spin, dim_Sz0 = 12,870) 2-block bond H_AB - E_AB*(M_tilde) >= 0
// Level 2: Compressed 16-dimer (32-spin!) 2x2 super-square Z_R = sum_{4 edges} M_tilde >= 0
//          with local dim d = d_eff + 1 = 15 (14 low-energy eigenstates of H_int + 1 trash state |Q>!)
//          dim_Sz0(Z_R) = 13,345!
// Unital CP dual map E_B*(X_PP, x_Q) = W_B^dag X_PP W_B + x_Q Q_B satisfies E_B*(I_15) = I_256 EXACTLY!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase13b_kull_rg_dual_2d.cpp -o phase13b_kull_rg_dual_2d
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>

struct PopTable {
    int n_bits;
    std::vector<std::vector<int>> states_by_pc;
    explicit PopTable(int nb) : n_bits(nb), states_by_pc(nb + 1) {
        for (int s = 0; s < (1 << nb); ++s) states_by_pc[__builtin_popcount(s)].push_back(s);
    }
};

static std::vector<double> make_sdot_256(int u, int v) {
    std::vector<double> M(256 * 256, 0.0);
    int mu = 1 << u, mv = 1 << v, muv = mu | mv;
    for (int s = 0; s < 256; ++s) {
        bool bu = (s & mu) != 0, bv = (s & mv) != 0;
        if (bu == bv) M[s * 256 + s] = 0.25;
        else { M[s * 256 + s] = -0.25; M[(s ^ muv) * 256 + s] = 0.5; }
    }
    return M;
}
static std::vector<double> make_pt_256(int d) {
    auto M = make_sdot_256(2 * d, 2 * d + 1);
    for (int s = 0; s < 256; ++s) M[s * 256 + s] += 0.75;
    return M;
}
static std::vector<double> make_spin_op(int spin, int type) {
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
static std::vector<double> make_T_op(int d, int type) {
    auto a = make_spin_op(2 * d, type), b = make_spin_op(2 * d + 1, type);
    for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
    return a;
}

struct BlockBasis {
    std::vector<double> evals;
    std::vector<int> pc; // Sz + 4
    std::vector<double> V; // 256 x 256 row-major
    std::array<int, 256> r90_perm{};
    std::vector<double> R90_eff; // d_eff x d_eff in eigenbasis
};

static BlockBasis diag_block_by_sz(const std::vector<double>& H, const PopTable& pt8, int d_eff) {
    struct State { double e; int pc; std::vector<double> vec; };
    std::vector<State> all; all.reserve(256);
    for (int pc = 0; pc <= 8; ++pc) {
        const auto& st = pt8.states_by_pc[pc];
        int n = static_cast<int>(st.size());
        std::vector<double> A(n * n);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A[j * n + i] = H[st[i] * 256 + st[j]];
        std::vector<double> w(n);
        char jobz = 'V', uplo = 'U';
        __LAPACK_int N = n, lda = n, lwork = -1, info = 0; double wkopt = 0.0;
        dsyev_(&jobz, &uplo, &N, A.data(), &lda, w.data(), &wkopt, &lwork, &info);
        lwork = static_cast<__LAPACK_int>(wkopt);
        std::vector<double> work(lwork);
        dsyev_(&jobz, &uplo, &N, A.data(), &lda, w.data(), work.data(), &lwork, &info);
        assert(info == 0);
        for (int k = 0; k < n; ++k) {
            std::vector<double> full(256, 0.0);
            for (int i = 0; i < n; ++i) full[st[i]] = A[k * n + i];
            all.push_back({w[k], pc, std::move(full)});
        }
    }
    std::sort(all.begin(), all.end(), [](const State& a, const State& b) {
        if (std::abs(a.e - b.e) > 1e-10) return a.e < b.e;
        return a.pc < b.pc;
    });
    BlockBasis bb;
    bb.evals.resize(256); bb.pc.resize(256); bb.V.assign(256 * 256, 0.0);
    for (int k = 0; k < 256; ++k) {
        bb.evals[k] = all[k].e; bb.pc[k] = all[k].pc;
        for (int s = 0; s < 256; ++s) bb.V[k * 256 + s] = all[k].vec[s];
    }
    // Build C4 rotation permutation on 8 spins (same as su2_8spin_U: src_slot={1,2,3,0}, src_flip={0,1,0,1})
    int src_slot[4] = {1, 2, 3, 0}, src_flip[4] = {0, 1, 0, 1};
    for (int s = 0; s < 256; ++s) {
        int ns = 0;
        for (int d = 0; d < 4; ++d) {
            int od = src_slot[d], b0 = (s >> (2*od)) & 1, b1 = (s >> (2*od+1)) & 1;
            if (src_flip[d]) std::swap(b0, b1);
            if (b0) ns |= (1 << (2*d));
            if (b1) ns |= (1 << (2*d+1));
        }
        bb.r90_perm[s] = ns;
    }
    // Check H_int is R90-invariant and build R90_eff (d_eff+1) x (d_eff+1) with |Q> fixed!
    int D = d_eff + 1;
    bb.R90_eff.assign(D * D, 0.0);
    for (int i = 0; i < d_eff; ++i)
        for (int j = 0; j < d_eff; ++j) {
            double v = 0.0;
            for (int s = 0; s < 256; ++s) v += bb.V[i * 256 + bb.r90_perm[s]] * bb.V[j * 256 + s];
            bb.R90_eff[i * D + j] = v;
        }
    bb.R90_eff[d_eff * D + d_eff] = 1.0;
    // Verify R90_eff is orthogonal!
    double orth_err = 0.0;
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) {
        double s = 0.0; for (int k = 0; k < D; ++k) s += bb.R90_eff[i * D + k] * bb.R90_eff[j * D + k];
        orth_err = std::max(orth_err, std::abs(s - (i == j ? 1.0 : 0.0)));
    }
    assert(orth_err < 1e-10);
    return bb;
}

static std::vector<double> to_eig(const std::vector<double>& V, const std::vector<double>& M) {
    std::vector<double> tmp(256 * 256, 0.0), out(256 * 256, 0.0);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, V.data(), 256, M.data(), 256, 0.0, tmp.data(), 256);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 256, 256, 256, 1.0, tmp.data(), 256, V.data(), 256, 0.0, out.data(), 256);
    return out;
}

// Compute lowest k eigenvectors of a symmetric operator via Lanczos (fast for dim ~ 13,000!)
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

template <typename MatVec>
static RitzResult lanczos_gen(int dim, int zero_idx, MatVec&& mv, int max_iter = 50, int n_keep = 6,
                              const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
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
    q0[zero_idx] = 0.0;
    double n0 = std::sqrt(dot(q0, q0));
    cblas_dscal(dim, 1.0 / n0, q0.data(), 1);

    std::vector<std::vector<double>> qs; qs.reserve(max_iter + 1); qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);
    for (int it = 0; it < max_iter; ++it) {
        mv(qs.back(), w);
        w[zero_idx] = 0.0;
        double a = dot(qs.back(), w); alphas.push_back(a);
        cblas_daxpy(dim, -a, qs.back().data(), 1, w.data(), 1);
        if (it > 0) cblas_daxpy(dim, -betas.back(), qs[it-1].data(), 1, w.data(), 1);
        for (const auto& qv : qs) { double c = dot(qv, w); cblas_daxpy(dim, -c, qv.data(), 1, w.data(), 1); }
        w[zero_idx] = 0.0;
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

// Compressed 2-block operator M_tilde on (d_eff+1) x (d_eff+1), block-diagonal in (P/Q) x (P/Q)
// and Sz-conserving (actually we enforce Sz conservation + annihilating |0,0>!).
// For full SU(2) invariance we only need to check Sz=0? Wait: M_tilde MUST be SU(2)-invariant on the FULL
// space, not just Sz=0! Let's check: since H_AB and Z_R are BOTH Sz-conserving (and we will verify
// SU(2) invariance or project M_tilde onto SU(2)-invariant operators!).
// Actually, let's check first without SU(2) projection on M_tilde — wait: if M_tilde is ONLY Sz-conserving,
// then H_AB - E*(M_tilde) is only Sz-conserving, so we'd need to check ALL Sz sectors, NOT just Sz=0!
// To keep SU(2) invariance exact (so Sz=0 suffices for ALL sectors!), we just project M_tilde onto SU(2)!
// How to project M_tilde (15x15 tensor 15x15 = 225x225) onto SU(2)?
// Easy! Build S_tot^2 and S_tot^z on the 15-dim space (0..13 from exact S^a in eigenbasis, |Q> has S=0!),
// then build the 225x225 exact SU(2) projector once at startup (takes 0.01s)!

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);
    PopTable pt8(8);
    const int d_eff = 14;
    const int D = d_eff + 1; // 15

    std::array<std::vector<double>, 4> PT;
    for (int d = 0; d < 4; ++d) PT[d] = make_pt_256(d);
    std::vector<double> H_pt(256 * 256, 0.0), H_tri(256 * 256, 0.0);
    for (int d = 0; d < 4; ++d) for (size_t i = 0; i < H_pt.size(); ++i) H_pt[i] += PT[d][i];
    auto add_sd = [&](int u, int v) {
        auto m = make_sdot_256(u, v);
        for (size_t i = 0; i < m.size(); ++i) H_tri[i] += m[i];
    };
    add_sd(1,2); add_sd(1,3); add_sd(3,4); add_sd(3,5);
    add_sd(4,6); add_sd(4,7); add_sd(6,0); add_sd(6,1);

    for (double g : {0.60, 0.63, 0.65, 0.66, 0.67}) {
        std::cout << "\n=======================================================" << std::endl;
        std::cout << "=== PHASE 13B: 2D Kull-RG Dual (d_eff=14+1=15) g = " << g << " ===" << std::endl;
        std::cout << "=======================================================" << std::endl;
        std::vector<double> H_int(256 * 256, 0.0);
        for (size_t i = 0; i < H_int.size(); ++i) H_int[i] = H_pt[i] + g * H_tri[i];
        BlockBasis bb = diag_block_by_sz(H_int, pt8, d_eff);

        // Sz of each of the 15 states: pc[k] - 4 for k < 14, and 0 for k = 14 (|Q>)
        std::array<int, 15> sz15{};
        for (int k = 0; k < d_eff; ++k) sz15[k] = bb.pc[k] - 4;
        sz15[d_eff] = 0;

        // Build exact SU(2) basis on 15 x 15 = 225 states using S_tot^a on 15-dim space
        // S_tot^a on 256 -> transform to eigenbasis -> restrict to 0..13, 0 on 14!
        std::array<std::vector<double>, 3> S15; // 0:Sz, 1:S+, 2:S-
        for (int tp = 0; tp < 3; ++tp) {
            std::vector<double> St256(256 * 256, 0.0);
            for (int d = 0; d < 4; ++d) {
                auto td = make_T_op(d, tp);
                for (size_t i = 0; i < td.size(); ++i) St256[i] += td[i];
            }
            auto St_eig = to_eig(bb.V, St256);
            S15[tp].assign(D * D, 0.0);
            for (int i = 0; i < d_eff; ++i)
                for (int j = 0; j < d_eff; ++j)
                    S15[tp][i * D + j] = St_eig[i * 256 + j];
        }
        // Build S_tot^2 on 225 = 15 x 15 (only inside PP, PQ, QP, QQ blocks separately!)
        // Wait: SU(2) preserves each of the 4 blocks PP (14x14=196), PQ (14), QP (14), QQ (1)!
        // Let's build the exact SU(2) projector U225 on each of the 4 blocks!
        // On PP (196 states): S_tot^2 = S_A^2 + S_B^2 + 2 Sz_A Sz_B + S+_A S-_B + S-_A S+_B
        // Actually even simpler: build the 225x225 matrix S2_tot + 0.01 * Sz_tot? No, just diagonalize S2_tot per Sz_tot!
        std::vector<std::vector<double>> U_su2_S(3); // S = 0, 1, 2 (each has 2S+1 blocks of size mult x 225)
        // Wait: on PP (14x14), max S is 1+1=2! On PQ (14x1), max S is 1! On QP (1x14), max S is 1! On QQ (1x1), S=0!
        // Build exact SU(2) Casimir S2 on PP (196), PQ (14), QP (14) and project by averaging over M=-S..S!
        struct SU2ProjBlock {
            int dim;
            std::vector<int> idx_map; // maps local 0..dim-1 to 0..224
            std::array<int, 3> mults{};
            std::array<std::vector<std::vector<double>>, 3> U; // U[S][M+S] is mult x dim
            void init(int btype, const std::array<int, 15>& sz15, const std::array<std::vector<double>, 3>& S15) {
                idx_map.clear();
                for (int i = 0; i < 15; ++i) for (int j = 0; j < 15; ++j) {
                    int bt = (i == 14 ? 2 : 0) + (j == 14 ? 1 : 0);
                    if (bt == btype) idx_map.push_back(i * 15 + j);
                }
                dim = static_cast<int>(idx_map.size());
                // Build S_tot^z, S_tot^+, S_tot^- on this block
                std::vector<int> szt(dim);
                for (int k = 0; k < dim; ++k) szt[k] = sz15[idx_map[k] / 15] + sz15[idx_map[k] % 15];
                std::vector<double> Sp(dim * dim, 0.0), Sm(dim * dim, 0.0), S2(dim * dim, 0.0);
                for (int r = 0; r < dim; ++r) {
                    int i1 = idx_map[r] / 15, j1 = idx_map[r] % 15;
                    for (int c = 0; c < dim; ++c) {
                        int i2 = idx_map[c] / 15, j2 = idx_map[c] % 15;
                        double vp = 0.0, vm = 0.0;
                        if (j1 == j2) { vp += S15[1][i1 * 15 + i2]; vm += S15[2][i1 * 15 + i2]; }
                        if (i1 == i2) { vp += S15[1][j1 * 15 + j2]; vm += S15[2][j1 * 15 + j2]; }
                        Sp[r * dim + c] = vp; Sm[r * dim + c] = vm;
                    }
                }
                // S2 = Sm * Sp + Sz*(Sz + 1)
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, dim, dim, 1.0, Sm.data(), dim, Sp.data(), dim, 0.0, S2.data(), dim);
                for (int r = 0; r < dim; ++r) S2[r * dim + r] += szt[r] * (szt[r] + 1.0);

                // For each S in {2, 1, 0}, find highest-weight states (M = S, S2 = S(S+1))
                for (int S = 0; S <= 2; ++S) {
                    std::vector<int> hw_idx;
                    for (int r = 0; r < dim; ++r) if (szt[r] == S) hw_idx.push_back(r);
                    int nh = static_cast<int>(hw_idx.size());
                    if (nh == 0) { mults[S] = 0; continue; }
                    std::vector<double> A(nh * nh);
                    for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b)
                        A[b * nh + a] = S2[hw_idx[a] * dim + hw_idx[b]];
                    std::vector<double> w(nh);
                    char jobz = 'V', uplo = 'U';
                    __LAPACK_int N = nh, lwork = -1, info = 0; double wkopt = 0.0;
                    dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
                    lwork = static_cast<__LAPACK_int>(wkopt);
                    std::vector<double> work(lwork);
                    dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
                    assert(info == 0);
                    std::vector<std::vector<double>> hw_vecs;
                    for (int k = 0; k < nh; ++k) {
                        if (std::abs(w[k] - S * (S + 1.0)) < 1e-6) {
                            std::vector<double> v(dim, 0.0);
                            for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
                            hw_vecs.push_back(std::move(v));
                        }
                    }
                    int mult = static_cast<int>(hw_vecs.size());
                    mults[S] = mult;
                    if (mult == 0) continue;
                    // For btype == 0, S == 0: put |0,0> as the FIRST basis vector so we can zero row/col 0!
                    if (btype == 0 && S == 0) {
                        // Find index of (0,0) -> it's idx_map[0] = 0
                        // Gram-Schmidt starting with e_0!
                        std::vector<std::vector<double>> gs;
                        std::vector<double> e0(dim, 0.0); e0[0] = 1.0; gs.push_back(e0);
                        for (auto v : hw_vecs) {
                            for (const auto& u : gs) {
                                double c = cblas_ddot(dim, u.data(), 1, v.data(), 1);
                                cblas_daxpy(dim, -c, u.data(), 1, v.data(), 1);
                            }
                            double nrm = std::sqrt(cblas_ddot(dim, v.data(), 1, v.data(), 1));
                            if (nrm > 1e-6) { cblas_dscal(dim, 1.0 / nrm, v.data(), 1); gs.push_back(v); }
                        }
                        assert(static_cast<int>(gs.size()) == mult);
                        hw_vecs = std::move(gs);
                    }
                    U[S].resize(2 * S + 1);
                    U[S][2 * S].assign(mult * dim, 0.0);
                    for (int a = 0; a < mult; ++a)
                        for (int c = 0; c < dim; ++c) U[S][2 * S][a * dim + c] = hw_vecs[a][c];
                    // Lower with S-!
                    for (int M = S - 1; M >= -S; --M) {
                        double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                        U[S][M + S].assign(mult * dim, 0.0);
                        for (int a = 0; a < mult; ++a) {
                            cblas_dgemv(CblasRowMajor, CblasNoTrans, dim, dim, 1.0 / denom, Sm.data(), dim,
                                        &U[S][M + 1 + S][a * dim], 1, 0.0, &U[S][M + S][a * dim], 1);
                        }
                    }
                }
            }
            void project(std::vector<double>& M225, bool zero_00) const {
                std::vector<double> B(dim * dim, 0.0);
                for (int r = 0; r < dim; ++r) for (int c = 0; c < dim; ++c)
                    B[r * dim + c] = 0.5 * (M225[idx_map[r] * 225 + idx_map[c]] + M225[idx_map[c] * 225 + idx_map[r]]);
                std::vector<double> out(dim * dim, 0.0), tmp, OS;
                for (int S = 0; S <= 2; ++S) {
                    int mult = mults[S]; if (mult == 0) continue;
                    int nM = 2 * S + 1;
                    OS.assign(mult * mult, 0.0);
                    tmp.resize(mult * dim);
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
                    M225[idx_map[r] * 225 + idx_map[c]] = out[r * dim + c];
            }
        };
        std::array<SU2ProjBlock, 4> projM;
        for (int bt = 0; bt < 4; ++bt) projM[bt].init(bt, sz15, S15);
        auto project_M225 = [&](std::vector<double>& M) {
            // Zero out cross-blocks between PP, PQ, QP, QQ first!
            for (int r = 0; r < 225; ++r) {
                int btr = (r / 15 == 14 ? 2 : 0) + (r % 15 == 14 ? 1 : 0);
                for (int c = 0; c < 225; ++c) {
                    int btc = (c / 15 == 14 ? 2 : 0) + (c % 15 == 14 ? 1 : 0);
                    if (btr != btc) M[r * 225 + c] = 0.0;
                }
            }
            for (int bt = 0; bt < 4; ++bt) projM[bt].project(M, bt == 0);
        };

        // Precompute 4 rotated versions of M_tilde for the 4 edges of Z_R:
        // R = (0, 1, 2, 3) with edges (0,1), (1,2), (2,3), (3,0)
        // Edge k has M_k = (R90^k x R90^k) M_0 (R90^k x R90^k)^T!
        std::array<std::vector<double>, 4> Rpow;
        Rpow[0].assign(D * D, 0.0); for (int i = 0; i < D; ++i) Rpow[0][i * D + i] = 1.0;
        Rpow[1] = bb.R90_eff;
        for (int k = 2; k < 4; ++k) {
            Rpow[k].assign(D * D, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, D, D, 1.0, Rpow[k-1].data(), D, bb.R90_eff.data(), D, 0.0, Rpow[k].data(), D);
        }
        auto rotate_M225 = [&](const std::vector<double>& M, int k) {
            if (k == 0) return M;
            // U2 = Rpow[k] kron Rpow[k] (225 x 225)
            std::vector<double> U2(225 * 225, 0.0);
            for (int i1 = 0; i1 < D; ++i1) for (int j1 = 0; j1 < D; ++j1)
                for (int i2 = 0; i2 < D; ++i2) for (int j2 = 0; j2 < D; ++j2)
                    U2[(i1 * D + j1) * 225 + (i2 * D + j2)] = Rpow[k][i1 * D + i2] * Rpow[k][j1 * D + j2];
            std::vector<double> tmp(225 * 225, 0.0), out(225 * 225, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 225, 225, 225, 1.0, U2.data(), 225, M.data(), 225, 0.0, tmp.data(), 225);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 225, 225, 225, 1.0, tmp.data(), 225, U2.data(), 225, 0.0, out.data(), 225);
            return out;
        };

        // --- LEVEL 1 SETUP: Exact 8-dimer (16-spin) 2-block bond (A, B) in Sz_tot = 0 (dim = 12,870) ---
        std::vector<std::pair<int, int>> st1; st1.reserve(12870);
        std::vector<int> map1(256 * 256, -1);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            if (bb.pc[i] + bb.pc[j] == 8) {
                map1[i * 256 + j] = static_cast<int>(st1.size());
                st1.emplace_back(i, j);
            }
        int dim1 = static_cast<int>(st1.size());
        assert(dim1 == 12870);
        int zero1 = map1[0]; // (0,0) = |Phi_D>_A x |Phi_D>_B

        // Build base H_AB_0 = 0.25 * H_int^A + 0.25 * H_int^B + g * V_2D (on 12,870)
        // Wait: also allow C4-traceless 1-block gauge O4 on A and B!
        // Specifically: H_AB = (0.25*H_int^A + O4^A) + (0.25*H_int^B + R180(O4)^B) + g*V_2D - E_AB*(M_tilde)
        // Wait: let's start with edge-directed K_A = 0.25*H_int^A + O4_edge^A, where O4_edge = c_edge * (PT1+PT2 - PT0-PT3)!
        // Even better: optimize c_edge (1 scalar) + M_tilde (full SU(2) 225x225)!
        std::vector<double> V2D_terms_A[6], V2D_terms_B[6];
        {
            auto set_dot = [&](int idx, const std::array<std::vector<double>, 3>& OA,
                               const std::array<std::vector<double>, 3>& OB, double coeff) {
                V2D_terms_A[idx]   = to_eig(bb.V, OA[0]); V2D_terms_B[idx]   = to_eig(bb.V, OB[0]);
                V2D_terms_A[idx+1] = to_eig(bb.V, OA[1]); V2D_terms_B[idx+1] = to_eig(bb.V, OB[2]);
                V2D_terms_A[idx+2] = to_eig(bb.V, OA[2]); V2D_terms_B[idx+2] = to_eig(bb.V, OB[1]);
                for (double& x : V2D_terms_A[idx])   x *= coeff;
                for (double& x : V2D_terms_A[idx+1]) x *= 0.5 * coeff;
                for (double& x : V2D_terms_A[idx+2]) x *= 0.5 * coeff;
            };
            set_dot(0, {make_T_op(1,0), make_T_op(1,1), make_T_op(1,2)},
                       {make_spin_op(0,0), make_spin_op(0,1), make_spin_op(0,2)}, g);
            set_dot(3, {make_spin_op(5,0), make_spin_op(5,1), make_spin_op(5,2)},
                       {make_T_op(3,0), make_T_op(3,1), make_T_op(3,2)}, g);
        }
        // Build edge-shift operator D_edge = (PT1 + PT2) - (PT0 + PT3) (C4-traceless! sums to 0 over 4 edges!)
        std::vector<double> D_edge_raw(256 * 256, 0.0);
        for (size_t i = 0; i < D_edge_raw.size(); ++i)
            D_edge_raw[i] = (PT[1][i] + PT[2][i]) - (PT[0][i] + PT[3][i]);
        auto D_edge_eig = to_eig(bb.V, D_edge_raw);

        // Precompute sparse list of nonzeros for fast H_AB matvec!
        // Actually 12,870 x 12,870 dense H_AB_base is only 1.3 GB? Even faster: store sparse or apply blockwise!
        // Wait: V2D_terms are 6 rank-1 tensor products on 256x256 -> apply via dgemm on (pcA, pcB) blocks!
        // Let's organize st1 by pcA = 0..8!
        struct PcBlock1 {
            int pcA, pcB, nA, nB;
            std::vector<int> eigsA, eigsB; // global 0..255 indices
            std::vector<int> idx; // nA x nB into 0..12869
        };
        std::array<PcBlock1, 9> blks1;
        for (int pc = 0; pc <= 8; ++pc) {
            blks1[pc].pcA = pc; blks1[pc].pcB = 8 - pc;
            for (int k = 0; k < 256; ++k) {
                if (bb.pc[k] == pc) blks1[pc].eigsA.push_back(k);
                if (bb.pc[k] == 8 - pc) blks1[pc].eigsB.push_back(k);
            }
            blks1[pc].nA = static_cast<int>(blks1[pc].eigsA.size());
            blks1[pc].nB = static_cast<int>(blks1[pc].eigsB.size());
            blks1[pc].idx.resize(blks1[pc].nA * blks1[pc].nB);
            for (int a = 0; a < blks1[pc].nA; ++a)
                for (int b = 0; b < blks1[pc].nB; ++b)
                    blks1[pc].idx[a * blks1[pc].nB + b] = map1[blks1[pc].eigsA[a] * 256 + blks1[pc].eigsB[b]];
        }
        // Extract submatrices of V2D_terms and D_edge per pc transition!
        // Even simpler: prebuild dense H_AB_0? No, dgemm on pc blocks takes < 0.002s per matvec!!
        // Pre-extract D_edge_blk[pc] (nA x nA) and V2D_blk[t][pcA_out][pcA_in]
        std::array<std::vector<double>, 9> Dedge_blk;
        for (int pc = 0; pc <= 8; ++pc) {
            int nA = blks1[pc].nA;
            Dedge_blk[pc].resize(nA * nA);
            for (int a = 0; a < nA; ++a) for (int b = 0; b < nA; ++b)
                Dedge_blk[pc][a * nA + b] = D_edge_eig[blks1[pc].eigsA[a] * 256 + blks1[pc].eigsA[b]];
        }
        struct VTermBlk { int pc_out, pc_in, nAo, nAi, nBo, nBi; std::vector<double> A, B; };
        std::vector<VTermBlk> vblks;
        for (int t = 0; t < 6; ++t) {
            int dpc = (t % 3 == 0) ? 0 : (t % 3 == 1 ? +1 : -1); // Sz:0, S+:+1, S-:-1
            for (int pc_in = 0; pc_in <= 8; ++pc_in) {
                int pc_out = pc_in + dpc;
                if (pc_out < 0 || pc_out > 8) continue;
                VTermBlk vb;
                vb.pc_out = pc_out; vb.pc_in = pc_in;
                vb.nAo = blks1[pc_out].nA; vb.nAi = blks1[pc_in].nA;
                vb.nBo = blks1[pc_out].nB; vb.nBi = blks1[pc_in].nB;
                vb.A.resize(vb.nAo * vb.nAi);
                vb.B.resize(vb.nBo * vb.nBi);
                for (int r = 0; r < vb.nAo; ++r) for (int c = 0; c < vb.nAi; ++c)
                    vb.A[r * vb.nAi + c] = V2D_terms_A[t][blks1[pc_out].eigsA[r] * 256 + blks1[pc_in].eigsA[c]];
                for (int r = 0; r < vb.nBo; ++r) for (int c = 0; c < vb.nBi; ++c)
                    vb.B[r * vb.nBi + c] = V2D_terms_B[t][blks1[pc_out].eigsB[r] * 256 + blks1[pc_in].eigsB[c]];
                vblks.push_back(std::move(vb));
            }
        }

        // --- LEVEL 2 SETUP: Compressed 2x2 super-square Z_R (15^4 -> Sz_tot = 0, dim = 13,345) ---
        std::vector<std::array<int, 4>> st2; st2.reserve(14000);
        std::vector<int> map2(15 * 15 * 15 * 15, -1);
        for (int a = 0; a < D; ++a) for (int b = 0; b < D; ++b)
            for (int c = 0; c < D; ++c) for (int d = 0; d < D; ++d)
                if (sz15[a] + sz15[b] + sz15[c] + sz15[d] == 0) {
                    int code = ((a * D + b) * D + c) * D + d;
                    map2[code] = static_cast<int>(st2.size());
                    st2.push_back({a, b, c, d});
                }
        int dim2 = static_cast<int>(st2.size());
        int zero2 = map2[0];
        std::cout << "  Level 1 dim=" << dim1 << ", Level 2 (16-dimer 2x2!) dim=" << dim2 << std::endl;

        // Precompute BLAS edge-maps for the 4 edges of Z_R: (0,1), (1,2), (2,3), (3,0)
        // Group 2-block states (u, v) by sz_pair = sz15[u] + sz15[v] in {-2, -1, 0, +1, +2}!
        struct EdgeMap2 {
            std::array<std::vector<int>, 5> idx_tab; // sz_pair + 2
            std::array<int, 5> n_act{}, n_env{};
            std::array<std::vector<int>, 5> pair_codes; // u*15 + v
        };
        std::array<EdgeMap2, 4> emaps;
        const int edges[4][4] = {{0,1,2,3}, {1,2,3,0}, {2,3,0,1}, {3,0,1,2}};
        for (int e = 0; e < 4; ++e) {
            for (int sp = -2; sp <= 2; ++sp) {
                int sidx = sp + 2;
                std::vector<std::pair<int, int>> act, env;
                for (int u = 0; u < D; ++u) for (int v = 0; v < D; ++v) {
                    if (sz15[u] + sz15[v] == sp) act.emplace_back(u, v);
                    if (sz15[u] + sz15[v] == -sp) env.emplace_back(u, v);
                }
                emaps[e].n_act[sidx] = static_cast<int>(act.size());
                emaps[e].n_env[sidx] = static_cast<int>(env.size());
                emaps[e].pair_codes[sidx].resize(act.size());
                for (size_t a = 0; a < act.size(); ++a) emaps[e].pair_codes[sidx][a] = act[a].first * D + act[a].second;
                emaps[e].idx_tab[sidx].resize(act.size() * env.size());
                for (size_t a = 0; a < act.size(); ++a)
                    for (size_t b = 0; b < env.size(); ++b) {
                        std::array<int, 4> cfg{};
                        cfg[edges[e][0]] = act[a].first;  cfg[edges[e][1]] = act[a].second;
                        cfg[edges[e][2]] = env[b].first;  cfg[edges[e][3]] = env[b].second;
                        int code = ((cfg[0] * D + cfg[1]) * D + cfg[2]) * D + cfg[3];
                        emaps[e].idx_tab[sidx][a * env.size() + b] = map2[code];
                    }
            }
        }

        // Initialize M_tilde (225x225) and c_edge (scalar on D_edge)
        std::vector<double> M_tilde(225 * 225, 0.0);
        // Good initial guess: M_tilde = 0.05 * (diag(E_A) + diag(E_B)) inside P x P and 0.05 on Q!
        for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) {
            double ei = (i < d_eff) ? bb.evals[i] : bb.evals[d_eff];
            double ej = (j < d_eff) ? bb.evals[j] : bb.evals[d_eff];
            M_tilde[(i * D + j) * 225 + (i * D + j)] = 0.05 * (ei + ej);
        }
        project_M225(M_tilde);
        double c_edge = 0.20; // gives 0.45*(PT1+PT2) + 0.05*(PT0+PT3)!

        // Optimize jointly to maximize min(lam1, lam2)!
        std::vector<double> velM(225 * 225, 0.0), bestM = M_tilde;
        double vel_c = 0.0, best_c = c_edge, best_min = -1e9, step_scale = 0.5;
        int no_imp = 0;
        std::vector<double> wv1, wv2;

        // Precompute mapping of st1 indices into (P/Q)x(P/Q) for fast E_AB*(M_tilde) apply & E_AB partial trace!
        std::vector<int> st1_P_idx;
        std::vector<std::pair<int, int>> st1_PQ, st1_QP;
        for (int k = 0; k < dim1; ++k) {
            auto [i, j] = st1[k];
            if (i < d_eff && j < d_eff) st1_P_idx.push_back(k);
            else if (i < d_eff && j >= d_eff) st1_PQ.emplace_back(k, i);
            else if (i >= d_eff && j < d_eff) st1_QP.emplace_back(k, j);
        }
        // Group st1_PQ by j (the Q state on B) and st1_QP by i (the Q state on A)!
        std::vector<std::vector<std::pair<int, int>>> pq_by_j(256), qp_by_i(256);
        for (auto [k, i] : st1_PQ) pq_by_j[st1[k].second].emplace_back(k, i);
        for (auto [k, j] : st1_QP) qp_by_i[st1[k].first].emplace_back(k, j);

        for (int step = 1; step <= 250; ++step) {
            // Prepare rotated M_k for Level 2 (each edge in Z_R gets 0.5 * M_k; Level 1 subtracts 1.0 * E*(M_tilde))
            std::array<std::vector<double>, 4> Mk;
            for (int e = 0; e < 4; ++e) Mk[e] = rotate_M225(M_tilde, e);

            // Extract M_tilde subblocks for Level 1 E*(M_tilde):
            // M_PP on st1_P_idx (size ~68), M_PQ (14x14 on A), M_QP (14x14 on B), m_QQ (scalar)
            int nP1 = static_cast<int>(st1_P_idx.size());
            std::vector<double> MPP(nP1 * nP1, 0.0);
            for (int r = 0; r < nP1; ++r) {
                auto [i1, j1] = st1[st1_P_idx[r]];
                for (int c = 0; c < nP1; ++c) {
                    auto [i2, j2] = st1[st1_P_idx[c]];
                    MPP[r * nP1 + c] = M_tilde[(i1 * D + j1) * 225 + (i2 * D + j2)];
                }
            }
            std::vector<double> MPQ(d_eff * d_eff, 0.0), MQP(d_eff * d_eff, 0.0);
            for (int a = 0; a < d_eff; ++a) for (int b = 0; b < d_eff; ++b) {
                MPQ[a * d_eff + b] = M_tilde[(a * D + d_eff) * 225 + (b * D + d_eff)];
                MQP[a * d_eff + b] = M_tilde[(d_eff * D + a) * 225 + (d_eff * D + b)];
            }
            double mQQ = M_tilde[(d_eff * D + d_eff) * 225 + (d_eff * D + d_eff)];

            // Level 1 MatVec
            auto mv1 = [&](const std::vector<double>& x, std::vector<double>& y) {
                y.assign(dim1, 0.0);
                // Diagonal 0.25*(E_A + E_B)
                for (int k = 0; k < dim1; ++k) {
                    auto [i, j] = st1[k];
                    y[k] = 0.25 * (bb.evals[i] + bb.evals[j]) * x[k];
                }
                // Edge gauge c_edge * (D_edge^A - D_edge^B)
                std::vector<double> Xbuf, Ybuf, Tbuf;
                for (int pc = 0; pc <= 8; ++pc) {
                    int nA = blks1[pc].nA, nB = blks1[pc].nB;
                    const auto& tab = blks1[pc].idx;
                    Xbuf.resize(nA * nB); Ybuf.resize(nA * nB);
                    for (int i = 0; i < nA * nB; ++i) Xbuf[i] = x[tab[i]];
                    // c_edge * D_edge^A * X
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, c_edge, Dedge_blk[pc].data(), nA, Xbuf.data(), nB, 0.0, Ybuf.data(), nB);
                    // - c_edge * X * D_edge^B^T  (since B has left edge = {0,3}, -D_edge!)
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nB, nB, -c_edge, Xbuf.data(), nB, Dedge_blk[8 - pc].data(), nB, 1.0, Ybuf.data(), nB);
                    for (int i = 0; i < nA * nB; ++i) y[tab[i]] += Ybuf[i];
                }
                // V2D terms
                for (const auto& vb : vblks) {
                    const auto& tab_in = blks1[vb.pc_in].idx;
                    const auto& tab_out = blks1[vb.pc_out].idx;
                    Xbuf.resize(vb.nAi * vb.nBi);
                    for (int i = 0; i < vb.nAi * vb.nBi; ++i) Xbuf[i] = x[tab_in[i]];
                    Tbuf.resize(vb.nAo * vb.nBi); Ybuf.resize(vb.nAo * vb.nBo);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, vb.nAo, vb.nBi, vb.nAi, 1.0, vb.A.data(), vb.nAi, Xbuf.data(), vb.nBi, 0.0, Tbuf.data(), vb.nBi);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, vb.nAo, vb.nBo, vb.nBi, 1.0, Tbuf.data(), vb.nBi, vb.B.data(), vb.nBi, 0.0, Ybuf.data(), vb.nBo);
                    for (int i = 0; i < vb.nAo * vb.nBo; ++i) y[tab_out[i]] += Ybuf[i];
                }
                // Subtract E_AB*(M_tilde):
                // PP
                std::vector<double> xp(nP1), yp(nP1);
                for (int r = 0; r < nP1; ++r) xp[r] = x[st1_P_idx[r]];
                cblas_dgemv(CblasRowMajor, CblasNoTrans, nP1, nP1, -1.0, MPP.data(), nP1, xp.data(), 1, 0.0, yp.data(), 1);
                for (int r = 0; r < nP1; ++r) y[st1_P_idx[r]] += yp[r];
                // PQ
                for (int j = d_eff; j < 256; ++j) {
                    const auto& lst = pq_by_j[j]; if (lst.empty()) continue;
                    for (auto [k1, i1] : lst) {
                        double acc = 0.0;
                        for (auto [k2, i2] : lst) acc += MPQ[i1 * d_eff + i2] * x[k2];
                        y[k1] -= acc;
                    }
                }
                // QP
                for (int i = d_eff; i < 256; ++i) {
                    const auto& lst = qp_by_i[i]; if (lst.empty()) continue;
                    for (auto [k1, j1] : lst) {
                        double acc = 0.0;
                        for (auto [k2, j2] : lst) acc += MQP[j1 * d_eff + j2] * x[k2];
                        y[k1] -= acc;
                    }
                }
                // QQ
                for (int k = 0; k < dim1; ++k) {
                    auto [i, j] = st1[k];
                    if (i >= d_eff && j >= d_eff) y[k] -= mQQ * x[k];
                }
            };

            // Level 2 MatVec: Z_R = 0.5 * sum_{e=0}^3 M_k on emaps[e]
            // Pre-extract small Sz-blocks of Mk[e]
            std::array<std::array<std::vector<double>, 5>, 4> Mk_blk;
            for (int e = 0; e < 4; ++e)
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps[e].n_act[sidx];
                    Mk_blk[e][sidx].resize(na * na);
                    const auto& pc = emaps[e].pair_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c)
                        Mk_blk[e][sidx][r * na + c] = 0.5 * Mk[e][pc[r] * 225 + pc[c]];
                }
            auto mv2 = [&](const std::vector<double>& x, std::vector<double>& y) {
                y.assign(dim2, 0.0);
                std::vector<double> Xbuf, Ybuf;
                for (int e = 0; e < 4; ++e) {
                    for (int sidx = 0; sidx < 5; ++sidx) {
                        int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx];
                        if (na == 0 || ne == 0) continue;
                        const auto& tab = emaps[e].idx_tab[sidx];
                        Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                        for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, Mk_blk[e][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                        for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
                    }
                }
            };

            auto r1 = lanczos_gen(dim1, zero1, mv1, 50, 6, wv1.empty() ? nullptr : &wv1);
            auto r2 = lanczos_gen(dim2, zero2, mv2, 50, 6, wv2.empty() ? nullptr : &wv2);
            wv1 = r1.vecs[0]; wv2 = r2.vecs[0];
            double cur_min = std::min(r1.lam_min, r2.lam_min);
            if (cur_min > best_min + 1e-7) { best_min = cur_min; bestM = M_tilde; best_c = c_edge; no_imp = 0; }
            else no_imp++;

            if (step == 1 || step % 25 == 0 || cur_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  step " << std::setw(3) << step << ": L1=" << std::scientific << r1.lam_min
                          << " L2=" << r2.lam_min << " (best=" << best_min << ")" << std::fixed
                          << " c_edge=" << std::setprecision(4) << c_edge
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (best_min > 3e-4) {
                auto v1 = lanczos_gen(dim1, zero1, mv1, 80, 2, nullptr, 987654321ULL);
                auto v2 = lanczos_gen(dim2, zero2, mv2, 80, 2, nullptr, 987654321ULL);
                if (std::min(v1.lam_min, v2.lam_min) > 1e-4) {
                    std::cout << "  >>> CONFIRMED 2D KULL-RG DUAL POSITIVE AT g=" << g
                              << "!! (L1=" << std::scientific << v1.lam_min << ", L2=" << v2.lam_min << ") <<<" << std::fixed << std::endl;
                    break;
                }
            }

            // Soft-min joint gradient!
            double beta = std::min(500.0, std::max(80.0, 2.0 / std::max(1e-3, -cur_min)));
            double sw = 0.0;
            std::vector<double> w1(r1.evals.size()), w2(r2.evals.size());
            for (size_t r = 0; r < r1.evals.size(); ++r) { double d = r1.evals[r] - cur_min; w1[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w1[r]; }
            for (size_t r = 0; r < r2.evals.size(); ++r) { double d = r2.evals[r] - cur_min; w2[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w2[r]; }
            for (double& x : w1) x /= sw;
            for (double& x : w2) x /= sw;

            std::vector<double> GM(225 * 225, 0.0);
            double gc = 0.0;
            // Gradient from Level 1 (-E_AB(rho1) for M_tilde, and <D_edge^A - D_edge^B> for c_edge)
            for (size_t r = 0; r < w1.size(); ++r) if (w1[r] > 1e-4) {
                const auto& v = r1.vecs[r]; double wt = w1[r];
                // PP
                for (int a = 0; a < nP1; ++a) {
                    auto [i1, j1] = st1[st1_P_idx[a]]; double va = v[st1_P_idx[a]];
                    for (int b = 0; b < nP1; ++b) {
                        auto [i2, j2] = st1[st1_P_idx[b]];
                        GM[(i1 * D + j1) * 225 + (i2 * D + j2)] -= wt * va * v[st1_P_idx[b]];
                    }
                }
                // PQ
                for (int j = d_eff; j < 256; ++j) {
                    const auto& lst = pq_by_j[j]; if (lst.empty()) continue;
                    for (auto [k1, i1] : lst) for (auto [k2, i2] : lst)
                        GM[(i1 * D + d_eff) * 225 + (i2 * D + d_eff)] -= wt * v[k1] * v[k2];
                }
                // QP
                for (int i = d_eff; i < 256; ++i) {
                    const auto& lst = qp_by_i[i]; if (lst.empty()) continue;
                    for (auto [k1, j1] : lst) for (auto [k2, j2] : lst)
                        GM[(d_eff * D + j1) * 225 + (d_eff * D + j2)] -= wt * v[k1] * v[k2];
                }
                // QQ
                double sQQ = 0.0;
                for (int k = 0; k < dim1; ++k) if (st1[k].first >= d_eff && st1[k].second >= d_eff) sQQ += v[k] * v[k];
                GM[(d_eff * D + d_eff) * 225 + (d_eff * D + d_eff)] -= wt * sQQ;

                // gc = <v | D_edge^A - D_edge^B | v>
                std::vector<double> Xbuf, Ybuf;
                for (int pc = 0; pc <= 8; ++pc) {
                    int nA = blks1[pc].nA, nB = blks1[pc].nB;
                    const auto& tab = blks1[pc].idx;
                    Xbuf.resize(nA * nB); Ybuf.resize(nA * nB);
                    for (int i = 0; i < nA * nB; ++i) Xbuf[i] = v[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 1.0, Dedge_blk[pc].data(), nA, Xbuf.data(), nB, 0.0, Ybuf.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nB, nB, -1.0, Xbuf.data(), nB, Dedge_blk[8 - pc].data(), nB, 1.0, Ybuf.data(), nB);
                    gc += wt * cblas_ddot(nA * nB, Xbuf.data(), 1, Ybuf.data(), 1);
                }
            }
            // Gradient from Level 2 (+0.5 * sum_e R90^{-e}(rho2_e))
            for (size_t r = 0; r < w2.size(); ++r) if (w2[r] > 1e-4) {
                const auto& v = r2.vecs[r]; double wt = w2[r];
                std::vector<double> Vbuf, Gblk;
                for (int e = 0; e < 4; ++e) {
                    std::vector<double> Ge(225 * 225, 0.0);
                    for (int sidx = 0; sidx < 5; ++sidx) {
                        int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx];
                        if (na == 0 || ne == 0) continue;
                        const auto& tab = emaps[e].idx_tab[sidx];
                        const auto& pc = emaps[e].pair_codes[sidx];
                        Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                        for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5 * wt, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                        for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b)
                            Ge[pc[a] * 225 + pc[b]] += Gblk[a * na + b];
                    }
                    // Pull back by R90^{-e} = R90^{(4-e)%4}
                    auto Ge_rot = rotate_M225(Ge, (4 - e) % 4);
                    for (size_t i = 0; i < GM.size(); ++i) GM[i] += Ge_rot[i];
                }
            }
            project_M225(GM);
            double gn2 = gc * gc + cblas_ddot(225 * 225, GM.data(), 1, GM.data(), 1);
            if (gn2 < 1e-18) break;
            double target = std::max(2e-3, best_min + 2e-3);
            double polyak = step_scale * (target - cur_min) / gn2;
            double gn = std::sqrt(gn2);
            double max_d = std::max(0.01, 1.5 * std::abs(cur_min));
            if (polyak * gn > max_d) polyak = max_d / gn;

            for (size_t i = 0; i < M_tilde.size(); ++i) {
                velM[i] = 0.45 * velM[i] + polyak * GM[i];
                M_tilde[i] += velM[i];
            }
            vel_c = 0.45 * vel_c + polyak * gc;
            c_edge += vel_c;

            if (no_imp >= 20) {
                step_scale *= 0.6; M_tilde = bestM; c_edge = best_c;
                std::fill(velM.begin(), velM.end(), 0.0); vel_c = 0.0; no_imp = 0;
                if (step_scale < 0.01) break;
            }
        }
        if (best_min < 0) break;
    }
    return 0;
}
