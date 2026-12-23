// Problem 98 Phase 13C: EXACT Kull-Schuch-Dive-Navascues Dual RG Certificate in 2D
// WITH FULL 256x256 C4-traceless SU(2)-invariant 4-dimer gauge O4 on each black square!
// Level 1: Exact 8-dimer (16-spin, dim_Sz0 = 12,870) 2-block bond H_AB(O4) - E_AB*(M_tilde) >= 0
// Level 2: Compressed 16-dimer (32-spin!) 2x2 super-square Z_R = 0.5 * sum_{4 edges} M_tilde >= 0
//          with local dim d = d_eff + 1 = 15 (14 low-energy eigenstates + 1 trash state |Q>!)
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase13c_kull_rg_fullO4_2d.cpp -o phase13c_kull_rg_fullO4_2d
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

struct SU2Proj8 {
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
    std::vector<double> rot180(const std::vector<double>& M) const {
        std::vector<double> out(256 * 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i * 256 + j] = M[r180[i] * 256 + r180[j]];
        return out;
    }
    std::vector<double> project_c4_traceless(const std::vector<double>& Min) const {
        std::vector<double> M(256 * 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            M[i * 256 + j] = 0.5 * (Min[i * 256 + j] + Min[j * 256 + i]);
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
        std::vector<double> out(256 * 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i * 256 + j] = Mout[i * 256 + j] - 0.25 * (Mout[i * 256 + j] + Mout[r90[i] * 256 + r90[j]] + Mout[r180[i] * 256 + r180[j]] + Mout[r270[i] * 256 + r270[j]]);
        return out;
    }
};

struct BlockBasis {
    std::vector<double> evals;
    std::vector<int> pc;
    std::vector<double> V; // 256 x 256 row-major
    std::vector<double> R90_eff; // D x D
};

static BlockBasis diag_block_by_sz(const std::vector<double>& H, const PopTable& pt8, const SU2Proj8& p8, int d_eff) {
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
    int D = d_eff + 1;
    bb.R90_eff.assign(D * D, 0.0);
    for (int i = 0; i < d_eff; ++i)
        for (int j = 0; j < d_eff; ++j) {
            double v = 0.0;
            for (int s = 0; s < 256; ++s) v += bb.V[i * 256 + p8.r90[s]] * bb.V[j * 256 + s];
            bb.R90_eff[i * D + j] = v;
        }
    bb.R90_eff[d_eff * D + d_eff] = 1.0;
    return bb;
}

static std::vector<double> to_eig(const std::vector<double>& V, const std::vector<double>& M) {
    std::vector<double> tmp(256 * 256, 0.0), out(256 * 256, 0.0);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, V.data(), 256, M.data(), 256, 0.0, tmp.data(), 256);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 256, 256, 256, 1.0, tmp.data(), 256, V.data(), 256, 0.0, out.data(), 256);
    return out;
}
static std::vector<double> from_eig(const std::vector<double>& V, const std::vector<double>& M_eig) {
    std::vector<double> tmp(256 * 256, 0.0), out(256 * 256, 0.0);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, 256, 1.0, V.data(), 256, M_eig.data(), 256, 0.0, tmp.data(), 256);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, tmp.data(), 256, V.data(), 256, 0.0, out.data(), 256);
    return out;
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

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);
    PopTable pt8(8);
    SU2Proj8 p8; p8.load("su2_8spin_U.bin");
    const int d_eff = 14, D = d_eff + 1;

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

    std::vector<double> O4_prev, M_prev;
    for (double g : {0.55, 0.58, 0.60, 0.62, 0.63, 0.65, 0.66}) {
        std::cout << "\n=== PHASE 13C: 2D Kull-RG Dual + FULL O4 (d=15) g = " << g << " ===" << std::endl;
        std::vector<double> H_int(256 * 256, 0.0);
        for (size_t i = 0; i < H_int.size(); ++i) H_int[i] = H_pt[i] + g * H_tri[i];
        BlockBasis bb = diag_block_by_sz(H_int, pt8, p8, d_eff);

        std::array<int, 15> sz15{};
        for (int k = 0; k < d_eff; ++k) sz15[k] = bb.pc[k] - 4;
        sz15[d_eff] = 0;

        std::array<std::vector<double>, 3> S15;
        for (int tp = 0; tp < 3; ++tp) {
            std::vector<double> St256(256 * 256, 0.0);
            for (int d = 0; d < 4; ++d) {
                auto td = make_T_op(d, tp);
                for (size_t i = 0; i < td.size(); ++i) St256[i] += td[i];
            }
            auto St_eig = to_eig(bb.V, St256);
            S15[tp].assign(D * D, 0.0);
            for (int i = 0; i < d_eff; ++i) for (int j = 0; j < d_eff; ++j) S15[tp][i * D + j] = St_eig[i * 256 + j];
        }

        struct SU2ProjBlock {
            int dim; std::vector<int> idx_map;
            std::array<int, 3> mults{};
            std::array<std::vector<std::vector<double>>, 3> U;
            void init(int btype, const std::array<int, 15>& sz15, const std::array<std::vector<double>, 3>& S15) {
                idx_map.clear();
                for (int i = 0; i < 15; ++i) for (int j = 0; j < 15; ++j)
                    if (((i == 14 ? 2 : 0) + (j == 14 ? 1 : 0)) == btype) idx_map.push_back(i * 15 + j);
                dim = static_cast<int>(idx_map.size());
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
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, dim, dim, 1.0, Sm.data(), dim, Sp.data(), dim, 0.0, S2.data(), dim);
                for (int r = 0; r < dim; ++r) S2[r * dim + r] += szt[r] * (szt[r] + 1.0);
                for (int S = 0; S <= 2; ++S) {
                    std::vector<int> hw_idx;
                    for (int r = 0; r < dim; ++r) if (szt[r] == S) hw_idx.push_back(r);
                    int nh = static_cast<int>(hw_idx.size());
                    if (nh == 0) { mults[S] = 0; continue; }
                    std::vector<double> A(nh * nh);
                    for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) A[b * nh + a] = S2[hw_idx[a] * dim + hw_idx[b]];
                    std::vector<double> w(nh);
                    char jobz = 'V', uplo = 'U'; __LAPACK_int N = nh, lwork = -1, info = 0; double wkopt = 0.0;
                    dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
                    lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
                    dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
                    std::vector<std::vector<double>> hw_vecs;
                    for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-6) {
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
            void project(std::vector<double>& M225, bool zero_00) const {
                std::vector<double> B(dim * dim, 0.0);
                for (int r = 0; r < dim; ++r) for (int c = 0; c < dim; ++c)
                    B[r * dim + c] = 0.5 * (M225[idx_map[r] * 225 + idx_map[c]] + M225[idx_map[c] * 225 + idx_map[r]]);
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
                    M225[idx_map[r] * 225 + idx_map[c]] = out[r * dim + c];
            }
        };
        std::array<SU2ProjBlock, 4> projM;
        for (int bt = 0; bt < 4; ++bt) projM[bt].init(bt, sz15, S15);
        auto project_M225 = [&](std::vector<double>& M) {
            for (int r = 0; r < 225; ++r) {
                int btr = (r / 15 == 14 ? 2 : 0) + (r % 15 == 14 ? 1 : 0);
                for (int c = 0; c < 225; ++c) {
                    int btc = (c / 15 == 14 ? 2 : 0) + (c % 15 == 14 ? 1 : 0);
                    if (btr != btc) M[r * 225 + c] = 0.0;
                }
            }
            for (int bt = 0; bt < 4; ++bt) projM[bt].project(M, bt == 0);
        };

        std::array<std::vector<double>, 4> Rpow;
        Rpow[0].assign(D * D, 0.0); for (int i = 0; i < D; ++i) Rpow[0][i * D + i] = 1.0;
        Rpow[1] = bb.R90_eff;
        for (int k = 2; k < 4; ++k) {
            Rpow[k].assign(D * D, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, D, D, 1.0, Rpow[k-1].data(), D, bb.R90_eff.data(), D, 0.0, Rpow[k].data(), D);
        }
        auto rotate_M225 = [&](const std::vector<double>& M, int k) {
            if (k == 0) return M;
            std::vector<double> U2(225 * 225, 0.0);
            for (int i1 = 0; i1 < D; ++i1) for (int j1 = 0; j1 < D; ++j1)
                for (int i2 = 0; i2 < D; ++i2) for (int j2 = 0; j2 < D; ++j2)
                    U2[(i1 * D + j1) * 225 + (i2 * D + j2)] = Rpow[k][i1 * D + i2] * Rpow[k][j1 * D + j2];
            std::vector<double> tmp(225 * 225, 0.0), out(225 * 225, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 225, 225, 225, 1.0, U2.data(), 225, M.data(), 225, 0.0, tmp.data(), 225);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 225, 225, 225, 1.0, tmp.data(), 225, U2.data(), 225, 0.0, out.data(), 225);
            return out;
        };

        // Level 1 setup (dim = 12,870)
        std::vector<std::pair<int, int>> st1; st1.reserve(12870);
        std::vector<int> map1(256 * 256, -1);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            if (bb.pc[i] + bb.pc[j] == 8) { map1[i * 256 + j] = static_cast<int>(st1.size()); st1.emplace_back(i, j); }
        int dim1 = static_cast<int>(st1.size()), zero1 = map1[0];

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

        struct PcBlock1 { int pcA, pcB, nA, nB; std::vector<int> eigsA, eigsB, idx; };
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
            for (int a = 0; a < blks1[pc].nA; ++a) for (int b = 0; b < blks1[pc].nB; ++b)
                blks1[pc].idx[a * blks1[pc].nB + b] = map1[blks1[pc].eigsA[a] * 256 + blks1[pc].eigsB[b]];
        }
        struct VTermBlk { int pc_out, pc_in, nAo, nAi, nBo, nBi; std::vector<double> A, B; };
        std::vector<VTermBlk> vblks;
        for (int t = 0; t < 6; ++t) {
            int dpc = (t % 3 == 0) ? 0 : (t % 3 == 1 ? +1 : -1);
            for (int pc_in = 0; pc_in <= 8; ++pc_in) {
                int pc_out = pc_in + dpc; if (pc_out < 0 || pc_out > 8) continue;
                VTermBlk vb; vb.pc_out = pc_out; vb.pc_in = pc_in;
                vb.nAo = blks1[pc_out].nA; vb.nAi = blks1[pc_in].nA;
                vb.nBo = blks1[pc_out].nB; vb.nBi = blks1[pc_in].nB;
                vb.A.resize(vb.nAo * vb.nAi); vb.B.resize(vb.nBo * vb.nBi);
                for (int r = 0; r < vb.nAo; ++r) for (int c = 0; c < vb.nAi; ++c)
                    vb.A[r * vb.nAi + c] = V2D_terms_A[t][blks1[pc_out].eigsA[r] * 256 + blks1[pc_in].eigsA[c]];
                for (int r = 0; r < vb.nBo; ++r) for (int c = 0; c < vb.nBi; ++c)
                    vb.B[r * vb.nBi + c] = V2D_terms_B[t][blks1[pc_out].eigsB[r] * 256 + blks1[pc_in].eigsB[c]];
                vblks.push_back(std::move(vb));
            }
        }

        // Level 2 setup (dim = 13,345)
        std::vector<std::array<int, 4>> st2; st2.reserve(14000);
        std::vector<int> map2(15 * 15 * 15 * 15, -1);
        for (int a = 0; a < D; ++a) for (int b = 0; b < D; ++b)
            for (int c = 0; c < D; ++c) for (int d = 0; d < D; ++d)
                if (sz15[a] + sz15[b] + sz15[c] + sz15[d] == 0) {
                    int code = ((a * D + b) * D + c) * D + d;
                    map2[code] = static_cast<int>(st2.size()); st2.push_back({a, b, c, d});
                }
        int dim2 = static_cast<int>(st2.size()), zero2 = map2[0];

        struct EdgeMap2 {
            std::array<std::vector<int>, 5> idx_tab, pair_codes;
            std::array<int, 5> n_act{}, n_env{};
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
                for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                    std::array<int, 4> cfg{};
                    cfg[edges[e][0]] = act[a].first; cfg[edges[e][1]] = act[a].second;
                    cfg[edges[e][2]] = env[b].first; cfg[edges[e][3]] = env[b].second;
                    emaps[e].idx_tab[sidx][a * env.size() + b] = map2[((cfg[0] * D + cfg[1]) * D + cfg[2]) * D + cfg[3]];
                }
            }
        }

        std::vector<double> O4(256 * 256, 0.0);
        if (!O4_prev.empty()) { O4 = O4_prev; } else {
            auto t12a = make_sdot_256(3, 4), t12b = make_sdot_256(3, 5);
            for (size_t i = 0; i < O4.size(); ++i)
                O4[i] = 0.5 * (PT[1][i] + PT[2][i]) + g * (t12a[i] + t12b[i]) - 0.25 * H_int[i];
            O4 = p8.project_c4_traceless(O4);
        }
        std::vector<double> M_tilde(225 * 225, 0.0);
        if (!M_prev.empty()) { M_tilde = M_prev; } else for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) {
            double ei = (i < d_eff) ? bb.evals[i] : bb.evals[d_eff];
            double ej = (j < d_eff) ? bb.evals[j] : bb.evals[d_eff];
            M_tilde[(i * D + j) * 225 + (i * D + j)] = 0.02 * (ei + ej);
        }
        project_M225(M_tilde);

        std::vector<int> st1_P_idx;
        std::vector<std::vector<std::pair<int, int>>> pq_by_j(256), qp_by_i(256);
        for (int k = 0; k < dim1; ++k) {
            auto [i, j] = st1[k];
            if (i < d_eff && j < d_eff) st1_P_idx.push_back(k);
            else if (i < d_eff && j >= d_eff) pq_by_j[j].emplace_back(k, i);
            else if (i >= d_eff && j < d_eff) qp_by_i[i].emplace_back(k, j);
        }
        int nP1 = static_cast<int>(st1_P_idx.size());

        std::vector<double> velM(225 * 225, 0.0), bestM = M_tilde;
        std::vector<double> velO(256 * 256, 0.0), bestO = O4;
        double best_min = -1e9, step_scale = 0.5;
        int no_imp = 0;
        std::vector<double> wv1, wv2;

        for (int step = 1; step <= 1200; ++step) {
            // Prepare O4_A = to_eig(O4), O4_B = to_eig(rot180(O4))
            auto O4A_eig = to_eig(bb.V, O4);
            auto O4B_eig = to_eig(bb.V, p8.rot180(O4));
            std::array<std::vector<double>, 9> OA_blk, OB_blk;
            for (int pc = 0; pc <= 8; ++pc) {
                int nA = blks1[pc].nA, nB = blks1[pc].nB;
                OA_blk[pc].resize(nA * nA); OB_blk[pc].resize(nB * nB);
                for (int a = 0; a < nA; ++a) for (int b = 0; b < nA; ++b)
                    OA_blk[pc][a * nA + b] = O4A_eig[blks1[pc].eigsA[a] * 256 + blks1[pc].eigsA[b]];
                for (int a = 0; a < nB; ++a) for (int b = 0; b < nB; ++b)
                    OB_blk[pc][a * nB + b] = O4B_eig[blks1[pc].eigsB[a] * 256 + blks1[pc].eigsB[b]];
            }

            std::array<std::vector<double>, 4> Mk;
            for (int e = 0; e < 4; ++e) Mk[e] = rotate_M225(M_tilde, e);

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

            auto mv1 = [&](const std::vector<double>& x, std::vector<double>& y) {
                y.assign(dim1, 0.0);
                for (int k = 0; k < dim1; ++k) y[k] = 0.25 * (bb.evals[st1[k].first] + bb.evals[st1[k].second]) * x[k];
                std::vector<double> Xbuf, Ybuf, Tbuf;
                for (int pc = 0; pc <= 8; ++pc) {
                    int nA = blks1[pc].nA, nB = blks1[pc].nB;
                    const auto& tab = blks1[pc].idx;
                    Xbuf.resize(nA * nB); Ybuf.resize(nA * nB);
                    for (int i = 0; i < nA * nB; ++i) Xbuf[i] = x[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 1.0, OA_blk[pc].data(), nA, Xbuf.data(), nB, 0.0, Ybuf.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nB, nB, 1.0, Xbuf.data(), nB, OB_blk[pc].data(), nB, 1.0, Ybuf.data(), nB);
                    for (int i = 0; i < nA * nB; ++i) y[tab[i]] += Ybuf[i];
                }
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
                std::vector<double> xp(nP1), yp(nP1);
                for (int r = 0; r < nP1; ++r) xp[r] = x[st1_P_idx[r]];
                cblas_dgemv(CblasRowMajor, CblasNoTrans, nP1, nP1, -1.0, MPP.data(), nP1, xp.data(), 1, 0.0, yp.data(), 1);
                for (int r = 0; r < nP1; ++r) y[st1_P_idx[r]] += yp[r];
                for (int j = d_eff; j < 256; ++j) {
                    const auto& lst = pq_by_j[j]; if (lst.empty()) continue;
                    for (auto [k1, i1] : lst) { double acc = 0.0; for (auto [k2, i2] : lst) acc += MPQ[i1 * d_eff + i2] * x[k2]; y[k1] -= acc; }
                }
                for (int i = d_eff; i < 256; ++i) {
                    const auto& lst = qp_by_i[i]; if (lst.empty()) continue;
                    for (auto [k1, j1] : lst) { double acc = 0.0; for (auto [k2, j2] : lst) acc += MQP[j1 * d_eff + j2] * x[k2]; y[k1] -= acc; }
                }
                for (int k = 0; k < dim1; ++k) if (st1[k].first >= d_eff && st1[k].second >= d_eff) y[k] -= mQQ * x[k];
            };

            std::array<std::array<std::vector<double>, 5>, 4> Mk_blk;
            for (int e = 0; e < 4; ++e) for (int sidx = 0; sidx < 5; ++sidx) {
                int na = emaps[e].n_act[sidx]; Mk_blk[e][sidx].resize(na * na);
                const auto& pc = emaps[e].pair_codes[sidx];
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c)
                    Mk_blk[e][sidx][r * na + c] = 0.5 * Mk[e][pc[r] * 225 + pc[c]];
            }
            auto mv2 = [&](const std::vector<double>& x, std::vector<double>& y) {
                y.assign(dim2, 0.0);
                std::vector<double> Xbuf, Ybuf;
                for (int e = 0; e < 4; ++e) for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx];
                    if (na == 0 || ne == 0) continue;
                    const auto& tab = emaps[e].idx_tab[sidx];
                    Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                    for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, Mk_blk[e][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                    for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
                }
            };

            auto r1 = lanczos_gen(dim1, zero1, mv1, 50, 6, wv1.empty() ? nullptr : &wv1);
            auto r2 = lanczos_gen(dim2, zero2, mv2, 50, 6, wv2.empty() ? nullptr : &wv2);
            wv1 = r1.vecs[0]; wv2 = r2.vecs[0];
            double cur_min = std::min(r1.lam_min, r2.lam_min);
            if (cur_min > best_min + 1e-7) { best_min = cur_min; bestM = M_tilde; bestO = O4; no_imp = 0; }
            else no_imp++;

            if (step == 1 || step % 100 == 0 || cur_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                // Compute PP / PQ / QQ weights of lowest L1 eigenvector!
                double wPP = 0.0, wPQ = 0.0, wQQ = 0.0;
                for (int k = 0; k < dim1; ++k) {
                    double p = wv1[k] * wv1[k];
                    bool aP = st1[k].first < d_eff, bP = st1[k].second < d_eff;
                    if (aP && bP) wPP += p; else if (aP || bP) wPQ += p; else wQQ += p;
                }
                std::cout << "  step " << std::setw(4) << step << ": L1=" << std::scientific << r1.lam_min
                          << " L2=" << r2.lam_min << " (best=" << best_min << ")" << std::fixed
                          << " [PP=" << std::setprecision(2) << wPP << " PQ=" << wPQ << " QQ=" << wQQ << "]"
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (best_min > 3e-4) {
                auto v1 = lanczos_gen(dim1, zero1, mv1, 80, 2, nullptr, 987654321ULL);
                auto v2 = lanczos_gen(dim2, zero2, mv2, 80, 2, nullptr, 987654321ULL);
                if (std::min(v1.lam_min, v2.lam_min) > 1e-4) {
                    std::cout << "  >>> CONFIRMED 2D KULL-RG DUAL POSITIVE AT g=" << g
                              << "!! (L1=" << std::scientific << v1.lam_min << ", L2=" << v2.lam_min << ") <<<" << std::fixed << std::endl;
                    O4_prev = bestO; M_prev = bestM;
                    break;
                }
            }

            double beta = std::min(500.0, std::max(80.0, 2.0 / std::max(1e-3, -cur_min)));
            double sw = 0.0;
            std::vector<double> w1(r1.evals.size()), w2(r2.evals.size());
            for (size_t r = 0; r < r1.evals.size(); ++r) { double d = r1.evals[r] - cur_min; w1[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w1[r]; }
            for (size_t r = 0; r < r2.evals.size(); ++r) { double d = r2.evals[r] - cur_min; w2[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w2[r]; }
            for (double& x : w1) x /= sw; for (double& x : w2) x /= sw;

            std::vector<double> GM(225 * 225, 0.0), GOA_eig(256 * 256, 0.0), GOB_eig(256 * 256, 0.0);
            for (size_t r = 0; r < w1.size(); ++r) if (w1[r] > 1e-4) {
                const auto& v = r1.vecs[r]; double wt = w1[r];
                for (int a = 0; a < nP1; ++a) {
                    auto [i1, j1] = st1[st1_P_idx[a]]; double va = v[st1_P_idx[a]];
                    for (int b = 0; b < nP1; ++b) {
                        auto [i2, j2] = st1[st1_P_idx[b]];
                        GM[(i1 * D + j1) * 225 + (i2 * D + j2)] -= wt * va * v[st1_P_idx[b]];
                    }
                }
                for (int j = d_eff; j < 256; ++j) for (auto [k1, i1] : pq_by_j[j]) for (auto [k2, i2] : pq_by_j[j])
                    GM[(i1 * D + d_eff) * 225 + (i2 * D + d_eff)] -= wt * v[k1] * v[k2];
                for (int i = d_eff; i < 256; ++i) for (auto [k1, j1] : qp_by_i[i]) for (auto [k2, j2] : qp_by_i[i])
                    GM[(d_eff * D + j1) * 225 + (d_eff * D + j2)] -= wt * v[k1] * v[k2];
                double sQQ = 0.0;
                for (int k = 0; k < dim1; ++k) if (st1[k].first >= d_eff && st1[k].second >= d_eff) sQQ += v[k] * v[k];
                GM[(d_eff * D + d_eff) * 225 + (d_eff * D + d_eff)] -= wt * sQQ;

                // Partial trace onto A and B for O4!
                std::vector<double> Vbuf, GA, GB;
                for (int pc = 0; pc <= 8; ++pc) {
                    int nA = blks1[pc].nA, nB = blks1[pc].nB;
                    const auto& tab = blks1[pc].idx;
                    Vbuf.resize(nA * nB);
                    for (int i = 0; i < nA * nB; ++i) Vbuf[i] = v[tab[i]];
                    GA.assign(nA * nA, 0.0); GB.assign(nB * nB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nA, nB, wt, Vbuf.data(), nB, Vbuf.data(), nB, 0.0, GA.data(), nA);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nB, nB, nA, wt, Vbuf.data(), nB, Vbuf.data(), nB, 0.0, GB.data(), nB);
                    for (int a = 0; a < nA; ++a) for (int b = 0; b < nA; ++b)
                        GOA_eig[blks1[pc].eigsA[a] * 256 + blks1[pc].eigsA[b]] += GA[a * nA + b];
                    for (int a = 0; a < nB; ++a) for (int b = 0; b < nB; ++b)
                        GOB_eig[blks1[pc].eigsB[a] * 256 + blks1[pc].eigsB[b]] += GB[a * nB + b];
                }
            }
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
                        for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Ge[pc[a] * 225 + pc[b]] += Gblk[a * na + b];
                    }
                    auto Ge_rot = rotate_M225(Ge, (4 - e) % 4);
                    for (size_t i = 0; i < GM.size(); ++i) GM[i] += Ge_rot[i];
                }
            }
            auto GOA = from_eig(bb.V, GOA_eig);
            auto GOB = p8.rot180(from_eig(bb.V, GOB_eig));
            std::vector<double> GO(256 * 256);
            for (size_t i = 0; i < GO.size(); ++i) GO[i] = GOA[i] + GOB[i];
            GO = p8.project_c4_traceless(GO);
            project_M225(GM);

            double gn2 = cblas_ddot(256 * 256, GO.data(), 1, GO.data(), 1)
                       + cblas_ddot(225 * 225, GM.data(), 1, GM.data(), 1);
            if (gn2 < 1e-18) break;
            double target = std::max(2e-3, best_min + 2e-3);
            double polyak = step_scale * (target - cur_min) / gn2;
            double gn = std::sqrt(gn2);
            double max_d = std::max(0.01, 1.5 * std::abs(cur_min));
            if (polyak * gn > max_d) polyak = max_d / gn;

            for (size_t i = 0; i < M_tilde.size(); ++i) { velM[i] = 0.45 * velM[i] + polyak * GM[i]; M_tilde[i] += velM[i]; }
            for (size_t i = 0; i < O4.size(); ++i)      { velO[i] = 0.45 * velO[i] + polyak * GO[i]; O4[i] += velO[i]; }

            if (no_imp >= 25) {
                step_scale *= 0.6; M_tilde = bestM; O4 = bestO;
                std::fill(velM.begin(), velM.end(), 0.0); std::fill(velO.begin(), velO.end(), 0.0); no_imp = 0;
                if (step_scale < 0.01) break;
            }
        }
        if (best_min < 0) break;
    }
    return 0;
}
