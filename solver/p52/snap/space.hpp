// SU(2)-reduced parameters for the 2D solver with a gauge operator W on P x P, P a chosen subspace of a plaquette pair.
#include "base.hpp"
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <thread>
using vd = std::vector<double>;
static const std::string ROOT = "./";

static void gemm(bool ta, bool tb, int m, int n, int k, double al, const double* A, int lda, const double* B, int ldb, double be, double* C, int ldc) {
    if (m == 0 || n == 0) return;
    if (k == 0) { if (be == 0.0) for (int i = 0; i < m; ++i) std::fill(C + i * ldc, C + i * ldc + n, 0.0); return; }
    cblas_dgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
// Eigen-decomposition; on return row k of A is eigenvector k.
static vd syev(int n, vd& A) {
    vd w(n); char jz = 'V', ul = 'U'; __LAPACK_int N = n, lw = -1, info = 0; double q = 0;
    dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), &q, &lw, &info);
    lw = (__LAPACK_int)q; vd wk(lw);
    dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), wk.data(), &lw, &info);
    assert(info == 0); return w;
}
static double dot(const vd& a, const vd& b) { return cblas_ddot((int)a.size(), a.data(), 1, b.data(), 1); }

// x_S = sum_M U_M A U_M^T / sqrt(2S+1): an isometry from SU(2)-invariant operators to blocks, and the matching gradient map.
struct Red8 {
    SU2Projector8 p; size_t n = 0; std::array<size_t, 5> off{};
    void init() { p.load(ROOT + "su2_8spin_U.bin"); for (int S = 0; S < 5; ++S) { off[S] = n; n += p.mults[S] * p.mults[S]; } }
    Mat256 c4avg(const Mat256& M, bool traceless) const {
        Mat256 o;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            double a = 0.25 * (M[i][j] + M[p.r90[i]][p.r90[j]] + M[p.r180[i]][p.r180[j]] + M[p.r270[i]][p.r270[j]]);
            o[i][j] = traceless ? M[i][j] - a : a;
        }
        return o;
    }
    Mat256 c2avg(const Mat256& M) const {
        Mat256 o; for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) o[i][j] = 0.5 * (M[i][j] + M[p.r180[i]][p.r180[j]]);
        return o;
    }
    void to_x(const Mat256& M, double* x) const {
        vd T(65536);
        gemm(0, 0, 256, 256, 256, 1.0, p.U.data(), 256, &M[0][0], 256, 0.0, T.data(), 256);
        for (int S = 0; S < 5; ++S) {
            int m = p.mults[S], nM = 2 * S + 1; vd O(m * m, 0.0);
            for (int k = 0; k < nM; ++k) { int r0 = p.offsets[S] + k * m; gemm(0, 1, m, m, 256, 1.0 / std::sqrt(nM), &T[r0 * 256], 256, &p.U[r0 * 256], 256, 1.0, O.data(), m); }
            for (int a = 0; a < m; ++a) for (int b = 0; b < m; ++b) x[off[S] + a * m + b] = (S == 0 && (a == 0 || b == 0)) ? 0.0 : 0.5 * (O[a * m + b] + O[b * m + a]);
        }
    }
    Mat256 from_x(const double* x) const {
        Mat256 M = mat256_zero();
        for (int S = 0; S < 5; ++S) {
            int m = p.mults[S], nM = 2 * S + 1; vd B(m * 256);
            for (int k = 0; k < nM; ++k) {
                const double* U = &p.U[(p.offsets[S] + k * m) * 256];
                gemm(0, 0, m, 256, m, 1.0 / std::sqrt(nM), x + off[S], m, U, 256, 0.0, B.data(), 256);
                gemm(1, 0, 256, 256, m, 1.0, U, 256, B.data(), 256, 1.0, &M[0][0], 256);
            }
        }
        return M;
    }
};
struct Red12 {
    SU2Projector12 p; size_t n = 0; std::array<size_t, 7> off{};
    void init(const PopTable& pt) { p.load(ROOT + "su2_12spin.bin", pt); for (int S = 0; S < 7; ++S) { off[S] = n; n += p.mults[S] * p.mults[S]; } }
    void to_x(const Op12& A, double* x) const {
        vd T;
        for (int S = 0; S < 7; ++S) {
            int m = p.mults[S], nM = 2 * S + 1; vd O(m * m, 0.0);
            for (int M = -S; M <= S; ++M) {
                int d = p.dim_pc[M + 6]; const double* U = p.U[S][M + S].data(); T.resize(m * d);
                gemm(0, 0, m, d, d, 1.0, U, d, A.blk[M + 6].data(), d, 0.0, T.data(), d);
                gemm(0, 1, m, m, d, 1.0 / std::sqrt(nM), T.data(), d, U, d, 1.0, O.data(), m);
            }
            for (int a = 0; a < m; ++a) for (int b = 0; b < m; ++b) x[off[S] + a * m + b] = (S == 0 && (a == 0 || b == 0)) ? 0.0 : 0.5 * (O[a * m + b] + O[b * m + a]);
        }
    }
    Op12 from_x(const double* x, const PopTable& pt) const {
        Op12 A; A.init(pt); vd T;
        for (int S = 0; S < 7; ++S) {
            int m = p.mults[S], nM = 2 * S + 1;
            for (int M = -S; M <= S; ++M) {
                int d = p.dim_pc[M + 6]; const double* U = p.U[S][M + S].data(); T.resize(m * d);
                gemm(0, 0, m, d, m, 1.0 / std::sqrt(nM), x + off[S], m, U, d, 0.0, T.data(), d);
                gemm(1, 0, d, d, m, 1.0, U, d, T.data(), d, 1.0, A.blk[M + 6].data(), d);
            }
        }
        return A;
    }
};
// One- and two-plaquette operators on the 23-state space.
template <class P, int NS> struct RedD {
    const P* p; int d; size_t n = 0; std::array<size_t, NS> off{};
    void init(const P& q, int dim) { p = &q; d = dim; for (int S = 0; S < NS; ++S) { off[S] = n; n += p->mults[S] * p->mults[S]; } }
    void to_x(const vd& A, double* x, bool kill_dimer) const {
        vd T;
        for (int S = 0; S < NS; ++S) {
            int m = p->mults[S], nM = 2 * S + 1; if (!m) continue; vd O(m * m, 0.0); T.resize(m * d);
            for (int M = 0; M < nM; ++M) {
                const double* U = p->U[S][M].data();
                gemm(0, 0, m, d, d, 1.0, U, d, A.data(), d, 0.0, T.data(), d);
                gemm(0, 1, m, m, d, 1.0 / std::sqrt(nM), T.data(), d, U, d, 1.0, O.data(), m);
            }
            for (int a = 0; a < m; ++a) for (int b = 0; b < m; ++b) x[off[S] + a * m + b] = (kill_dimer && S == 0 && (a == 0 || b == 0)) ? 0.0 : 0.5 * (O[a * m + b] + O[b * m + a]);
        }
    }
    vd from_x(const double* x) const {
        vd A(d * d, 0.0), T;
        for (int S = 0; S < NS; ++S) {
            int m = p->mults[S], nM = 2 * S + 1; if (!m) continue; T.resize(m * d);
            for (int M = 0; M < nM; ++M) {
                const double* U = p->U[S][M].data();
                gemm(0, 0, m, d, m, 1.0 / std::sqrt(nM), x + off[S], m, U, d, 0.0, T.data(), d);
                gemm(1, 0, d, d, m, 1.0, U, d, T.data(), d, 1.0, A.data(), d);
            }
        }
        return A;
    }
};

// P: chosen pair states (rows of the file), grouped in multiplets with definite parity under the pair's 180-degree rotation.
struct PairSpace {
    int np = 0, Smax = 0; vd B; // B: 529 x np
    std::vector<int> S, M, par, mult;
    vd Sm; // np x np
    struct UB { int S, par; std::vector<std::vector<int>> idx; size_t off; }; // idx[multiplet][M+S]
    std::vector<UB> ub; size_t nU = 0;
    std::map<int, std::vector<std::pair<int, int>>> codes; std::map<int, std::vector<int>> pos;
    struct WB { int S, par, m; size_t off; std::vector<vd> U; };
    std::vector<WB> wb; size_t nW = 0;
    void init(const std::string& path, const Plaq4Basis23& pb) {
        const int d = 23, d2 = 529;
        std::ifstream f(path, std::ios::binary); assert(f.good());
        int64_t n; f.read((char*)&n, 8); np = (int)n;
        std::vector<int64_t> lab(4 * np); f.read((char*)lab.data(), 32 * np);
        vd R(np * d2); f.read((char*)R.data(), R.size() * 8); assert(f.good());
        B.assign(d2 * np, 0.0); for (int i = 0; i < np; ++i) for (int j = 0; j < d2; ++j) B[j * np + i] = R[i * d2 + j];
        for (int i = 0; i < np; ++i) { S.push_back((int)lab[4 * i]); M.push_back((int)lab[4 * i + 1]); par.push_back((int)lab[4 * i + 2]); mult.push_back((int)lab[4 * i + 3]); Smax = std::max(Smax, S[i]); }
        vd SmB(d2 * np, 0.0);
        for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) for (int c = 0; c < d; ++c) {
            double s1 = pb.S_op[2][a * d + c], s2 = pb.S_op[2][b * d + c];
            if (s1 != 0.0) cblas_daxpy(np, s1, &B[(c * d + b) * np], 1, &SmB[(a * d + b) * np], 1);
            if (s2 != 0.0) cblas_daxpy(np, s2, &B[(a * d + c) * np], 1, &SmB[(a * d + b) * np], 1);
        }
        Sm.assign(np * np, 0.0); gemm(1, 0, np, np, d2, 1.0, B.data(), np, SmB.data(), np, 0.0, Sm.data(), np);
        double leak = dot(SmB, SmB) - dot(Sm, Sm); assert(std::abs(leak) < 1e-9);
        std::map<std::pair<int, int>, std::map<int, std::vector<int>>> g;
        for (int i = 0; i < np; ++i) { auto& v = g[{S[i], -par[i]}][mult[i]]; v.resize(2 * S[i] + 1); v[M[i] + S[i]] = i; }
        for (auto& [k, ms] : g) { UB b; b.S = k.first; b.par = -k.second; for (auto& [id, v] : ms) b.idx.push_back(v); b.off = nU; nU += b.idx.size() * b.idx.size(); ub.push_back(b); }
        assert(ub[0].S == 0 && ub[0].par == 1 && ub[0].idx[0][0] == 0);
        for (int t = -2 * Smax; t <= 2 * Smax; ++t) { pos[t].assign(np * np, -1); for (int a = 0; a < np; ++a) for (int b = 0; b < np; ++b) if (M[a] + M[b] == t) { pos[t][a * np + b] = (int)codes[t].size(); codes[t].push_back({a, b}); } }
        std::map<int, vd> low; // low[t]: S^- from Sz=t+1 to Sz=t
        for (int t = -2 * Smax; t < 2 * Smax; ++t) {
            int nl = (int)codes[t].size(), nh = (int)codes[t + 1].size(); auto& L = low[t]; L.assign((size_t)nl * nh, 0.0);
            for (int c = 0; c < nh; ++c) { auto [a, b] = codes[t + 1][c];
                for (int k = 0; k < np; ++k) { if (Sm[k * np + a] != 0.0 && M[k] == M[a] - 1) L[(size_t)pos[t][k * np + b] * nh + c] += Sm[k * np + a]; if (Sm[k * np + b] != 0.0 && M[k] == M[b] - 1) L[(size_t)pos[t][a * np + k] * nh + c] += Sm[k * np + b]; } }
        }
        for (int s = 0; s <= 2 * Smax; ++s) {
            int n0 = (int)codes[s].size(); vd A((size_t)n0 * n0, 0.0);
            if (s < 2 * Smax) { int nh = (int)codes[s + 1].size(); gemm(0, 1, n0, n0, nh, 1.0, low[s].data(), nh, low[s].data(), nh, 0.0, A.data(), n0); }
            // The highest-weight kernel is split by the 180-degree rotation of the four plaquettes: (a,b) -> par_a par_b (b,a).
            for (int i = 0; i < n0; ++i) { auto [a, b] = codes[s][i]; for (int j = 0; j < n0; ++j) A[(size_t)i * n0 + j] *= 1.0; A[(size_t)i * n0 + pos[s][b * np + a]] += -0.25 * par[a] * par[b]; }
            for (int i = 0; i < n0; ++i) for (int j = 0; j < i; ++j) A[(size_t)i * n0 + j] = A[(size_t)j * n0 + i] = 0.5 * (A[(size_t)i * n0 + j] + A[(size_t)j * n0 + i]);
            vd w = syev(n0, A);
            for (int pr : {1, -1}) {
                std::vector<vd> hv;
                if (s == 0 && pr == 1) { vd e(n0, 0.0); e[pos[0][0]] = 1.0; hv.push_back(e); }
                for (int k = 0; k < n0; ++k) if (std::abs(w[k] + 0.25 * pr) < 1e-7) {
                    vd v(&A[(size_t)k * n0], &A[(size_t)k * n0] + n0);
                    if (s == 0 && pr == 1) { for (int rep = 0; rep < 2; ++rep) for (auto& u : hv) cblas_daxpy(n0, -dot(u, v), u.data(), 1, v.data(), 1); double nr = std::sqrt(dot(v, v)); if (nr < 1e-6) continue; cblas_dscal(n0, 1.0 / nr, v.data(), 1); }
                    hv.push_back(v);
                }
                if (hv.empty()) continue;
                WB b; b.S = s; b.par = pr; b.m = (int)hv.size(); b.off = nW; nW += (size_t)b.m * b.m; b.U.resize(2 * s + 1);
                b.U[2 * s].resize((size_t)b.m * n0); for (int i = 0; i < b.m; ++i) std::copy(hv[i].begin(), hv[i].end(), &b.U[2 * s][(size_t)i * n0]);
                for (int t = s - 1; t >= -s; --t) { int nl = (int)codes[t].size(), nh = (int)codes[t + 1].size(); b.U[t + s].assign((size_t)b.m * nl, 0.0);
                    gemm(0, 1, b.m, nl, nh, 1.0 / std::sqrt(s * (s + 1.0) - t * (t + 1.0)), b.U[t + 1 + s].data(), nh, low[t].data(), nh, 0.0, b.U[t + s].data(), nl); }
                wb.push_back(std::move(b));
            }
        }
        long chk = 0; for (auto& b : wb) chk += (2 * b.S + 1) * (long)b.m; assert(chk == (long)np * np);
    }
    void U_to_x(const vd& G, double* x, double sc) const {
        for (auto& b : ub) { int m = (int)b.idx.size(); for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) { double s = 0; for (int k = 0; k <= 2 * b.S; ++k) s += 0.5 * (G[b.idx[i][k] * np + b.idx[j][k]] + G[b.idx[j][k] * np + b.idx[i][k]]);
            x[b.off + i * m + j] = (&b == &ub[0] && (i == 0 || j == 0)) ? 0.0 : sc * s / std::sqrt(2 * b.S + 1); } }
    }
    vd U_from_x(const double* x, double sc) const {
        vd A(np * np, 0.0);
        for (auto& b : ub) { int m = (int)b.idx.size(); for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) for (int k = 0; k <= 2 * b.S; ++k) A[b.idx[i][k] * np + b.idx[j][k]] = sc * x[b.off + i * m + j] / std::sqrt(2 * b.S + 1); }
        return A;
    }
    // G: Sz-sector blocks (missing sectors are zero)
    void W_to_x(const std::map<int, vd>& G, double* x, double sc) const {
        vd T;
        for (auto& b : wb) { vd O((size_t)b.m * b.m, 0.0);
            for (auto& [t, g] : G) if (std::abs(t) <= b.S) { int n = (int)codes.at(t).size(); T.resize((size_t)b.m * n); const double* U = b.U[t + b.S].data();
                gemm(0, 0, b.m, n, n, 1.0, U, n, g.data(), n, 0.0, T.data(), n); gemm(0, 1, b.m, b.m, n, sc / std::sqrt(2 * b.S + 1), T.data(), n, U, n, 1.0, O.data(), b.m); }
            for (int i = 0; i < b.m; ++i) for (int j = 0; j < b.m; ++j) x[b.off + (size_t)i * b.m + j] = (b.S == 0 && b.par == 1 && (i == 0 || j == 0)) ? 0.0 : 0.5 * (O[(size_t)i * b.m + j] + O[(size_t)j * b.m + i]); }
    }
    vd W_from_x(const double* x, int t, double sc) const {
        int n = (int)codes.at(t).size(); vd A((size_t)n * n, 0.0), T;
        for (auto& b : wb) if (std::abs(t) <= b.S) { T.resize((size_t)b.m * n); const double* U = b.U[t + b.S].data();
            gemm(0, 0, b.m, n, b.m, sc / std::sqrt(2 * b.S + 1), x + b.off, b.m, U, n, 0.0, T.data(), n); gemm(1, 0, n, n, b.m, 1.0, U, n, T.data(), n, 1.0, A.data(), n); }
        return A;
    }
};
