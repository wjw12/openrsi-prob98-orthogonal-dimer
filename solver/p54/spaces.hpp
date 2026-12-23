// SU(2)-decomposed local spaces, operator families and projections: copied from p4/phase50.cpp.
#pragma once
#include "p4ref/phase49_base.hpp"
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>

using Vd = std::vector<double>;
using Vf = std::vector<float>;
using Vi = std::vector<int>;
static int NT = 4;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class F> static void pfor(int n, F&& f) {
    std::atomic<int> next{0};
    auto work = [&] { for (int i; (i = next++) < n;) f(i); };
    std::vector<std::thread> ts;
    for (int t = 1; t < std::min(NT, n); ++t) ts.emplace_back(work);
    work();
    for (auto& t : ts) t.join();
}

static void gemm(bool ta, bool tb, int m, int n, int k, double al, const double* A, int lda, const double* B, int ldb, double be, double* C, int ldc) {
    if (m && n && k) cblas_dgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
static void gemm(bool ta, bool tb, int m, int n, int k, float al, const float* A, int lda, const float* B, int ldb, float be, float* C, int ldc) {
    if (m && n && k) cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
static double dot(size_t n, const double* a, const double* b) { return cblas_ddot((int)n, a, 1, b, 1); }

// Symmetric eigenproblem; on return row k of A is the k-th eigenvector.
static void eigh(int n, Vd& A, Vd& w) {
    w.resize(n); if (n == 0) return;
    char jz = 'V', ul = 'U'; __LAPACK_int N = n, lw = -1, li = -1, info = 0, iq = 0; double q = 0; const Vd A0 = A;
    dsyevd_(&jz, &ul, &N, A.data(), &N, w.data(), &q, &lw, &iq, &li, &info);
    lw = (__LAPACK_int)q; li = iq; Vd wk(lw); std::vector<__LAPACK_int> iw(li);
    dsyevd_(&jz, &ul, &N, A.data(), &N, w.data(), wk.data(), &lw, iw.data(), &li, &info);
    if (info == 0) return;
    for (double x : A0) if (!std::isfinite(x)) { fprintf(stderr, "eigh: matrix of size %d is not finite\n", n); std::abort(); }
    A = A0; lw = -1; dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), &q, &lw, &info); lw = (__LAPACK_int)q; wk.resize(lw); // divide and conquer did not converge
    dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), wk.data(), &lw, &info); assert(info == 0);
}

// ---------------------------------------------------------------- SU(2)-decomposed local spaces
struct Space {
    int Smax = 0;
    std::vector<Vi> st;                  // st[M+Smax]: local state codes, ascending
    Vi mult;
    std::vector<std::vector<Vd>> U;      // U[S][M+S]: mult[S] x st[M].size()
    std::vector<Vi> K;                   // kept plaquette states per site (product spaces only)
    Vi npair;                            // per M: states 0..npair-1 are the mirror images of the last npair states, those between are invariant (empty: no mirror)
    int na(int M) const { return (int)st[M + Smax].size(); }
};

static Space space8(const PopTable& pt8, const SU2Projector8& P) {
    Space sp; sp.Smax = 4; sp.st = pt8.states_by_pc; sp.mult.assign(P.mults.begin(), P.mults.end()); sp.U.resize(5);
    for (int S = 0; S <= 4; ++S) {
        int m = sp.mult[S]; sp.U[S].resize(2 * S + 1);
        for (int im = 0; im <= 2 * S; ++im) {
            const double* R = &P.U[(P.offsets[S] + im * m) * 256];
            int pc = -1; for (int s = 0; s < 256 && pc < 0; ++s) if (std::abs(R[s]) > 1e-8) pc = __builtin_popcount(s);
            int M = pc - 4; const Vi& st = sp.st[pc]; Vd& u = sp.U[S][M + S]; u.resize(m * st.size());
            for (int a = 0; a < m; ++a) for (size_t i = 0; i < st.size(); ++i) u[a * st.size() + i] = R[a * 256 + st[i]];
        }
    }
    return sp;
}

static Space product_space(const Plaq4Basis23& pb, const std::vector<Vi>& K) {
    constexpr int d = 23;
    Space sp; sp.K = K; int ns = (int)K.size(), tot = 1;
    for (const auto& k : K) { int m = 0; for (int x : k) m = std::max(m, pb.sz[x]); sp.Smax += m; tot *= (int)k.size(); }
    int L = sp.Smax; sp.st.resize(2 * L + 1); Vi pos(tot);
    auto decode = [&](int c, int* b) { for (int s = ns - 1; s >= 0; --s) { b[s] = c % (int)K[s].size(); c /= (int)K[s].size(); } };
    for (int c = 0; c < tot; ++c) {
        int b[4]; decode(c, b); int M = 0; for (int s = 0; s < ns; ++s) M += pb.sz[K[s][b[s]]];
        pos[c] = (int)sp.st[M + L].size(); sp.st[M + L].push_back(c);
    }
    std::vector<Vd> Sm(2 * L);
    for (int M = -L; M < L; ++M) {
        int lo = sp.na(M), hi = sp.na(M + 1); Vd& B = Sm[M + L]; B.assign((size_t)lo * hi, 0.0);
        for (int c = 0; c < hi; ++c) {
            int b[4]; decode(sp.st[M + 1 + L][c], b);
            for (int s = 0; s < ns; ++s) {
                int o = b[s];
                for (int nb = 0; nb < (int)K[s].size(); ++nb) {
                    double v = pb.S_op[2][K[s][nb] * d + K[s][o]]; if (std::abs(v) < 1e-12) continue;
                    b[s] = nb; int code = 0; for (int t = 0; t < ns; ++t) code = code * (int)K[t].size() + b[t];
                    B[(size_t)pos[code] * hi + c] += v;
                }
                b[s] = o;
            }
        }
    }
    sp.mult.assign(L + 1, 0); sp.U.resize(L + 1);
    for (int S = 0; S <= L; ++S) {
        int n = sp.na(S); Vd A((size_t)n * n, 0.0), w;
        if (S < L) gemm(false, true, n, n, sp.na(S + 1), 1.0, Sm[S + L].data(), sp.na(S + 1), Sm[S + L].data(), sp.na(S + 1), 0.0, A.data(), n);
        eigh(n, A, w);
        int m = 0; while (m < n && w[m] < 1e-6) ++m;
        assert(m == n || w[m] > 0.5);
        Vd hw(A.begin(), A.begin() + (size_t)m * n);
        if (S == 0) {
            for (const auto& k : K) assert(k[0] == 0);
            Vd g((size_t)m * n, 0.0); g[0] = 1.0; assert(sp.st[L][0] == 0);
            int cnt = 1;
            for (int a = 0; a < m && cnt < m; ++a) {
                Vd v(&hw[(size_t)a * n], &hw[(size_t)a * n] + n);
                for (int rep = 0; rep < 2; ++rep) for (int u = 0; u < cnt; ++u) { double c = dot(n, &g[(size_t)u * n], v.data()); cblas_daxpy(n, -c, &g[(size_t)u * n], 1, v.data(), 1); }
                double nr = std::sqrt(dot(n, v.data(), v.data()));
                if (nr > 1e-5) { for (int i = 0; i < n; ++i) g[(size_t)cnt * n + i] = v[i] / nr; ++cnt; }
            }
            assert(cnt == m); hw = std::move(g);
        }
        sp.mult[S] = m; sp.U[S].resize(2 * S + 1); sp.U[S][2 * S] = std::move(hw);
        for (int M = S - 1; M >= -S; --M) {
            int lo = sp.na(M), hi = sp.na(M + 1); sp.U[S][M + S].assign((size_t)m * lo, 0.0);
            gemm(false, true, m, lo, hi, 1.0 / std::sqrt(double(S * (S + 1) - (M + 1) * M)), sp.U[S][M + 1 + S].data(), hi, Sm[M + L].data(), hi, 0.0, sp.U[S][M + S].data(), lo);
        }
    }
    return sp;
}

// U multiplied by a local orthogonal matrix: the effective operator is R O R^T.
struct UVar { const Space* sp; std::vector<std::vector<Vd>> U; std::vector<std::vector<Vf>> Uf; };
static UVar make_uvar(const Space& sp, const std::function<double(int, int)>* R) {
    UVar v; v.sp = &sp; v.U = sp.U; v.Uf.resize(sp.U.size());
    for (size_t S = 0; S < sp.U.size(); ++S) {
        for (int M = -(int)S; M <= (int)S; ++M) {
            const Vi& st = sp.st[M + sp.Smax]; int n = (int)st.size(), m = sp.mult[S]; Vd& u = v.U[S][M + S];
            if (R) {
                Vd Rm((size_t)n * n); for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) Rm[(size_t)i * n + j] = (*R)(st[i], st[j]);
                u.assign((size_t)m * n, 0.0); gemm(false, true, m, n, n, 1.0, sp.U[S][M + S].data(), n, Rm.data(), n, 0.0, u.data(), n);
            }
            v.Uf[S].emplace_back(u.begin(), u.end());
        }
    }
    return v;
}

// ---------------------------------------------------------------- parameters
using Rep = std::vector<Vd>;             // one mult x mult orthogonal matrix per S
struct Fam {
    std::string name; const Space* sp; std::vector<size_t> off; Vd met;
    bool zero_vac = true, traceless = false, frozen = false;
    std::vector<std::vector<Rep>> stages; std::vector<Vi> parity;
};
struct Scal { std::string name; size_t off; double met; bool frozen; };
using FamList = std::vector<std::pair<int, double>>;

struct ParamSet {
    std::vector<Fam> F; std::vector<Scal> C; size_t N = 0; Vd imet;
    int add(const std::string& nm, const Space* sp, double met0, bool weight_2S1) {
        Fam f; f.name = nm; f.sp = sp;
        for (int S = 0; S <= sp->Smax; ++S) { f.off.push_back(N); N += (size_t)sp->mult[S] * sp->mult[S]; f.met.push_back(met0 * (weight_2S1 ? 2 * S + 1 : 1)); }
        F.push_back(std::move(f)); return (int)F.size() - 1;
    }
    int add_scalar(const std::string& nm, double met, bool frozen = false) { C.push_back({nm, N++, met, frozen}); return (int)C.size() - 1; }
    void finish() {
        imet.assign(N, 0.0);
        for (const auto& f : F) if (!f.frozen) for (int S = 0; S <= f.sp->Smax; ++S) { size_t m2 = (size_t)f.sp->mult[S] * f.sp->mult[S]; std::fill_n(&imet[f.off[S]], m2, 1.0 / f.met[S]); }
        for (const auto& c : C) if (!c.frozen) imet[c.off] = 1.0 / c.met;
    }
    void project(Vd& g) const {
        std::vector<std::pair<int, int>> jobs;
        for (int f = 0; f < (int)F.size(); ++f) for (int S = 0; S <= F[f].sp->Smax; ++S) jobs.emplace_back(f, S);
        for (const auto& c : C) if (c.frozen) g[c.off] = 0.0;
        pfor((int)jobs.size(), [&](int j) {
            const Fam& f = F[jobs[j].first]; int S = jobs[j].second, m = f.sp->mult[S]; double* B = &g[f.off[S]]; size_t m2 = (size_t)m * m;
            if (f.frozen) { std::fill_n(B, m2, 0.0); return; }
            for (int a = 0; a < m; ++a) for (int b = a + 1; b < m; ++b) B[(size_t)a * m + b] = B[(size_t)b * m + a] = 0.5 * (B[(size_t)a * m + b] + B[(size_t)b * m + a]);
            if (S == 0 && f.zero_vac) for (int a = 0; a < m; ++a) B[a] = B[(size_t)a * m] = 0.0;
            if (!f.parity.empty()) for (int a = 0; a < m; ++a) for (int b = 0; b < m; ++b) if (f.parity[S][a] != f.parity[S][b]) B[(size_t)a * m + b] = 0.0;
            if (f.stages.empty()) return;
            Vd X(B, B + m2), T(m2), A;
            for (const auto& st : f.stages) {
                A = X;
                for (const auto& R : st) {
                    gemm(false, false, m, m, m, 1.0, R[S].data(), m, X.data(), m, 0.0, T.data(), m);
                    gemm(false, true, m, m, m, 1.0, T.data(), m, R[S].data(), m, 1.0, A.data(), m);
                }
                for (size_t i = 0; i < m2; ++i) X[i] = A[i] / double(st.size() + 1);
            }
            if (f.traceless) for (size_t i = 0; i < m2; ++i) B[i] -= X[i]; else std::copy(X.begin(), X.end(), B);
            for (int a = 0; a < m; ++a) for (int b = a + 1; b < m; ++b) B[(size_t)a * m + b] = B[(size_t)b * m + a] = 0.5 * (B[(size_t)a * m + b] + B[(size_t)b * m + a]);
        });
    }
};

