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

// <j1 m1 j2 m2 | J M>
static double clebsch(int j1, int m1, int j2, int m2, int J, int M) {
    if (m1 + m2 != M || J < std::abs(j1 - j2) || J > j1 + j2 || std::abs(m1) > j1 || std::abs(m2) > j2 || std::abs(M) > J) return 0;
    auto f = [](int n) { return std::tgamma(n + 1.0); }; double s = 0;
    for (int k = std::max({0, j2 - J - m1, j1 - J + m2}); k <= std::min({j1 + j2 - J, j1 - m1, j2 + m2}); ++k) s += (k % 2 ? -1 : 1) / (f(k) * f(j1 + j2 - J - k) * f(j1 - m1 - k) * f(j2 + m2 - k) * f(J - j2 + m1 + k) * f(J - j1 - m2 + k));
    return s * std::sqrt((2 * J + 1) * f(J + j1 - j2) * f(J - j1 + j2) * f(j1 + j2 - J) / f(j1 + j2 + J + 1) * f(J + M) * f(J - M) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2));
}
static double sixj(int a, int b, int c, int d, int e, int f) {
    auto F = [](int n) { return std::tgamma(n + 1.0); }; auto D = [&](int x, int y, int z) { return std::sqrt(F(x + y - z) * F(x - y + z) * F(-x + y + z) / F(x + y + z + 1)); }; auto T = [](int x, int y, int z) { return z >= std::abs(x - y) && z <= x + y; };
    if (!T(a, b, c) || !T(a, e, f) || !T(d, b, f) || !T(d, e, c)) return 0; double s = 0;
    for (int t = std::max({a + b + c, a + e + f, d + b + f, d + e + c}); t <= std::min({a + b + d + e, b + c + e + f, c + a + f + d}); ++t) s += (t % 2 ? -1 : 1) * F(t + 1) / (F(t - a - b - c) * F(t - a - e - f) * F(t - d - b - f) * F(t - d - e - c) * F(a + b + d + e - t) * F(b + c + e + f - t) * F(c + a + f + d - t));
    return s * D(a, b, c) * D(a, e, f) * D(d, b, f) * D(d, e, c);
}
// <(S1 Se) J | A.T | (S2 Se) J> / <S1 || A || S2> for a vector operator A on the first factor and the spin T of the second
static double recoupling(int S1, int S2, int Se, int J) { return ((S2 + Se + J) % 2 ? -1 : 1) * std::sqrt(Se * (Se + 1.0) * (2 * Se + 1)) * sixj(J, Se, S1, 1, S2, Se); }

// Four dimers coupled to a spin Se to total spin J; the multiplets of J are ordered by the spin S of the four dimers.
// dimer: the spin is the triplet of a fifth dimer in bits 8, 9, otherwise the state is s + 256 (m + Se).
static Space coupled_space(const Space& a, int Se, bool dimer) {
    Space sp; sp.Smax = a.Smax + Se; const int L = sp.Smax; sp.st.resize(2 * L + 1); sp.U.resize(L + 1); sp.mult.assign(L + 1, 0); struct St { int M8, i, m; double c; }; std::vector<std::vector<St>> of(2 * L + 1); const double r = std::sqrt(0.5);
    for (int M = -L; M <= L; ++M) {
        auto put = [&](int m, int code, double c) { int M8 = M - m; if (std::abs(M8) > a.Smax) return 0; const Vi& s = a.st[M8 + a.Smax]; for (int i = 0; i < (int)s.size(); ++i) { sp.st[M + L].push_back(s[i] + 256 * code); of[M + L].push_back({M8, i, m, c}); } return (int)s.size(); };
        if (dimer) { sp.npair.push_back(put(0, 1, r)); put(-1, 0, 1); put(1, 3, 1); put(0, 2, r); } else for (int m = -Se; m <= Se; ++m) put(m, m + Se, 1);
    }
    for (int J = 0; J <= L; ++J) { sp.U[J].resize(2 * J + 1); for (int S = std::abs(J - Se); S <= std::min(J + Se, a.Smax); ++S) sp.mult[J] += a.mult[S];
        for (int M = -J; M <= J; ++M) { const auto& o = of[M + L]; const int n = (int)o.size(); Vd& u = sp.U[J][M + J]; u.assign((size_t)sp.mult[J] * n, 0.0); int row = 0;
            for (int S = std::abs(J - Se); S <= std::min(J + Se, a.Smax); row += a.mult[S++]) for (int i = 0; i < n; ++i) { if (std::abs(o[i].M8) > S) continue; const double c = o[i].c * clebsch(S, o[i].M8, Se, o[i].m, J, M); const Vd& v = a.U[S][o[i].M8 + S]; const int w = a.na(o[i].M8); for (int k = 0; k < a.mult[S]; ++k) u[(size_t)(row + k) * n + i] = c * v[(size_t)k * w + o[i].i]; } } }
    return sp;
}

// Four dimers and further states with codes c (S_z = Mc[c]), given as multiplets: v[m + j] lists (code, amplitude). The multiplets of J are ordered by x, then by the spin S of the four dimers.
struct Multiplet { int j; std::vector<std::vector<std::pair<int, double>>> v; };
static Space extended_space(const Space& a, const std::vector<Multiplet>& xs, const Vi& Mc) {
    Space sp; for (const auto& x : xs) sp.Smax = std::max(sp.Smax, a.Smax + x.j); const int L = sp.Smax; sp.st.resize(2 * L + 1); sp.U.resize(L + 1); sp.mult.assign(L + 1, 0); struct St { int M4, i, c; }; std::vector<std::vector<St>> of(2 * L + 1);
    for (int M = -L; M <= L; ++M) for (int c = 0; c < (int)Mc.size(); ++c) { int M4 = M - Mc[c]; if (std::abs(M4) > a.Smax) continue; const Vi& s = a.st[M4 + a.Smax]; for (int i = 0; i < (int)s.size(); ++i) { sp.st[M + L].push_back(s[i] + 256 * c); of[M + L].push_back({M4, i, c}); } }
    for (int J = 0; J <= L; ++J) { sp.U[J].resize(2 * J + 1); for (const auto& x : xs) for (int S = std::abs(J - x.j); S <= std::min(J + x.j, a.Smax); ++S) sp.mult[J] += a.mult[S];
        for (int M = -J; M <= J; ++M) { const auto& o = of[M + L]; const int n = (int)o.size(); Vd& u = sp.U[J][M + J]; u.assign((size_t)sp.mult[J] * n, 0.0); int row = 0;
            for (const auto& x : xs) for (int S = std::abs(J - x.j); S <= std::min(J + x.j, a.Smax); row += a.mult[S++]) for (int i = 0; i < n; ++i) { const int m = M - o[i].M4; if (std::abs(o[i].M4) > S || std::abs(m) > x.j) continue; double c = 0; for (auto [k, w] : x.v[m + x.j]) if (k == o[i].c) c += w; if (c == 0) continue; c *= clebsch(S, o[i].M4, x.j, m, J, M); const Vd& v = a.U[S][o[i].M4 + S]; const int w = a.na(o[i].M4); for (int k = 0; k < a.mult[S]; ++k) u[(size_t)(row + k) * n + i] = c * v[(size_t)k * w + o[i].i]; } } }
    return sp;
}

// ---------------------------------------------------------------- parameters
using Rep = std::vector<Vd>;             // one mult x mult orthogonal matrix per S
struct Fam {
    std::string name; const Space* sp; std::vector<size_t> off; Vd met;
    bool zero_vac = true, traceless = false, frozen = false;
    std::vector<std::vector<Rep>> stages; std::vector<Vi> parity;
    std::vector<Rep> odd;                // reflections under which the operator changes sign
};
// Vector operator on four dimers: reduced matrix elements <S||A||S> (symmetric) and <S||A||S+1>, with <S+1||A||S> fixed by A.T being symmetric.
struct VecFam { std::string name; Vi m; std::vector<size_t> diag, up; double met; bool frozen; };
struct Scal { std::string name; size_t off; double met; bool frozen; };
using FamList = std::vector<std::pair<int, double>>;

struct ParamSet {
    std::vector<Fam> F; std::vector<Scal> C; std::vector<VecFam> V; size_t N = 0; Vd imet; std::function<void(Vd&)> link; // link: conditions between families
    int add(const std::string& nm, const Space* sp, double met0, bool weight_2S1) {
        Fam f; f.name = nm; f.sp = sp;
        for (int S = 0; S <= sp->Smax; ++S) { f.off.push_back(N); N += (size_t)sp->mult[S] * sp->mult[S]; f.met.push_back(met0 * (weight_2S1 ? 2 * S + 1 : 1)); }
        F.push_back(std::move(f)); return (int)F.size() - 1;
    }
    int add_scalar(const std::string& nm, double met, bool frozen = false) { C.push_back({nm, N++, met, frozen}); return (int)C.size() - 1; }
    int add_vector(const std::string& nm, const Vi& m, double met, bool frozen) {
        VecFam v{nm, m, {}, {}, met, frozen};
        for (size_t S = 0; S < m.size(); ++S) { v.diag.push_back(N); N += (size_t)m[S] * m[S]; } for (size_t S = 0; S + 1 < m.size(); ++S) { v.up.push_back(N); N += (size_t)m[S] * m[S + 1]; }
        V.push_back(v); return (int)V.size() - 1;
    }
    void finish() {
        imet.assign(N, 0.0);
        for (const auto& f : F) if (!f.frozen) for (int S = 0; S <= f.sp->Smax; ++S) { size_t m2 = (size_t)f.sp->mult[S] * f.sp->mult[S]; std::fill_n(&imet[f.off[S]], m2, 1.0 / f.met[S]); }
        for (const auto& c : C) if (!c.frozen) imet[c.off] = 1.0 / c.met;
        for (const auto& v : V) if (!v.frozen) { for (size_t S = 1; S < v.m.size(); ++S) std::fill_n(&imet[v.diag[S]], (size_t)v.m[S] * v.m[S], 1.0 / v.met); for (size_t S = 0; S + 1 < v.m.size(); ++S) std::fill_n(&imet[v.up[S]], (size_t)v.m[S] * v.m[S + 1], 0.5 / v.met); }
    }
    void project(Vd& g) const {
        std::vector<std::pair<int, int>> jobs;
        for (int f = 0; f < (int)F.size(); ++f) for (int S = 0; S <= F[f].sp->Smax; ++S) jobs.emplace_back(f, S);
        for (const auto& c : C) if (c.frozen) g[c.off] = 0.0;
        for (const auto& v : V) {
            for (size_t S = 0; S < v.m.size(); ++S) { int m = v.m[S]; double* B = &g[v.diag[S]]; if (v.frozen || S == 0) std::fill_n(B, (size_t)m * m, 0.0); for (int a = 0; a < m; ++a) for (int b = a + 1; b < m; ++b) B[(size_t)a * m + b] = B[(size_t)b * m + a] = 0.5 * (B[(size_t)a * m + b] + B[(size_t)b * m + a]); }
            if (v.frozen) for (size_t S = 0; S + 1 < v.m.size(); ++S) std::fill_n(&g[v.up[S]], (size_t)v.m[S] * v.m[S + 1], 0.0);
        }
        pfor((int)jobs.size(), [&](int j) {
            const Fam& f = F[jobs[j].first]; int S = jobs[j].second, m = f.sp->mult[S]; double* B = &g[f.off[S]]; size_t m2 = (size_t)m * m;
            if (f.frozen) { std::fill_n(B, m2, 0.0); return; }
            for (int a = 0; a < m; ++a) for (int b = a + 1; b < m; ++b) B[(size_t)a * m + b] = B[(size_t)b * m + a] = 0.5 * (B[(size_t)a * m + b] + B[(size_t)b * m + a]);
            if (S == 0 && f.zero_vac) for (int a = 0; a < m; ++a) B[a] = B[(size_t)a * m] = 0.0;
            if (!f.parity.empty()) for (int a = 0; a < m; ++a) for (int b = 0; b < m; ++b) if (f.parity[S][a] != f.parity[S][b]) B[(size_t)a * m + b] = 0.0;
            if (f.stages.empty() && f.odd.empty()) return;
            Vd X(B, B + m2), T(m2), A;
            for (const auto& st : f.stages) {
                A = X;
                for (const auto& R : st) {
                    gemm(false, false, m, m, m, 1.0, R[S].data(), m, X.data(), m, 0.0, T.data(), m);
                    gemm(false, true, m, m, m, 1.0, T.data(), m, R[S].data(), m, 1.0, A.data(), m);
                }
                for (size_t i = 0; i < m2; ++i) X[i] = A[i] / double(st.size() + 1);
            }
            for (const auto& R : f.odd) {
                gemm(false, false, m, m, m, 1.0, R[S].data(), m, X.data(), m, 0.0, T.data(), m); A.resize(m2);
                gemm(false, true, m, m, m, 1.0, T.data(), m, R[S].data(), m, 0.0, A.data(), m); for (size_t i = 0; i < m2; ++i) X[i] = 0.5 * (X[i] - A[i]);
            }
            if (f.traceless) for (size_t i = 0; i < m2; ++i) B[i] -= X[i]; else std::copy(X.begin(), X.end(), B);
            for (int a = 0; a < m; ++a) for (int b = a + 1; b < m; ++b) B[(size_t)a * m + b] = B[(size_t)b * m + a] = 0.5 * (B[(size_t)a * m + b] + B[(size_t)b * m + a]);
        });
        if (link) link(g);
    }
};

