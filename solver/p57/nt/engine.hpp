// Sectors, block matrix-vector products (n x k, float or double) and gradients for the 3D clusters.
#pragma once
#include "spaces.hpp"
struct Csr { Vi ptr{0}, col; Vd val; };
struct Slice { int M, ne; Vi tab; };
using Slices = std::shared_ptr<std::vector<Slice>>;
struct Sub { int fam; double c; std::vector<std::vector<std::pair<int, int>>> at; };  // at[J]: (spin block of the family, first row in the block J)
struct EffOp { const UVar* uv; FamList fams; std::vector<Vd> D; std::vector<Vf> Df; std::vector<Vd> Dm; std::vector<Vf> Dmf; int vec = -1, Se = 0; double vc = 0; std::vector<Sub> subs; Vi v0; }; // with mirror pairs D holds the even block and Dm the odd one
struct Term { int op, prep; Slices sl; };                                   // prep 0: v, 1: plaquette product basis, 2+d: P_T(d) v
struct STerm { FamList pars; int prep; std::shared_ptr<Csr> A; };           // A empty: identity
struct ProdBasis { std::array<Vd, 9> B; std::array<Vf, 9> Bf; std::array<int, 9> dim{}; struct Part { int a, b; Vi in, out; }; std::vector<Part> part; }; // part: up spins of the two plaquettes and the states
struct Sector {
    std::string name; int cl = 0, n = 0, zero = -1; Vd phi;
    std::vector<Term> terms; std::vector<STerm> st;
    const ProdBasis* pb = nullptr; const std::vector<Vi>* pt = nullptr;      // pt[d]: index of the state with dimer d flipped, -1 if triplet
};
template <class T> static const std::vector<T>& pick(const Vd& a, const Vf& b) { if constexpr (std::is_same_v<T, double>) return a; else return b; }

// Accumulated gradient: one symmetric matrix per operator and S_z block, one number per scalar.
struct Acc { std::vector<std::vector<Vd>> G; Vd sc; std::unique_ptr<std::mutex[]> mu; std::mutex ms; };

struct Engine {
    ParamSet P; std::vector<EffOp> ops; std::vector<Sector> sec; Vd par;

    // Blocks of A.T between multiplets S and S or S + 1 of four dimers, both coupled to total spin J: f(first row, first column, rows, columns, parameters, factor)
    template <class F> void vector_blocks(const EffOp& o, int J, F&& f) const {
        const VecFam& v = P.V[o.vec]; int r = o.v0.empty() ? 0 : o.v0[J];
        for (int S = std::abs(J - o.Se); S <= std::min(J + o.Se, (int)v.m.size() - 1); r += v.m[S++]) { if (S) f(r, r, v.m[S], v.m[S], v.diag[S], o.vc * recoupling(S, S, o.Se, J)); if (S < std::min(J + o.Se, (int)v.m.size() - 1)) f(r, r + v.m[S], v.m[S], v.m[S + 1], v.up[S], o.vc * recoupling(S, S + 1, o.Se, J)); }
    }
    void set_params(const Vd& p) {
        par = p;
        pfor((int)ops.size(), [&](int i) {
            EffOp& o = ops[i]; const Space& sp = *o.uv->sp; o.D.assign(2 * sp.Smax + 1, {}); o.Df.assign(2 * sp.Smax + 1, {});
            for (int M = -sp.Smax; M <= sp.Smax; ++M) o.D[M + sp.Smax].assign((size_t)sp.na(M) * sp.na(M), 0.0);
            for (int S = 0; S <= sp.Smax; ++S) {
                int m = sp.mult[S]; if (!m) continue; Vd O((size_t)m * m, 0.0), T;
                for (auto [f, c] : o.fams) cblas_daxpy(m * m, c, &p[P.F[f].off[S]], 1, O.data(), 1);
                if (o.vec >= 0) vector_blocks(o, S, [&](int r, int q, int a, int b, size_t at, double c) { for (int i = 0; i < a; ++i) for (int j = 0; j < b; ++j) { double z = c * p[at + (size_t)i * b + j]; O[(size_t)(r + i) * m + q + j] += z; if (r != q) O[(size_t)(q + j) * m + r + i] += z; } });
                for (const auto& u : o.subs) for (auto [Q, r] : u.at[S]) { int a = P.F[u.fam].sp->mult[Q]; const double* z = &p[P.F[u.fam].off[Q]]; for (int i = 0; i < a; ++i) for (int j = 0; j < a; ++j) O[(size_t)(r + i) * m + r + j] += u.c * z[(size_t)i * a + j]; }
                for (int M = -S; M <= S; ++M) {
                    int na = sp.na(M); T.resize((size_t)m * na); const Vd& U = o.uv->U[S][M + S];
                    gemm(false, false, m, na, m, 1.0, O.data(), m, U.data(), na, 0.0, T.data(), na);
                    gemm(true, false, na, na, m, 1.0, U.data(), na, T.data(), na, 1.0, o.D[M + sp.Smax].data(), na);
                }
            }
            o.Dm.assign(o.D.size(), {}); o.Dmf.assign(o.D.size(), {});
            if (!sp.npair.empty()) for (size_t j = 0; j < o.D.size(); ++j) {
                int n = sp.na((int)j - sp.Smax), np = sp.npair[j], ne = n - np; const Vd& D = o.D[j]; auto at = [&](int a, int b) { return D[(size_t)a * n + b]; }; Vd p((size_t)ne * ne), q((size_t)np * np); const double r = std::sqrt(2.0);
                for (int a = 0; a < ne; ++a) for (int b = 0; b < ne; ++b) p[(size_t)a * ne + b] = a < np && b < np ? at(a, b) + at(a, b + ne) : (a < np || b < np ? r * at(a, b) : at(a, b));
                for (int a = 0; a < np; ++a) for (int b = 0; b < np; ++b) q[(size_t)a * np + b] = at(a, b) - at(a, b + ne);
                o.D[j] = std::move(p); o.Dmf[j].assign(q.begin(), q.end()); o.Dm[j] = std::move(q);
            }
            for (size_t j = 0; j < o.D.size(); ++j) o.Df[j].assign(o.D[j].begin(), o.D[j].end());
        });
    }
    template <class T> static void to_prod(const Sector& s, const T* X, T* Y, int b, bool back) {
        const ProdBasis& B = *s.pb; std::vector<T> G, H;
        for (const auto& pt : B.part) {
            int nA = B.dim[pt.a], nB = B.dim[pt.b]; size_t z = (size_t)nA * nB; G.resize(z * b); H.resize(z * b);
            const Vi &in = back ? pt.out : pt.in, &out = back ? pt.in : pt.out;
            for (size_t i = 0; i < z; ++i) std::copy_n(X + (size_t)in[i] * b, b, &G[i * b]);
            gemm(back, false, nA, nB * b, nA, (T)1, pick<T>(B.B[pt.a], B.Bf[pt.a]).data(), nA, G.data(), nB * b, (T)0, H.data(), nB * b);
            for (int a = 0; a < nA; ++a) gemm(back, false, nB, b, nB, (T)1, pick<T>(B.B[pt.b], B.Bf[pt.b]).data(), nB, &H[(size_t)a * nB * b], b, (T)0, &G[(size_t)a * nB * b], b);
            for (size_t i = 0; i < z; ++i) std::copy_n(&G[i * b], b, Y + (size_t)out[i] * b);
        }
    }
    template <class T> static void proj_t(const Sector& s, int d, const T* X, T* Y, int b) {
        const Vi& f = (*s.pt)[d];
        for (int i = 0; i < s.n; ++i) { const T *x = X + (size_t)i * b, *z = f[i] < 0 ? x : X + (size_t)f[i] * b; for (int k = 0; k < b; ++k) Y[(size_t)i * b + k] = (T)0.5 * (x[k] + z[k]); }
    }
    template <class T> static void add_csr(const Csr& A, double c, const T* x, T* y, int n, int b) {
        for (int i = 0; i < n; ++i) for (int q = A.ptr[i]; q < A.ptr[i + 1]; ++q) {
            T a = (T)(c * A.val[q]); const T* xx = x + (size_t)A.col[q] * b; T* yy = y + (size_t)i * b;
            for (int k = 0; k < b; ++k) yy[k] += a * xx[k];
        }
    }
    template <class T> static void gather(const Vi& tab, const T* x, T* G, int b) { for (size_t i = 0; i < tab.size(); ++i) std::copy_n(x + (size_t)tab[i] * b, b, G + i * b); }
    // Source vector of a term: the input, its product-basis form, or its projection on a dimer triplet.
    template <class T> struct Src {
        const Sector& s; const T* X; int b; std::vector<T> XC, XT; int cur = -1;
        Src(const Sector& s_, const T* x, int b_) : s(s_), X(x), b(b_) { if (s.pb) { XC.resize((size_t)s.n * b); to_prod(s, X, XC.data(), b, false); } }
        const T* get(int prep) { if (prep == 0) return X; if (prep == 1) return XC.data(); if (cur != prep) { XT.resize((size_t)s.n * b); proj_t(s, prep - 2, X, XT.data(), b); cur = prep; } return XT.data(); }
    };
    template <class T> void apply(const Sector& s, const T* X, T* Y, int b) const {
        size_t nb = (size_t)s.n * b; std::fill_n(Y, nb, (T)0); Src<T> src(s, X, b); std::vector<T> YC(s.pb ? nb : 0, (T)0), G, R;
        for (const auto& t : s.terms) {
            const EffOp& o = ops[t.op]; const Space& sp = *o.uv->sp; const T* x = src.get(t.prep); T* y = t.prep == 1 ? YC.data() : Y;
            for (const auto& sl : *t.sl) {
                const int na = sp.na(sl.M), np = sp.npair.empty() ? 0 : sp.npair[sl.M + sp.Smax], nv = na - np, step = std::max(1, 131072 / (na * b)); const T* Dm = np ? pick<T>(o.Dm[sl.M + sp.Smax], o.Dmf[sl.M + sp.Smax]).data() : nullptr; const T* D = pick<T>(o.D[sl.M + sp.Smax], o.Df[sl.M + sp.Smax]).data(); // environments are taken in portions that fit in the cache
                for (int e0 = 0; e0 < sl.ne; e0 += step) {
                    const int ne = std::min(step, sl.ne - e0); G.resize((size_t)na * ne * b); R.resize(G.size()); T* gg = G.data();
                    for (int a = 0; a < na; ++a) { const int* tb = &sl.tab[(size_t)a * sl.ne + e0]; for (int e = 0; e < ne; ++e, gg += b) std::copy_n(x + (size_t)tb[e] * b, b, gg); }
                    const int w = ne * b;
                    if (np) {
                        auto turn = [&](T* z) { const T c = (T)std::sqrt(0.5); for (int a = 0; a < np; ++a) { T *u = z + (size_t)a * w, *v = z + (size_t)(a + nv) * w; for (int k = 0; k < w; ++k) { T p = c * (u[k] + v[k]); v[k] = c * (u[k] - v[k]); u[k] = p; } } };
                        turn(G.data()); gemm(false, false, nv, w, nv, (T)1, D, nv, G.data(), w, (T)0, R.data(), w); gemm(false, false, np, w, np, (T)1, Dm, np, &G[(size_t)nv * w], w, (T)0, &R[(size_t)nv * w], w); turn(R.data());
                    } else gemm(false, false, na, w, na, (T)1, D, na, G.data(), w, (T)0, R.data(), w);
                    const T* rr = R.data();
                    for (int a = 0; a < na; ++a) { const int* tb = &sl.tab[(size_t)a * sl.ne + e0]; for (int e = 0; e < ne; ++e, rr += b) { T* yy = y + (size_t)tb[e] * b; for (int k = 0; k < b; ++k) yy[k] += rr[k]; } }
                }
            }
        }
        for (const auto& t : s.st) {
            double c = 0; for (auto [j, a] : t.pars) c += a * par[P.C[j].off]; if (c == 0) continue;
            const T* x = src.get(t.prep); T* y = t.prep == 1 ? YC.data() : Y;
            if (t.A) add_csr(*t.A, c, x, y, s.n, b); else for (size_t i = 0; i < nb; ++i) y[i] += (T)c * x[i];
        }
        if (s.pb) { std::vector<T> Z(nb); to_prod(s, YC.data(), Z.data(), b, true); for (size_t i = 0; i < nb; ++i) Y[i] += Z[i]; }
    }

    void init(Acc& a) const { a.G.resize(ops.size()); a.mu = std::make_unique<std::mutex[]>(ops.size()); a.sc.assign(P.C.size(), 0.0); for (size_t i = 0; i < ops.size(); ++i) { const Space& sp = *ops[i].uv->sp; for (int M = -sp.Smax; M <= sp.Smax; ++M) a.G[i].emplace_back((size_t)sp.na(M) * sp.na(M), 0.0); } }
    // A += c * derivative of tr(Z^T H Z), Z stored n x k.
    void grad(const Sector& s, const double* Z, int k, double c, Acc& A) const {
        Src<double> src(s, Z, k); Vd G, R;
        for (const auto& t : s.terms) {
            const Space& sp = *ops[t.op].uv->sp; const double* x = src.get(t.prep);
            for (const auto& sl : *t.sl) {
                int na = sp.na(sl.M); G.resize((size_t)na * sl.ne * k); R.resize((size_t)na * na); gather(sl.tab, x, G.data(), k);
                gemm(false, true, na, na, sl.ne * k, c, G.data(), sl.ne * k, G.data(), sl.ne * k, 0.0, R.data(), na);
                std::lock_guard<std::mutex> l(A.mu[t.op]); cblas_daxpy(na * na, 1.0, R.data(), 1, A.G[t.op][sl.M + sp.Smax].data(), 1);
            }
        }
        for (const auto& t : s.st) {
            const double* x = src.get(t.prep); double v = 0; size_t nk = (size_t)s.n * k;
            if (!t.A) v = dot(nk, x, x); else { Vd Y(nk, 0.0); add_csr(*t.A, 1.0, x, Y.data(), s.n, k); v = dot(nk, x, Y.data()); }
            std::lock_guard<std::mutex> l(A.ms); for (auto [j, a] : t.pars) A.sc[j] += c * a * v;
        }
    }
    // Like grad, but the scalars accumulate the squared norm of the operator applied to Z.
    void density(const Sector& s, const double* Z, int k, double c, Acc& A) const {
        Src<double> src(s, Z, k); Vd G, R; for (const auto& t : s.terms) { const Space& sp = *ops[t.op].uv->sp; const double* x = src.get(t.prep); for (const auto& sl : *t.sl) { int na = sp.na(sl.M); G.resize((size_t)na * sl.ne * k); R.resize((size_t)na * na); gather(sl.tab, x, G.data(), k); gemm(false, true, na, na, sl.ne * k, c, G.data(), sl.ne * k, G.data(), sl.ne * k, 0.0, R.data(), na); std::lock_guard<std::mutex> l(A.mu[t.op]); cblas_daxpy(na * na, 1.0, R.data(), 1, A.G[t.op][sl.M + sp.Smax].data(), 1); } }
        for (const auto& t : s.st) { const double* x = src.get(t.prep); size_t nk = (size_t)s.n * k; Vd Y; if (t.A) { Y.assign(nk, 0.0); add_csr(*t.A, 1.0, x, Y.data(), s.n, k); x = Y.data(); } double v = dot(nk, x, x); std::lock_guard<std::mutex> l(A.ms); for (auto [j, a] : t.pars) A.sc[j] += 2 * c * a * a * v; }
    }
    // Sum over operators of (coefficient)^2 times the density matrix in the multiplet basis; blocks of vector operators receive the sum of the diagonals of rows and columns.
    Vd collect_density(const Acc& A) const {
        Vd g(P.N, 0.0); std::mutex mu; pfor((int)ops.size(), [&](int i) { const EffOp& o = ops[i]; const Space& sp = *o.uv->sp; for (int S = 0; S <= sp.Smax; ++S) { int m = sp.mult[S]; if (!m) continue; Vd R((size_t)m * m, 0.0), T;
            for (int M = -S; M <= S; ++M) { int na = sp.na(M); const Vd& U = o.uv->U[S][M + S]; T.resize((size_t)m * na); gemm(false, false, m, na, na, 1.0, U.data(), na, A.G[i][M + sp.Smax].data(), na, 0.0, T.data(), na); gemm(false, true, m, m, na, 1.0, T.data(), na, U.data(), na, 1.0, R.data(), m); }
            std::lock_guard<std::mutex> l(mu); for (auto [f, c] : o.fams) cblas_daxpy(m * m, c * c, R.data(), 1, &g[P.F[f].off[S]], 1);
            for (const auto& u : o.subs) for (auto [Q, r] : u.at[S]) { int a = P.F[u.fam].sp->mult[Q]; double* z = &g[P.F[u.fam].off[Q]]; for (int i = 0; i < a; ++i) for (int j = 0; j < a; ++j) z[(size_t)i * a + j] += u.c * u.c * R[(size_t)(r + i) * m + r + j]; }
            if (o.vec >= 0) vector_blocks(o, S, [&](int r, int q, int a, int b, size_t at, double c) { for (int i = 0; i < a; ++i) for (int j = 0; j < b; ++j) g[at + (size_t)i * b + j] += (r != q ? 2 : 1) * c * c * (R[(size_t)(r + i) * (m + 1)] + R[(size_t)(q + j) * (m + 1)]); }); } });
        for (size_t j = 0; j < P.C.size(); ++j) g[P.C[j].off] = A.sc[j]; return g;
    }
    // A += c * derivative of tr(H (X V^T + V X^T)), X and V stored n x k.
    template <class T> void grad2(const Sector& s, const T* X, const T* V, int k, double c, Acc& A) const {
        Src<T> sx(s, X, k), sv(s, V, k); std::vector<T> G, H, R;
        for (const auto& t : s.terms) {
            const Space& sp = *ops[t.op].uv->sp; const T *x = sx.get(t.prep), *v = sv.get(t.prep);
            for (const auto& sl : *t.sl) {
                int na = sp.na(sl.M); G.resize((size_t)na * sl.ne * k); H.resize(G.size()); R.resize((size_t)na * na); gather(sl.tab, x, G.data(), k); gather(sl.tab, v, H.data(), k);
                gemm(false, true, na, na, sl.ne * k, (T)c, G.data(), sl.ne * k, H.data(), sl.ne * k, (T)0, R.data(), na);
                std::lock_guard<std::mutex> l(A.mu[t.op]); double* g = A.G[t.op][sl.M + sp.Smax].data(); for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) g[(size_t)a * na + b] += (double)R[(size_t)a * na + b] + R[(size_t)b * na + a];
            }
        }
        for (const auto& t : s.st) {
            const T *x = sx.get(t.prep), *v = sv.get(t.prep); double z = 0; size_t nk = (size_t)s.n * k; std::vector<T> Y; if (t.A) { Y.assign(nk, (T)0); add_csr(*t.A, 1.0, x, Y.data(), s.n, k); x = Y.data(); }
            for (size_t i = 0; i < nk; ++i) z += (double)x[i] * v[i];
            std::lock_guard<std::mutex> l(A.ms); for (auto [j, a] : t.pars) A.sc[j] += 2 * c * a * z;
        }
    }
    // Derivative with respect to the parameter vector, before projection.
    Vd collect(const Acc& A) const {
        Vd g(P.N, 0.0); std::mutex mu;
        pfor((int)ops.size(), [&](int i) {
            const EffOp& o = ops[i]; const Space& sp = *o.uv->sp;
            for (int S = 0; S <= sp.Smax; ++S) {
                int m = sp.mult[S]; if (!m) continue; Vd R((size_t)m * m, 0.0), T;
                for (int M = -S; M <= S; ++M) { int na = sp.na(M); const Vd& U = o.uv->U[S][M + S]; T.resize((size_t)m * na); gemm(false, false, m, na, na, 1.0, U.data(), na, A.G[i][M + sp.Smax].data(), na, 0.0, T.data(), na); gemm(false, true, m, m, na, 1.0, T.data(), na, U.data(), na, 1.0, R.data(), m); }
                std::lock_guard<std::mutex> l(mu); for (auto [f, c] : o.fams) cblas_daxpy(m * m, c, R.data(), 1, &g[P.F[f].off[S]], 1);
                for (const auto& u : o.subs) for (auto [Q, r] : u.at[S]) { int a = P.F[u.fam].sp->mult[Q]; double* z = &g[P.F[u.fam].off[Q]]; for (int i = 0; i < a; ++i) for (int j = 0; j < a; ++j) z[(size_t)i * a + j] += u.c * R[(size_t)(r + i) * m + r + j]; }
                if (o.vec >= 0) vector_blocks(o, S, [&](int r, int q, int a, int b, size_t at, double c) { for (int i = 0; i < a; ++i) for (int j = 0; j < b; ++j) g[at + (size_t)i * b + j] += (r != q ? 2 : 1) * c * R[(size_t)(r + i) * m + q + j]; });
            }
        });
        for (size_t j = 0; j < P.C.size(); ++j) g[P.C[j].off] = A.sc[j];
        return g;
    }
};
