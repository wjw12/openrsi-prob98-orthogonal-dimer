// Problem 98, Phase 50: spectral bundle optimizer for the 7-cluster decomposition at (g, h) = (63/100, 9/100).
// Same clusters and operators as phase49_3d_victory.cpp; --het switches L4_2D to 12 kept states on the two
// central plaquettes. Run from prob98/. phase49_base.hpp is lines 13-1079 of phase49_3d_victory.cpp.
// Build: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK
//        -Wl,-stack_size,0x4000000 p4/phase50.cpp -o p4/phase50
#include "phase49_base.hpp"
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
static int NT = 10;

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

// ---------------------------------------------------------------- sectors
struct Csr { Vi ptr{0}, col; Vd val; };
struct Slice { int M, ne; Vi tab; };
using Slices = std::shared_ptr<std::vector<Slice>>;
struct EffOp { const UVar* uv; FamList fams; std::vector<Vd> D; };
struct Term { int op, prep; Slices sl; };                                   // prep 0: v, 1: plaquette product basis, 2+d: P_T(d) v
struct STerm { FamList pars; int prep; std::shared_ptr<Csr> A; };           // A empty: identity
struct ProdBasis { std::array<Vd, 9> B; std::array<Vi, 9> in, out; std::array<int, 9> nA{}, nB{}; };
struct Sector {
    std::string name; int cl = 0, n = 0, zero = -1; Vd phi;
    std::vector<Term> terms; std::vector<STerm> st;
    const ProdBasis* pb = nullptr; const std::vector<Vi>* pt = nullptr;      // pt[d]: index of the state with dimer d flipped, -1 if triplet
};

struct Engine {
    ParamSet P; std::vector<EffOp> ops; std::vector<Sector> sec;

    void set_params(const Vd& p) {
        pfor((int)ops.size(), [&](int i) {
            EffOp& o = ops[i]; const Space& sp = *o.uv->sp; o.D.assign(2 * sp.Smax + 1, {});
            for (int M = -sp.Smax; M <= sp.Smax; ++M) o.D[M + sp.Smax].assign((size_t)sp.na(M) * sp.na(M), 0.0);
            for (int S = 0; S <= sp.Smax; ++S) {
                int m = sp.mult[S]; if (!m) continue; Vd O((size_t)m * m, 0.0), T;
                for (auto [f, c] : o.fams) cblas_daxpy(m * m, c, &p[P.F[f].off[S]], 1, O.data(), 1);
                for (int M = -S; M <= S; ++M) {
                    int na = sp.na(M); T.resize((size_t)m * na); const Vd& U = o.uv->U[S][M + S];
                    gemm(false, false, m, na, m, 1.0, O.data(), m, U.data(), na, 0.0, T.data(), na);
                    gemm(true, false, na, na, m, 1.0, U.data(), na, T.data(), na, 1.0, o.D[M + sp.Smax].data(), na);
                }
            }
        });
        par = &p;
    }
    const Vd* par = nullptr;

    static void to_prod(const Sector& s, const double* X, double* Y, int b, bool back) {
        const ProdBasis& B = *s.pb; Vd G, T;
        for (int k = 0; k < b; ++k) for (int pc = 0; pc <= 8; ++pc) {
            int nA = B.nA[pc], nB = B.nB[pc]; G.resize(nA * nB); T.resize(nA * nB);
            const Vi &in = back ? B.out[pc] : B.in[pc], &out = back ? B.in[pc] : B.out[pc];
            for (int i = 0; i < nA * nB; ++i) G[i] = X[(size_t)in[i] * b + k];
            gemm(back, false, nA, nB, nA, 1.0, B.B[pc].data(), nA, G.data(), nB, 0.0, T.data(), nB);
            gemm(false, !back, nA, nB, nB, 1.0, T.data(), nB, B.B[8 - pc].data(), nB, 0.0, G.data(), nB);
            for (int i = 0; i < nA * nB; ++i) Y[(size_t)out[i] * b + k] = G[i];
        }
    }
    static void proj_t(const Sector& s, int d, const double* X, double* Y, int b) {
        const Vi& f = (*s.pt)[d];
        for (int i = 0; i < s.n; ++i) for (int k = 0; k < b; ++k)
            Y[(size_t)i * b + k] = f[i] < 0 ? X[(size_t)i * b + k] : 0.5 * (X[(size_t)i * b + k] + X[(size_t)f[i] * b + k]);
    }

    // Y = H X for b vectors, X and Y stored n x b.
    void apply(const Sector& s, const double* X, double* Y, int b) const {
        size_t nb = (size_t)s.n * b; std::fill_n(Y, nb, 0.0);
        Vd XC, YC, XT, G, R; int cur = -1;
        if (s.pb) { XC.resize(nb); YC.assign(nb, 0.0); to_prod(s, X, XC.data(), b, false); }
        auto src = [&](int prep) -> const double* {
            if (prep == 0) return X;
            if (prep == 1) return XC.data();
            if (cur != prep) { XT.resize(nb); proj_t(s, prep - 2, X, XT.data(), b); cur = prep; }
            return XT.data();
        };
        for (const auto& t : s.terms) {
            const EffOp& o = ops[t.op]; const Space& sp = *o.uv->sp; const double* x = src(t.prep); double* y = t.prep == 1 ? YC.data() : Y;
            for (const auto& sl : *t.sl) {
                int na = sp.na(sl.M); size_t nt = (size_t)na * sl.ne; G.resize(nt * b); R.resize(nt * b);
                if (b == 1) for (size_t i = 0; i < nt; ++i) G[i] = x[sl.tab[i]];
                else for (size_t i = 0; i < nt; ++i) std::copy_n(x + (size_t)sl.tab[i] * b, b, &G[i * b]);
                gemm(false, false, na, sl.ne * b, na, 1.0, o.D[sl.M + sp.Smax].data(), na, G.data(), sl.ne * b, 0.0, R.data(), sl.ne * b);
                if (b == 1) for (size_t i = 0; i < nt; ++i) y[sl.tab[i]] += R[i];
                else for (size_t i = 0; i < nt; ++i) { double* yy = y + (size_t)sl.tab[i] * b; for (int k = 0; k < b; ++k) yy[k] += R[i * b + k]; }
            }
        }
        for (const auto& t : s.st) {
            double c = 0; for (auto [j, a] : t.pars) c += a * (*par)[P.C[j].off];
            if (c == 0) continue;
            const double* x = src(t.prep); double* y = t.prep == 1 ? YC.data() : Y;
            if (!t.A) { cblas_daxpy((int)nb, c, x, 1, y, 1); continue; }
            add_csr(*t.A, c, x, y, s.n, b);
        }
        if (s.pb) { Vd Z(nb); to_prod(s, YC.data(), Z.data(), b, true); cblas_daxpy((int)nb, 1.0, Z.data(), 1, Y, 1); }
    }
    static void add_csr(const Csr& A, double c, const double* x, double* y, int n, int b) {
        for (int i = 0; i < n; ++i) for (int q = A.ptr[i]; q < A.ptr[i + 1]; ++q) {
            double a = c * A.val[q]; const double* xx = x + (size_t)A.col[q] * b; double* yy = y + (size_t)i * b;
            for (int k = 0; k < b; ++k) yy[k] += a * xx[k];
        }
    }
};

// ---------------------------------------------------------------- Rayleigh-Ritz over a stored subspace plus a Krylov space
struct RR { int n = 0, k = 0, r0 = 0; bool dense = false; Vd S, H, ev, Z; };   // rows of S: basis; rows of Z: Ritz vectors in that basis

static void transpose(int m, int n, const double* A, double* B) { vDSP_mtransD(A, 1, B, 1, n, m); }

static RR rayleigh_ritz(const Engine& E, const Sector& s, const Vd& V, int depth, int krylov, int bk, uint64_t seed) {
    RR R; R.n = s.n; int n = s.n; R.r0 = (int)(V.size() / n);
    if (n <= 400) {
        R.dense = true; R.k = n; Vd I((size_t)n * n, 0.0); for (int i = 0; i < n; ++i) I[(size_t)i * n + i] = 1.0;
        R.H.resize((size_t)n * n); E.apply(s, I.data(), R.H.data(), n);
        for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) R.H[(size_t)i * n + j] = R.H[(size_t)j * n + i] = 0.5 * (R.H[(size_t)i * n + j] + R.H[(size_t)j * n + i]);
        R.Z = R.H; eigh(n, R.Z, R.ev); return R;
    }
    int kmax = R.r0 * (depth + 1) + (krylov + 1) * bk; Vd& S = R.S; S.reserve((size_t)kmax * n); S = V; int k = R.r0;
    Vd H((size_t)kmax * kmax, 0.0);
    auto rem_vac = [&](double* w) {
        if (s.zero >= 0) w[s.zero] = 0.0;
        if (!s.phi.empty()) cblas_daxpy(n, -dot(n, w, s.phi.data()), s.phi.data(), 1, w, 1);
    };
    // W: b rows. Fills H for rows [i0, i0+b) and leaves in W the part orthogonal to the basis.
    auto apply_rows = [&](int i0, int b, Vd& W) {
        W.resize((size_t)b * n); int parts = n > 40000 && NT >= 6 ? std::min(b, 3) : 1;
        pfor(parts, [&](int t) {
            int j0 = b * t / parts, c = b * (t + 1) / parts - j0;
            if (c == 1) { E.apply(s, &S[(size_t)(i0 + j0) * n], &W[(size_t)j0 * n], 1); return; }
            Vd X((size_t)n * c), Y((size_t)n * c); transpose(c, n, &S[(size_t)(i0 + j0) * n], X.data()); E.apply(s, X.data(), Y.data(), c); transpose(n, c, Y.data(), &W[(size_t)j0 * n]);
        });
        for (int j = 0; j < b; ++j) rem_vac(&W[(size_t)j * n]);
        Vd c((size_t)b * k);
        for (int rep = 0; rep < 2; ++rep) {
            gemm(false, true, b, k, n, 1.0, W.data(), n, S.data(), n, 0.0, c.data(), k);
            if (rep == 0) for (int j = 0; j < b; ++j) for (int i = 0; i < k; ++i) H[(size_t)(i0 + j) * kmax + i] = H[(size_t)i * kmax + i0 + j] = c[(size_t)j * k + i];
            gemm(false, false, b, n, k, -1.0, c.data(), k, S.data(), n, 1.0, W.data(), n);
        }
    };
    auto append = [&](Vd& W, int b) {
        for (int rep = 0; rep < 2; ++rep) {
            if (b == 0) return 0;
            Vd G((size_t)b * b), w; gemm(false, true, b, b, n, 1.0, W.data(), n, W.data(), n, 0.0, G.data(), b); eigh(b, G, w);
            int j0 = 0; while (j0 < b && w[j0] < 1e-9 * w[b - 1] + 1e-22) ++j0;
            for (int j = j0; j < b; ++j) cblas_dscal(b, 1.0 / std::sqrt(w[j]), &G[(size_t)j * b], 1);
            Vd Q((size_t)(b - j0) * n); gemm(false, false, b - j0, n, b, 1.0, &G[(size_t)j0 * b], b, W.data(), n, 0.0, Q.data(), n);
            Vd c((size_t)(b - j0) * k); gemm(false, true, b - j0, k, n, 1.0, Q.data(), n, S.data(), n, 0.0, c.data(), k);
            gemm(false, false, b - j0, n, k, -1.0, c.data(), k, S.data(), n, 1.0, Q.data(), n);
            W = std::move(Q); b -= j0;
        }
        S.insert(S.end(), W.begin(), W.end()); k += b; return b;
    };
    Vd W; std::mt19937_64 rng(seed); std::normal_distribution<double> nd; int i0 = 0, b = k;
    for (int dl = 0; dl < depth && b > 0; ++dl) { apply_rows(i0, b, W); i0 = k; b = append(W, b); }
    if (b > 0) { // continue from the residuals of the lowest Ritz vectors
        apply_rows(i0, b, W);
        Vd A((size_t)k * k), w; for (int i = 0; i < k; ++i) std::copy_n(&H[(size_t)i * kmax], k, &A[(size_t)i * k]); eigh(k, A, w);
        int nb = std::min(bk, k); Vd C((size_t)nb * b), Q((size_t)nb * n); for (int i = 0; i < nb; ++i) std::copy_n(&A[(size_t)i * k + i0], b, &C[(size_t)i * b]);
        gemm(false, false, nb, n, b, 1.0, C.data(), b, W.data(), n, 0.0, Q.data(), n); W = std::move(Q); b = nb;
    }
    if (krylov > 0 && b < bk) { Vd Q((size_t)(bk - b) * n); for (double& x : Q) x = 1e-6 * nd(rng); for (int i = 0; i < bk - b; ++i) rem_vac(&Q[(size_t)i * n]); W.resize((size_t)b * n); W.insert(W.end(), Q.begin(), Q.end()); b = bk; }
    for (int it = 0; it < krylov && b > 0 && k < n - bk; ++it) {
        for (int i = 0; i < b; ++i) { double t = std::sqrt(dot(n, &W[(size_t)i * n], &W[(size_t)i * n])); if (t > 0) cblas_dscal(n, 1 / t, &W[(size_t)i * n], 1); }
        i0 = k; b = append(W, b); if (b > 0) apply_rows(i0, b, W);
    }
    R.k = k; R.H.resize((size_t)k * k);
    for (int i = 0; i < k; ++i) for (int j = 0; j < k; ++j) R.H[(size_t)i * k + j] = 0.5 * (H[(size_t)i * kmax + j] + H[(size_t)j * kmax + i]);
    R.Z = R.H; eigh(k, R.Z, R.ev);
    return R;
}

// ---------------------------------------------------------------- reduced model: V^T H(p) V as a linear function of p
// Contribution sum_k X(a,k,i) O(a,b) X(b,k,j) of one operator block. If "dense" is set the coefficient of every pair
// (O(a,b), M(i,j)), a <= b, i <= j, is stored in C instead of X, which is far cheaper when mult^2 < mult * K.
struct XEnt {
    const FamList* fams; int S, mult, K; Vf X; Vd M; Vf G; bool dense = false; Vi ab; Vf C;
    void fwd(const Vf& O, int r) { // M = A(O)
        thread_local Vf Z, T; M.resize(r * r);
        if (dense) {
            int np = (int)ab.size(), D = r * (r + 1) / 2; Z.resize(np); T.resize(D); for (int q = 0; q < np; ++q) Z[q] = O[ab[q]];
            cblas_sgemv(CblasRowMajor, CblasNoTrans, D, np, 1.0f, C.data(), np, Z.data(), 1, 0.0f, T.data(), 1);
            for (int j = 0, q = 0; j < r; ++j) for (int i = 0; i <= j; ++i, ++q) M[i * r + j] = M[j * r + i] = T[q];
        } else {
            Z.resize((size_t)mult * K * r); T.resize(r * r);
            gemm(false, false, mult, K * r, mult, 1.0f, O.data(), mult, X.data(), K * r, 0.0f, Z.data(), K * r);
            gemm(true, false, r, r, mult * K, 1.0f, X.data(), r, Z.data(), r, 0.0f, T.data(), r); for (int q = 0; q < r * r; ++q) M[q] = T[q];
        }
    }
    void adj(const Vf& W, int r) { // G = A^T(W)
        thread_local Vf Z, T; G.assign((size_t)mult * mult, 0.0f);
        if (dense) {
            int np = (int)ab.size(), D = r * (r + 1) / 2; Z.resize(np); T.resize(D);
            for (int j = 0, q = 0; j < r; ++j) for (int i = 0; i <= j; ++i, ++q) T[q] = i == j ? W[i * r + i] : W[i * r + j] + W[j * r + i];
            cblas_sgemv(CblasRowMajor, CblasTrans, D, np, 1.0f, C.data(), np, T.data(), 1, 0.0f, Z.data(), 1);
            for (int q = 0; q < np; ++q) { int a = ab[q] / mult, b = ab[q] % mult; G[ab[q]] = G[(size_t)b * mult + a] = a == b ? Z[q] : 0.5f * Z[q]; }
        } else {
            Z.resize((size_t)mult * K * r);
            gemm(false, false, mult * K, r, r, 1.0f, X.data(), r, W.data(), r, 0.0f, Z.data(), r);
            gemm(false, true, mult, mult, K * r, 1.0f, Z.data(), K * r, X.data(), K * r, 0.0f, G.data(), mult);
        }
    }
    double cost(int r) const { return dense ? 4.0 * C.size() : double(mult) * K * r * (mult + r); }
    size_t size() const { return X.size() + C.size(); }
    void choose(const ParamSet& P, int r) {
        const Fam& f0 = P.F[(*fams)[0].first]; bool par = true; for (auto [f, c] : *fams) par &= !P.F[f].parity.empty();
        for (int a = 0; a < mult; ++a) for (int b = a; b < mult; ++b) if (!par || f0.parity[S][a] == f0.parity[S][b]) ab.push_back(a * mult + b);
        size_t D = (size_t)r * (r + 1) / 2, np = ab.size(); if (4.0 * D * np > cost(r) || D * np > 100000000) return;
        Vf Y((size_t)r * mult * K), T; for (int a = 0; a < mult; ++a) for (int k = 0; k < K; ++k) for (int i = 0; i < r; ++i) Y[((size_t)i * mult + a) * K + k] = X[((size_t)a * K + k) * r + i];
        C.resize(D * np); size_t q = 0;
        for (int j = 0; j < r; ++j) {
            T.resize((size_t)(j + 1) * mult * mult); gemm(false, true, (j + 1) * mult, mult, K, 1.0f, Y.data(), K, &Y[(size_t)j * mult * K], K, 0.0f, T.data(), mult);
            for (int i = 0; i <= j; ++i) { const float* t = &T[(size_t)i * mult * mult]; for (size_t p = 0; p < np; ++p, ++q) { int a = ab[p] / mult, b = ab[p] % mult; C[q] = a == b ? t[a * mult + a] : t[a * mult + b] + t[b * mult + a]; } }
        }
        dense = true; Vf().swap(X);
    }
};
struct Red {
    int sec = -1, r = 0; Vd V, Theta, W; std::vector<XEnt> ents;
    std::vector<std::pair<const FamList*, Vd>> scal;
};

static void build_red(const Engine& E, Red& R) {
    const Sector& s = E.sec[R.sec]; int n = s.n, r = R.r; size_t nr = (size_t)n * r;
    Vd X(nr), XC, XT; transpose(r, n, R.V.data(), X.data());
    if (s.pb) { XC.resize(nr); Engine::to_prod(s, X.data(), XC.data(), r, false); }
    std::map<std::pair<const Space*, FamList>, std::vector<int>> idx; std::vector<int> fill;
    R.ents.clear(); R.scal.clear();
    for (const auto& t : s.terms) {
        const EffOp& o = E.ops[t.op]; const Space& sp = *o.uv->sp; auto& id = idx[{&sp, o.fams}];
        if (id.empty()) for (int S = 0; S <= sp.Smax; ++S) { id.push_back((int)R.ents.size()); XEnt e; e.fams = &o.fams; e.S = S; e.mult = sp.mult[S]; e.K = 0; R.ents.push_back(std::move(e)); }
        for (const auto& sl : *t.sl) for (int S = std::abs(sl.M); S <= sp.Smax; ++S) R.ents[id[S]].K += sl.ne;
    }
    for (auto& e : R.ents) e.X.resize((size_t)e.mult * e.K * r);
    fill.assign(R.ents.size(), 0); int cur = -1; Vf G;
    for (const auto& t : s.terms) {
        const EffOp& o = E.ops[t.op]; const Space& sp = *o.uv->sp; auto& id = idx[{&sp, o.fams}]; const double* x = t.prep == 1 ? XC.data() : X.data();
        if (t.prep >= 2) { if (cur != t.prep) { XT.resize(nr); Engine::proj_t(s, t.prep - 2, X.data(), XT.data(), r); cur = t.prep; } x = XT.data(); }
        for (const auto& sl : *t.sl) {
            int na = sp.na(sl.M); size_t nt = (size_t)na * sl.ne; G.resize(nt * r);
            for (size_t i = 0; i < nt; ++i) { const double* xx = x + (size_t)sl.tab[i] * r; float* g = &G[i * r]; for (int k = 0; k < r; ++k) g[k] = (float)xx[k]; }
            for (int S = std::abs(sl.M); S <= sp.Smax; ++S) {
                XEnt& e = R.ents[id[S]];
                gemm(false, false, e.mult, sl.ne * r, na, 1.0f, o.uv->Uf[S][sl.M + S].data(), na, G.data(), sl.ne * r, 0.0f, e.X.data() + (size_t)fill[id[S]] * r, e.K * r);
                fill[id[S]] += sl.ne;
            }
        }
    }
    std::erase_if(R.ents, [](const XEnt& e) { return e.mult == 0 || e.K == 0; });
    // Only sum_k X(a,k,i) X(b,k,j) enters, so K can be reduced to the rank of that Gram matrix.
    for (auto& e : R.ents) {
        e.choose(E.P, r); int q = e.mult * r; if (e.dense || e.K < 1.3 * q || q > 1200) continue;
        Vd Y((size_t)q * e.K), C((size_t)q * q), w; for (int a = 0; a < e.mult; ++a) for (int k = 0; k < e.K; ++k) for (int i = 0; i < r; ++i) Y[(size_t)(a * r + i) * e.K + k] = e.X[((size_t)a * e.K + k) * r + i];
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans, q, e.K, 1.0, Y.data(), e.K, 0.0, C.data(), q);
        for (int i = 0; i < q; ++i) for (int j = 0; j < i; ++j) C[(size_t)i * q + j] = C[(size_t)j * q + i];
        eigh(q, C, w); int k0 = 0; while (k0 < q && w[k0] < 1e-13 * w[q - 1]) ++k0;
        e.K = q - k0; e.X.assign((size_t)q * e.K, 0.0f);
        for (int k = 0; k < e.K; ++k) { double c = std::sqrt(w[k + k0]); for (int a = 0; a < e.mult; ++a) for (int i = 0; i < r; ++i) e.X[((size_t)a * e.K + k) * r + i] = (float)(c * C[(size_t)(k + k0) * q + a * r + i]); }
        e.X.shrink_to_fit();
    }
    for (const auto& t : s.st) {
        Vd A((size_t)r * r, 0.0); const double* x = t.prep == 1 ? XC.data() : X.data();
        if (!t.A) for (int i = 0; i < r; ++i) A[i * r + i] = 1.0;
        else { Vd Y(nr, 0.0); Engine::add_csr(*t.A, 1.0, x, Y.data(), n, r); gemm(true, false, r, r, n, 1.0, x, r, Y.data(), r, 0.0, A.data(), r); }
        R.scal.emplace_back(&t.pars, std::move(A));
    }
}

struct Model {
    const ParamSet& P; std::vector<Red>& R; std::vector<char> on; // on: sectors currently taken into account
    std::vector<std::pair<int, int>> jobs; std::vector<std::vector<std::tuple<int, int, double>>> gather; std::vector<std::pair<int, int>> fs;
    Model(const ParamSet& P_, std::vector<Red>& R_) : P(P_), R(R_), on(R_.size(), 1) {
        std::map<std::pair<int, int>, int> at;
        for (int i = 0; i < (int)R.size(); ++i) for (int j = 0; j < (int)R[i].ents.size(); ++j) {
            jobs.emplace_back(i, j);
            for (auto [f, c] : *R[i].ents[j].fams) {
                std::pair<int, int> key{f, R[i].ents[j].S};
                if (!at.count(key)) { at[key] = (int)fs.size(); fs.push_back(key); gather.emplace_back(); }
                gather[at[key]].emplace_back(i, j, c);
            }
        }
        std::sort(jobs.begin(), jobs.end(), [&](auto a, auto b) { return R[a.first].ents[a.second].cost(R[a.first].r) > R[b.first].ents[b.second].cost(R[b.first].r); });
    }
    std::vector<Vd> forward(const Vd& dp) {
        pfor((int)jobs.size(), [&](int q) {
            if (!on[jobs[q].first]) return;
            Red& rd = R[jobs[q].first]; XEnt& e = rd.ents[jobs[q].second]; size_t m2 = (size_t)e.mult * e.mult;
            thread_local Vf O; O.assign(m2, 0.0f); for (auto [f, c] : *e.fams) { const double* x = &dp[P.F[f].off[e.S]]; for (size_t i = 0; i < m2; ++i) O[i] += (float)(c * x[i]); }
            e.fwd(O, rd.r);
        });
        std::vector<Vd> out(R.size());
        for (size_t i = 0; i < R.size(); ++i) {
            if (!on[i]) continue;
            int r = R[i].r; Vd& M = out[i]; M.assign(r * r, 0.0);
            for (const auto& e : R[i].ents) cblas_daxpy(r * r, 1.0, e.M.data(), 1, M.data(), 1);
            for (const auto& [fl, A] : R[i].scal) { double c = 0; for (auto [j, a] : *fl) c += a * dp[P.C[j].off]; cblas_daxpy(r * r, c, A.data(), 1, M.data(), 1); }
            for (int a = 0; a < r; ++a) for (int b = a + 1; b < r; ++b) M[a * r + b] = M[b * r + a] = 0.5 * (M[a * r + b] + M[b * r + a]);
        }
        return out;
    }
    Vd adjoint(const std::vector<Vd>& W) {
        pfor((int)jobs.size(), [&](int q) {
            int i = jobs[q].first; if (!on[i]) return;
            thread_local Vf w; w.assign(W[i].begin(), W[i].end()); R[i].ents[jobs[q].second].adj(w, R[i].r);
        });
        Vd g(P.N, 0.0);
        pfor((int)fs.size(), [&](int q) {
            auto [f, S] = fs[q]; size_t m2 = (size_t)P.F[f].sp->mult[S] * P.F[f].sp->mult[S]; double* d = &g[P.F[f].off[S]];
            for (auto [i, j, c] : gather[q]) if (on[i]) { const float* G = R[i].ents[j].G.data(); for (size_t k = 0; k < m2; ++k) d[k] += c * G[k]; }
        });
        for (size_t i = 0; i < R.size(); ++i) if (on[i]) for (const auto& [fl, A] : R[i].scal) {
            double t = dot(A.size(), A.data(), W[i].data()); for (auto [j, a] : *fl) g[P.C[j].off] += a * t;
        }
        P.project(g); return g;
    }
};

struct Agg { double e; Vd g; };          // linear upper bound e + <g, dp> on the objective, dp measured from the centre

struct InnerResult { Vd dp; double model, dual, step2; int iters; std::vector<Vd> W; Vd a; Vd g; double e; };

// max_dp min_s lambda_min(Theta_s + A_s(dp)) - mu/2 |dp|^2. The minimum is replaced by -t log tr exp(-./t), with t lowered in
// stages, and maximized by L-BFGS. The Gibbs weights W give a valid upper bound <W, Theta> + |A^T W|^2 / (2 mu).
static InnerResult solve_inner(Model& M, const std::vector<Agg>& agg, double mu, double f_c, int max_it, double rel_gap, double tmin, const Vd* start, bool verbose) {
    const ParamSet& P = M.P; auto& R = M.R; size_t N = P.N; int nr = (int)R.size(), na = (int)agg.size();
    Vd sq(N); for (size_t i = 0; i < N; ++i) sq[i] = std::sqrt(P.imet[i]);
    double tm[4] = {}; auto large = [&](int i) { return R[i].V.size() > (size_t)400 * R[i].r; };
    struct Eval { double fmin, F; std::vector<Vd> W; Vd a; };
    auto lowest = [&](const std::vector<Vd>& D, double tau) { Vd lo(nr, 1e300); pfor(nr, [&](int i) { if (!M.on[i]) return; Vd A = R[i].Theta, e; if (!D.empty()) cblas_daxpy((int)A.size(), tau, D[i].data(), 1, A.data(), 1); eigh(R[i].r, A, e); lo[i] = e[0]; }); return lo; };
    // Smoothed minimum of Theta + G + tau D and, if wanted, the Gibbs weights.
    auto gibbs = [&](const std::vector<Vd>& G, const std::vector<Vd>& D, const Vd& ga, const Vd& da, double tau, double t, bool want) {
        double c0 = now(); std::vector<Vd> Q(nr), e(nr); pfor(nr, [&](int i) { if (!M.on[i]) return; Q[i] = R[i].Theta; cblas_daxpy((int)Q[i].size(), 1.0, G[i].data(), 1, Q[i].data(), 1); if (tau) cblas_daxpy((int)Q[i].size(), tau, D[i].data(), 1, Q[i].data(), 1); eigh(R[i].r, Q[i], e[i]); });
        Eval o; o.fmin = 1e300; for (auto& v : e) if (!v.empty()) o.fmin = std::min(o.fmin, v[0]); Vd ea(na); for (int j = 0; j < na; ++j) { ea[j] = agg[j].e + ga[j] + (tau ? tau * da[j] : 0.0); o.fmin = std::min(o.fmin, ea[j]); }
        double Z = 0; for (auto& v : e) for (double x : v) Z += std::exp(-(x - o.fmin) / t); for (double x : ea) Z += std::exp(-(x - o.fmin) / t); o.F = o.fmin - t * std::log(Z);
        if (want) {
            o.a.resize(na); for (int j = 0; j < na; ++j) o.a[j] = std::exp(-(ea[j] - o.fmin) / t) / Z; o.W.resize(nr);
            pfor(nr, [&](int i) { if (!M.on[i]) return; int r = R[i].r; Vd T = Q[i]; for (int k = 0; k < r; ++k) cblas_dscal(r, std::exp(-(e[i][k] - o.fmin) / t) / Z, &T[k * r], 1); o.W[i].resize(r * r); gemm(true, false, r, r, r, 1.0, Q[i].data(), r, T.data(), r, 0.0, o.W[i].data(), r); });
        }
        tm[2] += now() - c0; return o;
    };
    auto fwd = [&](const Vd& y) { double c0 = now(); Vd dp(N); for (size_t i = 0; i < N; ++i) dp[i] = sq[i] * y[i]; auto D = M.forward(dp); Vd da(na); for (int j = 0; j < na; ++j) da[j] = dot(N, agg[j].g.data(), dp.data()); tm[1] += now() - c0; return std::make_pair(std::move(D), da); };
    auto adj = [&](const Eval& o) { double c0 = now(); for (int i = 0; i < nr; ++i) if (M.on[i] && o.W[i].empty()) assert(false); Vd g = M.adjoint(o.W); for (int j = 0; j < na; ++j) cblas_daxpy((int)N, o.a[j], agg[j].g.data(), 1, g.data(), 1); tm[0] += now() - c0; return g; };

    std::fill(M.on.begin(), M.on.end(), 1); Vd th = lowest({}, 0), srt = th; std::sort(srt.begin(), srt.end()); double cut = std::max(srt[std::min(nr - 1, 100)], srt[0] + 3e-5);
    for (int i = 0; i < nr; ++i) M.on[i] = large(i) || !R[i].W.empty() || th[i] <= cut;
    InnerResult best; best.model = f_c; best.dp.assign(N, 0.0); best.step2 = 0; best.dual = 1e300; best.iters = 0; double bestobj = f_c;
    Vd y(N, 0.0), gy(N), g; if (start) for (size_t i = 0; i < N; ++i) if (sq[i] > 0) y[i] = (*start)[i] / sq[i];
    auto [G, ga] = fwd(y); std::vector<Vd> none;
    const Vd stage = {10 * tmin, 3 * tmin, tmin}; const double part[3] = {0.25, 0.3, 0.45}; Eval cur; // a warm start skips the first stage
    for (int k = start ? 1 : 0; k < 3; ++k) {
        double t = stage[k]; std::vector<std::pair<Vd, Vd>> mem; Vd rho; cur = gibbs(G, none, ga, ga, 0, t, true);
        auto grad = [&] { g = adj(cur); for (size_t i = 0; i < N; ++i) gy[i] = sq[i] * g[i] - mu * y[i]; double e = 0, q = 0; for (int i = 0; i < nr; ++i) if (M.on[i]) e += dot(cur.W[i].size(), cur.W[i].data(), R[i].Theta.data()); for (int j = 0; j < na; ++j) e += cur.a[j] * agg[j].e; for (size_t i = 0; i < N; ++i) q += g[i] * g[i] * P.imet[i]; if (e + q / (2 * mu) < best.dual) { best.dual = e + q / (2 * mu); best.W = cur.W; best.a = cur.a; best.g = g; best.e = e; } };
        grad(); double obj = cur.F - 0.5 * mu * dot(N, y.data(), y.data()); int nit = std::max(1, (int)(part[k] * max_it));
        for (int it = 1; it <= nit; ++it) {
            Vd d = gy, al(mem.size()); // two-loop recursion
            for (int q = (int)mem.size() - 1; q >= 0; --q) { al[q] = dot(N, mem[q].first.data(), d.data()) / rho[q]; cblas_daxpy((int)N, -al[q], mem[q].second.data(), 1, d.data(), 1); }
            double h = mem.empty() ? 1.0 / mu : rho.back() / dot(N, mem.back().second.data(), mem.back().second.data()); cblas_dscal((int)N, h, d.data(), 1);
            for (size_t q = 0; q < mem.size(); ++q) { double b = dot(N, mem[q].second.data(), d.data()) / rho[q]; cblas_daxpy((int)N, al[q] - b, mem[q].first.data(), 1, d.data(), 1); }
            double sl = dot(N, d.data(), gy.data()); if (sl <= 0) { mem.clear(); rho.clear(); d = gy; cblas_dscal((int)N, 1 / mu, d.data(), 1); sl = dot(N, d.data(), gy.data()); }
            auto [D, da] = fwd(d); double yy = dot(N, y.data(), y.data()), yd = dot(N, y.data(), d.data()), dd = dot(N, d.data(), d.data()), tau = 1; Eval nx; double no = 0; bool ok = false;
            for (int ls = 0; ls < 12; ++ls) { nx = gibbs(G, D, ga, da, tau, t, true); no = nx.F - 0.5 * mu * (yy + 2 * tau * yd + tau * tau * dd); if (no >= obj + 1e-4 * tau * sl) { ok = true; break; } double c = 2 * (obj + tau * sl - no); tau = std::clamp(tau * tau * sl / c, 0.1 * tau, 0.6 * tau); }
            if (!ok) break;
            for (int i = 0; i < nr; ++i) if (M.on[i]) cblas_daxpy((int)G[i].size(), tau, D[i].data(), 1, G[i].data(), 1); for (int j = 0; j < na; ++j) ga[j] += tau * da[j];
            Vd ys = d; cblas_dscal((int)N, tau, ys.data(), 1); cblas_daxpy((int)N, 1.0, ys.data(), 1, y.data(), 1); Vd g0 = gy; double gain = no - obj; obj = no; cur = std::move(nx); grad(); ++best.iters;
            Vd yd2 = g0; cblas_daxpy((int)N, -1.0, gy.data(), 1, yd2.data(), 1); double r = dot(N, ys.data(), yd2.data()); if (r > 1e-30) { mem.emplace_back(std::move(ys), std::move(yd2)); rho.push_back(r); if (mem.size() > 12) { mem.erase(mem.begin()); rho.erase(rho.begin()); } }
            double real = cur.fmin - 0.5 * mu * dot(N, y.data(), y.data()); bool last = it == nit || gain < 1e-3 * t || (k == 2 && best.dual - real < rel_gap * std::max(best.dual - f_c, 1e-7));
            if (it % 20 == 0 || last) { // include sectors outside the working set
                double c0 = now(); auto keep = M.on; std::fill(M.on.begin(), M.on.end(), 1); Vd dp(N); for (size_t i = 0; i < N; ++i) dp[i] = sq[i] * y[i]; auto A = M.forward(dp); Vd lo = lowest(A, 1.0); double all = cur.fmin; std::vector<std::pair<double, int>> v; for (int i = 0; i < nr; ++i) { all = std::min(all, lo[i]); if (!keep[i] && lo[i] < cur.fmin + 2 * t) v.emplace_back(lo[i], i); }
                M.on = keep; double ob = all - 0.5 * mu * dot(N, y.data(), y.data()); if (ob > bestobj) { bestobj = ob; best.model = all; best.dp = dp; best.step2 = dot(N, y.data(), y.data()); } tm[3] += now() - c0;
                std::sort(v.begin(), v.end()); if (v.size() > 200) v.resize(200);
                if (verbose) printf("      t %.0e step %3d  primal %+.6e (best %+.6e)  dual %+.6e  sectors +%zu\n", t, it, ob, bestobj, best.dual, v.size());
                if (!v.empty()) { for (auto [x, i] : v) { M.on[i] = 1; G[i] = A[i]; } mem.clear(); rho.clear(); cur = gibbs(G, none, ga, ga, 0, t, true); grad(); obj = cur.F - 0.5 * mu * dot(N, y.data(), y.data()); if (it < nit) last = false; }
            }
            if (last) break;
        }
    }
    if (verbose) printf("      %d steps: adjoint %.1f s, forward %.1f, eigenproblems %.1f, full checks %.1f\n", best.iters, tm[0], tm[1], tm[2], tm[3]);
    std::fill(M.on.begin(), M.on.end(), 1); for (int i = 0; i < nr; ++i) if ((int)best.W[i].size() != R[i].r * R[i].r) best.W[i].assign(R[i].r * R[i].r, 0.0);
    return best;
}

#include "phase50_clusters.hpp"
#include "phase50_main.hpp"
