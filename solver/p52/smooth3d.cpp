// Minimise phi(p) = 1/2 sum_c v_c sum_sectors ||negative part of (H_c(p) - shift)||_F^2 for the seven 3D clusters with L-BFGS.
// Clusters, operator families and sectors are those of phase50 (copies in d3/). Couplings t * (g, h) are set at run time. Run from prob98/.
#define main phase50_main
#include "d3/phase50.cpp"
#undef main
using vd = Vd; using vf = Vf;
static void gm(bool ta, bool tb, int m, int n, int k, double al, const double* A, int lda, const double* B, int ldb, double be, double* C, int ldc) { gemm(ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc); }
static void gm(bool ta, bool tb, int m, int n, int k, double al, const float* A, int lda, const float* B, int ldb, double be, float* C, int ldc) { gemm(ta, tb, m, n, k, (float)al, A, lda, B, ldb, (float)be, C, ldc); }
static vd syev(int n, vd& A) { vd w; eigh(n, A, w); return w; }
#include "eig.hpp"
static const double VC[7] = {1, 1, 0.5, 0.25, 0.5, 0.5, 0.25}; // clusters per plaquette site: L1 L2V L2H L32D L33D L42D L43D

template <class F> static void pfor_idle(int n, F&& f) { idle_threads = 0; std::atomic<int> next{0}; auto work = [&] { for (int i; (i = next++) < n;) f(i); ++idle_threads; }; std::vector<std::thread> ts; for (int t = 1; t < NT; ++t) ts.emplace_back(work); work(); for (auto& t : ts) t.join(); }
struct Smooth {
    Setup& s; Engine& E; std::vector<EigState> st; std::vector<std::mt19937_64> rng; EigOpt eo; double t = 1, g0, h0; vd HP, HB; // on-site and bond part of the frozen L1 term
    std::vector<std::vector<vf>> Df; std::array<vf, 9> Bf; vd vals; std::vector<int> age; double gt = 0, tev = 0, gap = 0; std::array<double, 7> phic{}, lamc{}; std::array<int, 7> neg{}; int evals = 0, skipped = 0;
    Smooth(Setup& S, double g, double h) : s(S), E(S.E), st(S.E.sec.size()), g0(g), h0(h), age(S.E.sec.size(), 1000) {
        for (size_t i = 0; i < st.size(); ++i) rng.emplace_back(100 + i); const Fam& f = E.P.F[s.H8]; HP.assign(E.P.N, 0.0); HB = HP; Mat256 m = mat256_sdot(0, 1);
        auto on = [&](int i, int j) { return 0.25 * (m[i][j] + (i == j ? 0.75 : 0.0)); }; contract(f, on, HP); contract(f, [&](int i, int j) { return (s.h8full[i * 256 + j] - on(i, j)) / G_J; }, HB);
        for (int a = 0; a < 9; ++a) Bf[a].assign(s.prod.B[a].begin(), s.prod.B[a].end()); }
    vd full(const vd& p) const { vd q = p; const Fam& f = E.P.F[s.H8]; for (size_t i = f.off[0]; i < f.off[0] + HP.size() && i < q.size(); ++i) if (HP[i] != 0 || HB[i] != 0) q[i] = HP[i] + t * g0 * HB[i]; q[E.P.C[s.one].off] = t * h0; return q; }
    template <class T> const std::vector<T>& D(int o, int M) const { if constexpr (sizeof(T) == 4) return Df[o][M]; else return E.ops[o].D[M]; }
    template <class T> void to_prod(const Sector& q, const T* X, T* Y, int b, bool back) const {
        const ProdBasis& B = *q.pb; std::vector<T> G, U; for (int a = 0; a < 9; ++a) { int nA = B.nA[a], nB = B.nB[a]; size_t z = (size_t)nA * nB * b; G.resize(z); U.resize(z); const Vi &in = back ? B.out[a] : B.in[a], &out = back ? B.in[a] : B.out[a];
            const T *L, *R; if constexpr (sizeof(T) == 4) { L = Bf[a].data(); R = Bf[8 - a].data(); } else { L = B.B[a].data(); R = B.B[8 - a].data(); }
            for (int i = 0; i < nA * nB; ++i) std::copy_n(X + (size_t)in[i] * b, b, &G[(size_t)i * b]); gm(back, false, nA, nB * b, nA, 1.0, L, nA, G.data(), nB * b, 0.0, U.data(), nB * b); for (int i = 0; i < nA; ++i) gm(back, false, nB, b, nB, 1.0, R, nB, &U[(size_t)i * nB * b], b, 0.0, &G[(size_t)i * nB * b], b);
            for (int i = 0; i < nA * nB; ++i) std::copy_n(&G[(size_t)i * b], b, Y + (size_t)out[i] * b); } }
    template <class T> static void proj_t(const Sector& q, int d, const T* X, T* Y, int b) { const Vi& f = (*q.pt)[d]; for (int i = 0; i < q.n; ++i) for (int k = 0; k < b; ++k) Y[(size_t)i * b + k] = f[i] < 0 ? X[(size_t)i * b + k] : (T)0.5 * (X[(size_t)i * b + k] + X[(size_t)f[i] * b + k]); }
    template <class T> void apply(const Sector& q, const T* X, T* Y, int b) const {
        size_t nb = (size_t)q.n * b; std::fill_n(Y, nb, (T)0); std::vector<T> XC, YC, XT, G, R; int cur = -1; if (q.pb) { XC.resize(nb); YC.assign(nb, 0); to_prod(q, X, XC.data(), b, false); }
        auto src = [&](int pr) -> const T* { if (pr == 0) return X; if (pr == 1) return XC.data(); if (cur != pr) { XT.resize(nb); proj_t(q, pr - 2, X, XT.data(), b); cur = pr; } return XT.data(); };
        for (auto& u : q.terms) { const Space& sp = *E.ops[u.op].uv->sp; const T* x = src(u.prep); T* y = u.prep == 1 ? YC.data() : Y;
            for (auto& l : *u.sl) { int na = sp.na(l.M); size_t nt = (size_t)na * l.ne; G.resize(nt * b); R.resize(nt * b); for (size_t i = 0; i < nt; ++i) std::copy_n(x + (size_t)l.tab[i] * b, b, &G[i * b]);
                gm(false, false, na, l.ne * b, na, 1.0, D<T>(u.op, l.M + sp.Smax).data(), na, G.data(), l.ne * b, 0.0, R.data(), l.ne * b); for (size_t i = 0; i < nt; ++i) { T* yy = y + (size_t)l.tab[i] * b; for (int k = 0; k < b; ++k) yy[k] += R[i * b + k]; } } }
        for (auto& u : q.st) { double c = 0; for (auto [j, a] : u.pars) c += a * (*E.par)[E.P.C[j].off]; if (c == 0) continue; const T* x = src(u.prep); T* y = u.prep == 1 ? YC.data() : Y;
            if (!u.A) { for (size_t i = 0; i < nb; ++i) y[i] += (T)c * x[i]; continue; } const Csr& A = *u.A; for (int i = 0; i < q.n; ++i) for (int z = A.ptr[i]; z < A.ptr[i + 1]; ++z) { T a = (T)(c * A.val[z]); const T* xx = x + (size_t)A.col[z] * b; T* yy = y + (size_t)i * b; for (int k = 0; k < b; ++k) yy[k] += a * xx[k]; } }
        if (q.pb) { std::vector<T> Z(nb); to_prod(q, YC.data(), Z.data(), b, true); for (size_t i = 0; i < nb; ++i) Y[i] += Z[i]; }
    }
    // g += c * d/dp tr(Z^T H Z), Z stored n x m
    void grad(const Sector& q, const vd& Z, int m, double c, vd& g) const {
        size_t nb = (size_t)q.n * m; vd XC, XT, G, U; int cur = -1; if (q.pb) { XC.resize(nb); to_prod(q, Z.data(), XC.data(), m, false); } std::map<int, std::vector<vd>> R;
        for (auto& u : q.terms) { const EffOp& o = E.ops[u.op]; const Space& sp = *o.uv->sp; const double* x = u.prep == 1 ? XC.data() : Z.data(); if (u.prep >= 2) { if (cur != u.prep) { XT.resize(nb); proj_t(q, u.prep - 2, Z.data(), XT.data(), m); cur = u.prep; } x = XT.data(); }
            auto& W = R[u.op]; if (W.empty()) for (int S = 0; S <= sp.Smax; ++S) W.emplace_back((size_t)sp.mult[S] * sp.mult[S], 0.0);
            for (auto& l : *u.sl) { int na = sp.na(l.M), w = l.ne * m; G.resize((size_t)na * w); for (size_t i = 0; i < (size_t)na * l.ne; ++i) std::copy_n(x + (size_t)l.tab[i] * m, m, &G[i * m]);
                for (int S = std::abs(l.M); S <= sp.Smax; ++S) { int mu = sp.mult[S]; if (!mu) continue; U.resize((size_t)mu * w); gm(false, false, mu, w, na, 1.0, o.uv->U[S][l.M + S].data(), na, G.data(), w, 0.0, U.data(), w); gm(false, true, mu, mu, w, 1.0, U.data(), w, U.data(), w, 1.0, W[S].data(), mu); } } }
        for (auto& [o, W] : R) for (auto [f, a] : E.ops[o].fams) for (size_t S = 0; S < W.size(); ++S) cblas_daxpy((int)W[S].size(), c * a, W[S].data(), 1, &g[E.P.F[f].off[S]], 1);
        for (auto& u : q.st) { const double* x = u.prep == 1 ? XC.data() : Z.data(); double v; if (!u.A) v = dot(nb, x, x); else { vd Y(nb, 0.0); Engine::add_csr(*u.A, 1.0, x, Y.data(), q.n, m); v = dot(nb, x, Y.data()); } for (auto [j, a] : u.pars) g[E.P.C[j].off] += c * a * v; }
    }
    // Sectors whose lowest level lies above "gap" are looked at again only every tenth evaluation.
    double fmax = 1e300; std::atomic<bool> stop{false}; // evaluations with phi > fmax, or with far more negative levels than before, are given up and return 1e300
    double eval(const vd& p, vd& g, bool all = false) {
        stop = false;
        ++evals; double t0 = now(); static vd q; q = full(p); E.set_params(q); Df.resize(E.ops.size()); pfor((int)E.ops.size(), [&](int i) { Df[i].clear(); for (auto& d : E.ops[i].D) Df[i].emplace_back(d.begin(), d.end()); });
        int ns = (int)st.size(); vd ph(ns, 0.0); g.assign(E.P.N, 0.0); std::vector<int> o; skipped = 0; for (int i = 0; i < ns; ++i) if (all || gap == 0 || st[i].th.empty() || st[i].th[0] < gap || ++age[i] > 10) { o.push_back(i); age[i] = 0; } else ++skipped;
        std::sort(o.begin(), o.end(), [&](int a, int b) { return st[a].sec != st[b].sec ? st[a].sec > st[b].sec : E.sec[a].n > E.sec[b].n; }); std::mutex mu;
        pfor_idle((int)o.size(), [&](int j) { int i = o[j]; if (stop) return; const Sector& c = E.sec[i]; EigState& e = st[i]; int n = c.n; EigOpt op = eo; op.stop = &stop; op.pmax = 2 * fmax / VC[c.cl]; if (fmax < 1e300) op.kmax = 2 * e.k + 500; const vd* phi = c.phi.empty() ? nullptr : &c.phi;
            if (n <= 500) { double t1 = now(); vd I((size_t)n * n, 0.0), H((size_t)n * n); for (int a = 0; a < n; ++a) I[(size_t)a * n + a] = 1; apply(c, I.data(), H.data(), n); for (int a = 0; a < n; ++a) for (int b = 0; b < a; ++b) H[(size_t)a * n + b] = H[(size_t)b * n + a] = 0.5 * (H[(size_t)a * n + b] + H[(size_t)b * n + a]); if (c.zero >= 0) H[(size_t)c.zero * (n + 1)] = 1e3;
                e.th = syev(n, H); e.nneg = 0; while (e.nneg < n && e.th[e.nneg] < eo.shift) ++e.nneg; e.k = n; e.X.clear(); if (e.nneg) { e.X.resize((size_t)n * e.nneg); for (int b = 0; b < e.nneg; ++b) for (int a = 0; a < n; ++a) e.X[(size_t)a * e.nneg + b] = H[(size_t)b * n + a]; } e.sec = now() - t1; }
            else solve_neg(n, phi, c.zero, [&](const float* a, float* b, int k) { apply(c, a, b, k); }, [&](const double* a, double* b, int k) { apply(c, a, b, k); }, e, op, rng[i]); if (stop) return;
            int m = e.nneg, w = n <= 500 ? m : e.k; if (!m) return; vd Z((size_t)n * m), gl(E.P.N, 0.0); for (int a = 0; a < n; ++a) for (int b = 0; b < m; ++b) Z[(size_t)a * m + b] = e.X[(size_t)a * w + b] * std::sqrt(eo.shift - e.th[b]);
            for (int b = 0; b < m; ++b) ph[i] += 0.5 * (e.th[b] - eo.shift) * (e.th[b] - eo.shift); grad(c, Z, m, -VC[c.cl], gl); std::lock_guard<std::mutex> lk(mu); cblas_daxpy((int)E.P.N, 1.0, gl.data(), 1, g.data(), 1); });
        if (stop) return 1e300;
        double f = 0; phic.fill(0); lamc.fill(1e9); neg.fill(0); for (int i = 0; i < ns; ++i) { int c = E.sec[i].cl; f += VC[c] * ph[i]; phic[c] += VC[c] * ph[i]; lamc[c] = std::min(lamc[c], st[i].th[0]); neg[c] += st[i].nneg; }
        gt = g0 * dot(E.P.N, g.data(), HB.data()) + h0 * g[E.P.C[s.one].off]; E.P.project(g); tev = now() - t0; return f;
    }
};

// Explicit point at t = 0 with gap d in clusters 2-7 and (1 - 46 d) / 11 in L1: triplet projectors in O4, WP, WC; (1 - dimer projector) in the pair families.
static vd interior(const Setup& s, double d, std::array<double, 7>& cost) {
    const ParamSet& P = s.E.P; double e = (1 - 46 * d) / 11, c2 = d, c3 = d, cv = d, u2 = 3.5 * d, uh = d, uv = d, wP = 4 * (d + c2 + c3 + u2 + uh), wC = 2 * d + cv + uv; vd p(P.N, 0.0); std::array<Mat256, 4> n; for (int k = 0; k < 4; ++k) { n[k] = mat256_sdot(2 * k, 2 * k + 1); for (int i = 0; i < 256; ++i) n[k][i][i] += 0.75; }
    auto one = [&](int f, std::array<double, 4> c) { contract(P.F[f], [&](int i, int j) { double v = 0; for (int k = 0; k < 4; ++k) v += c[k] * n[k][i][j]; return v; }, p); };
    double sh = wP / 16 + wC / 4; one(s.WP, {wP, wP, wP, wP}); one(s.WC, {wC, wC, wC, wC}); one(s.O4, {0.75 * e - 0.25 + sh, 0.5 * e + sh, e + sh, 0.5 * e + sh}); p[P.C[s.cv0].off] = e;
    auto two = [&](const F2& u, double c) { contract(P.F[u.PP], [&](int i, int j) { return i == j && i ? c : 0.0; }, p); for (int q = 0; q < 3; ++q) contract(P.F[u.PQ[q]], [&](int i, int j) { return i == j ? c : 0.0; }, p); for (auto& r : u.QQ) for (int j : r) p[P.C[j].off] = c; };
    two(s.MH2D, c2); two(s.MH3D, c3); two(s.MV, cv); two(s.U2D, u2); two(s.UH3D, uh); two(s.UV3D, uv); cost = {11, 8, 4, 4, 8, 14, 8}; return p;
}
static vd load50(const Setup& s, const std::string& path, double halpha) { std::ifstream f(path, std::ios::binary); assert(f.good()); uint64_t h[2]; double fc; f.read((char*)h, 16); f.read((char*)&fc, 8); vd p(h[1]); f.read((char*)p.data(), 8 * h[1]); assert(f.good() && p.size() == s.E.P.N && !h[0]); p[s.E.P.C[s.alpha].off] *= halpha; return p; }

int main(int argc, char** argv) { setvbuf(stdout, nullptr, _IOLBF, 0);
    std::map<std::string, std::string> A{{"start", "scale/start_h.bin"}, {"halpha", "0.09"}, {"mode", "run"}, {"g", "0.63"}, {"h", "0.09"}, {"t", "0.9"}, {"mix", "1"}, {"d", "0.017543859649122806"}, {"shift", "0"}, {"rtol", "2e-3"}, {"deg", "30"}, {"iters", "100000"}, {"secs", "1e9"}, {"mem", "120"}, {"out", ""}, {"threads", "3"}, {"verbose", "0"}, {"gap", "0"}, {"pert", "1e-5"}, {"fam", ""}};
    for (int i = 1; i + 1 < argc; i += 2) A[argv[i] + 2] = argv[i + 1]; auto num = [&](const char* k) { return std::stod(A[k]); };
    NT = (int)num("threads"); auto S = std::make_unique<Setup>(); S->build(false); Setup& s = *S; const ParamSet& P = s.E.P; const size_t N = P.N; Smooth q(s, num("g"), num("h")); q.t = num("t"); q.eo.shift = num("shift"); q.eo.rtol = num("rtol"); q.eo.deg = (int)num("deg"); q.eo.kstart = 20; q.eo.verbose = (int)num("verbose"); q.gap = num("gap");
    std::array<double, 7> cost; vd p = load50(s, A["start"], num("halpha")), p0 = interior(s, num("d"), cost); { vd a = p, b = p0; P.project(a); P.project(b); double da = 0, db = 0; for (size_t i = 0; i < N; ++i) { if (P.imet[i] == 0) continue; da = std::max(da, std::abs(a[i] - p[i])); db = std::max(db, std::abs(b[i] - p0[i])); } printf("%zu sectors, %zu parameters; projection change: start %.1e, interior point %.1e\n", s.E.sec.size(), N, da, db); double m = num("mix"); for (size_t i = 0; i < N; ++i) p[i] = m * a[i] + (1 - m) * b[i]; }
    if (A["mode"] == "sizes") { for (int c = 0; c < 7; ++c) { std::map<int, std::array<double, 3>> h; for (auto& z : s.E.sec) if (z.cl == c) { auto& v = h[z.n <= 500 ? 500 : z.n <= 4000 ? 4000 : 1000000]; v[0]++; v[1] += z.n; v[2] = std::max(v[2], (double)z.n); } printf("%-5s", CLN[c]); for (auto& [k, v] : h) printf("  up to %d: %.0f sectors, sum of n %.0f, largest %.0f;", k, v[0], v[1], v[2]); printf("\n"); } return 0; }
    { vd f = q.full(p); double dm = dimer_check(s.E, f); assert(dm < 1e-10); } vd g; double t0 = now(), best = 0;
    auto report = [&](const char* tag, int it, double f, double step) { double gy = dot(N, g.data(), p.data()), gn = std::sqrt(dot(N, g.data(), g.data())), den = 1; for (int c = 0; c < 7; ++c) den += cost[c] * std::max(0.0, -q.lamc[c]); best = std::max(best, q.t / den);
        printf("%s %4d phi=%.6e |g|=%.2e t_low=%.5f (best %.5f) t_up=%.5f (%.5f without the gradient term) lam", tag, it, f, gn, q.t / den, best, q.t - (2 * f - gy) / q.gt, q.t - 2 * f / q.gt); for (int c = 0; c < 7; ++c) printf(" %s %.2e", CLN[c], q.lamc[c]); printf(" | phi"); for (double v : q.phic) printf(" %.1e", v); printf(" | neg"); for (int v : q.neg) printf(" %d", v); printf(" | step %.2g ev %d skipped %d eval %.1fs %.1f GB t=%.0f\n", step, q.evals, q.skipped, q.tev, rss_gb(), now() - t0); };
    auto wsave = [&] { if (A["out"].empty()) return; std::ofstream f(A["out"] + ".tmp", std::ios::binary); uint64_t h[2] = {0, N}; double fc = *std::min_element(q.lamc.begin(), q.lamc.end()); f.write((char*)h, 16); f.write((char*)&fc, 8); vd z = q.full(p); f.write((char*)z.data(), 8 * N); f.close(); std::rename((A["out"] + ".tmp").c_str(), A["out"].c_str()); };
    if (A["mode"] == "frozen") { vd r = load50(s, A["start"], 1.0); double n = 0, d = 0, e = 0; for (size_t i = 0; i < N; ++i) if (q.HB[i] != 0 || q.HP[i] != 0) { n += (r[i] - q.HP[i]) * q.HB[i]; d += q.HB[i] * q.HB[i]; } for (size_t i = 0; i < N; ++i) if (q.HB[i] != 0 || q.HP[i] != 0) e = std::max(e, std::abs(r[i] - q.HP[i] - n / d * q.HB[i])); printf("frozen term stored in the file: g = %.10f (misfit %.1e), one = %.6f, alpha = %.6f\n", n / d, e, r[P.C[s.one].off], r[P.C[s.alpha].off]); return 0; }
    if (A["mode"] == "verify") { // lowest level per sector from an independent Lanczos run with complete reorthogonalisation
        vd z = q.full(p); s.E.set_params(z); std::vector<int> o; for (size_t i = 0; i < s.E.sec.size(); ++i) if (s.E.sec[i].n > 500 && (A["fam"] == "" || s.E.sec[i].name.starts_with(A["fam"]))) o.push_back((int)i); std::sort(o.begin(), o.end(), [&](int a, int b) { return s.E.sec[a].n > s.E.sec[b].n; }); std::mutex mu; const int m = (int)num("iters");
        pfor((int)o.size(), [&](int j) { const Sector& c = s.E.sec[o[j]]; int n = c.n, k = 0, mm = std::min(m, n - 2); std::mt19937_64 r(7 + o[j]); std::normal_distribution<double> nd; vd V((size_t)n * mm), v(n), w(n), al, be; for (double& x : v) x = nd(r);
            auto clean = [&](vd& u) { if (c.zero >= 0) u[c.zero] = 0; if (!c.phi.empty()) cblas_daxpy(n, -dot(n, c.phi.data(), u.data()), c.phi.data(), 1, u.data(), 1); }; clean(v); cblas_dscal(n, 1 / std::sqrt(dot(n, v.data(), v.data())), v.data(), 1);
            for (; k < mm; ++k) { std::copy(v.begin(), v.end(), &V[(size_t)k * n]); q.apply(c, v.data(), w.data(), 1); clean(w); al.push_back(dot(n, v.data(), w.data())); vd h(k + 1); for (int rep = 0; rep < 2; ++rep) { cblas_dgemv(CblasRowMajor, CblasNoTrans, k + 1, n, 1.0, V.data(), n, w.data(), 1, 0.0, h.data(), 1); cblas_dgemv(CblasRowMajor, CblasTrans, k + 1, n, -1.0, V.data(), n, h.data(), 1, 1.0, w.data(), 1); } double b = std::sqrt(dot(n, w.data(), w.data())); be.push_back(b); if (b < 1e-9) { ++k; break; } for (int i = 0; i < n; ++i) v[i] = w[i] / b; }
            vd T((size_t)k * k, 0.0); for (int i = 0; i < k; ++i) { T[(size_t)i * k + i] = al[i]; if (i + 1 < k) T[(size_t)i * k + i + 1] = T[(size_t)(i + 1) * k + i] = be[i]; } vd e = syev(k, T); std::lock_guard<std::mutex> lk(mu); printf("%-16s n %6d steps %3d lowest %.6e residual %.1e, next %.4e largest %.3f t=%.0f\n", c.name.c_str(), n, k, e[0], std::abs(be[k - 1] * T[k - 1]), e[1], e[k - 1], now() - t0); }); return 0; }
    double f = q.eval(p, g, true); report("init", 0, f, 0); if (A["mode"] == "run" && f > 0) { f = q.eval(p, g, true); report("init", 0, f, 0); }
    if (A["mode"] == "count") { f = q.eval(p, g, true); report("again", 0, f, 0); std::vector<int> o(q.st.size()); std::iota(o.begin(), o.end(), 0); std::sort(o.begin(), o.end(), [&](int a, int b) { return q.st[a].sec > q.st[b].sec; }); double tot = 0; for (auto& e : q.st) tot += e.sec; printf("sum of sector times %.1f\n", tot); for (int j = 0; j < 25; ++j) { auto& e = q.st[o[j]]; printf("  %-14s n %6d k %3d neg %3d lowest %.4e err %.0e time %.2f\n", s.E.sec[o[j]].name.c_str(), s.E.sec[o[j]].n, e.k, e.nneg, e.th[0], e.err, e.sec); } return 0; }
    if (A["mode"] == "check") { // central differences of phi per operator family, along the gradient
        q.eo.rtol = 1e-5; f = q.eval(p, g, true); report("check", 0, f, 0); double gt0 = q.gt; vd g2; std::map<std::string, std::vector<std::pair<size_t, size_t>>> fam; for (auto& F : P.F) if (!F.frozen) fam[F.name.substr(0, F.name.find(".PQ") == std::string::npos ? 99 : F.name.find(".PQ") + 3)].push_back({F.off[0], F.off.back() + (size_t)F.sp->mult.back() * F.sp->mult.back()}); for (auto& c : P.C) if (!c.frozen) fam[c.name.substr(0, c.name.find(".QQ") == std::string::npos ? 99 : c.name.find(".QQ") + 3)].push_back({c.off, c.off + 1});
        std::vector<std::pair<size_t, size_t>> every; for (auto& [nm, r] : fam) every.insert(every.end(), r.begin(), r.end()); fam["all"] = every;
        for (auto& [nm, r] : fam) { if (A["fam"] != "" && A["fam"] != nm) continue; vd d(N, 0.0); for (auto [a, b] : r) for (size_t i = a; i < b; ++i) d[i] = g[i]; double n = std::sqrt(dot(N, d.data(), d.data())); if (n < 1e-12) { printf("%-10s gradient 0\n", nm.c_str()); continue; } double h = num("pert"); vd a = p, b = p; cblas_daxpy((int)N, h / n, d.data(), 1, a.data(), 1); cblas_daxpy((int)N, -h / n, d.data(), 1, b.data(), 1); double fa = q.eval(a, g2, true), fb = q.eval(b, g2, true); printf("%-10s gradient norm %.8e central difference %.8e relative difference %.1e\n", nm.c_str(), n, (fa - fb) / (2 * h), std::abs((fa - fb) / (2 * h) - n) / n); }
        double h = num("pert"); q.t += h; double fa = q.eval(p, g2, true); q.t -= 2 * h; double fb = q.eval(p, g2, true); printf("t          gradient      %.8e central difference %.8e\n", gt0, (fa - fb) / (2 * h)); return 0; }
    vd sq(N); for (size_t i = 0; i < N; ++i) sq[i] = std::sqrt(P.imet[i]); std::vector<vd> Sv, Yv; std::vector<double> rho; double last = now(); const double tmax = num("secs");
    auto done = [&] { return *std::min_element(q.lamc.begin(), q.lamc.end()) >= 0; };
    for (int it = 1; it <= (int)num("iters") && now() - t0 < tmax; ++it) {
        if (done()) { f = q.eval(p, g, true); report("full", it, f, 0); if (done()) break; }
        vd d(N); for (size_t i = 0; i < N; ++i) d[i] = sq[i] * g[i]; vd gy = d, al(Sv.size()); for (int i = (int)Sv.size() - 1; i >= 0; --i) { al[i] = rho[i] * dot(N, Sv[i].data(), d.data()); cblas_daxpy((int)N, -al[i], Yv[i].data(), 1, d.data(), 1); }
        if (Sv.empty()) cblas_dscal((int)N, std::min(1.0, f / dot(N, gy.data(), gy.data())), d.data(), 1); else cblas_dscal((int)N, 1 / (rho.back() * dot(N, Yv.back().data(), Yv.back().data())), d.data(), 1); for (size_t i = 0; i < Sv.size(); ++i) { double b = rho[i] * dot(N, Yv[i].data(), d.data()); cblas_daxpy((int)N, al[i] - b, Sv[i].data(), 1, d.data(), 1); }
        double sl = -dot(N, gy.data(), d.data()); if (sl >= 0) { Sv.clear(); Yv.clear(); rho.clear(); d = gy; sl = -dot(N, gy.data(), gy.data()); }
        double a = 1, lo = 0, hi = 0, fn; vd pn, gn; for (int tr = 0;; ++tr) { pn = p; for (size_t i = 0; i < N; ++i) pn[i] -= a * sq[i] * d[i]; q.fmax = tr > 6 ? 1e300 : f + 1e-4 * a * sl; fn = q.eval(pn, gn); q.fmax = 1e300; if (fn == 1e300) { hi = a; a = lo + 0.3 * (a - lo); continue; } double sn = 0; for (size_t i = 0; i < N; ++i) sn -= sq[i] * gn[i] * d[i]; if (tr > 6) break; if (fn > f + 1e-4 * a * sl) { hi = a; double z = -sl * a * a / (2 * (fn - f - sl * a)); a = std::clamp(z, lo + 0.1 * (a - lo), lo + 0.6 * (a - lo)); continue; } if (sn < 0.9 * sl && tr < 4) { lo = a; a = hi > 0 ? 0.5 * (lo + hi) : 2.5 * a; continue; } break; }
        vd ds(N), dy(N); for (size_t i = 0; i < N; ++i) { ds[i] = -a * d[i]; dy[i] = sq[i] * (gn[i] - g[i]); } double sy = dot(N, ds.data(), dy.data()); if (sy > 1e-14 * dot(N, dy.data(), dy.data())) { Sv.push_back(ds); Yv.push_back(dy); rho.push_back(1 / sy); if (Sv.size() > (size_t)num("mem")) { Sv.erase(Sv.begin()); Yv.erase(Yv.begin()); rho.erase(rho.begin()); } }
        p = pn; g = gn; f = fn; report("it", it, f, a); if (now() - last > 120) { wsave(); last = now(); }
    }
    wsave(); if (done()) printf("all levels above zero at t=%.5f\n", q.t);
}
