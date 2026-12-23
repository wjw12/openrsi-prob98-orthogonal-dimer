// phi(y) = 1/2 sum_c w_c sum_sectors ||negative part of (H_c(y) - shift)||_F^2 for the 3D clusters, and the interior point at zero coupling.
#pragma once
#include "clusters.hpp"
#include "eig_p52.hpp"
#ifdef USE_GPU
#include "gpu_sectors.hpp"
#endif
#include <sys/resource.h>
static const char* CLN[7] = {"L1", "C9", "L2H", "L32D", "L33D", "L42D", "L43D"};
static double CW[7] = {1, 0.25, 0.5, 0.25, 0.5, 0.5, 0.25};  // weights in phi: clusters per dimer; C9 a quarter, so that phi equals that of p55 when the new parameters are zero
static const double KD[7] = {11, 9, 4, 4, 8, 14, 8};            // triplet energy needed for a unit gap in every copy of the cluster
static double cpu_s() { rusage u; getrusage(RUSAGE_SELF, &u); return u.ru_utime.tv_sec + u.ru_stime.tv_sec + 1e-6 * u.ru_utime.tv_usec; }
static double rss_gb() { rusage u; getrusage(RUSAGE_SELF, &u); return u.ru_maxrss / 1073741824.0; }

static void contract(const Fam& f, const std::function<double(int, int)>& O, Vd& p, double c = 1) { // adds c * O, read off the highest-weight components
    const Space& sp = *f.sp;
    for (int S = 0; S <= sp.Smax; ++S) {
        const Vi& st = sp.st[S + sp.Smax]; int n = (int)st.size(), m = sp.mult[S]; if (!m) continue;
        Vd D((size_t)n * n), T((size_t)m * n); for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) D[(size_t)i * n + j] = O(st[i], st[j]);
        const Vd& U = sp.U[S][2 * S]; gemm(false, false, m, n, n, c, U.data(), n, D.data(), n, 0.0, T.data(), n); gemm(false, true, m, m, n, 1.0, T.data(), n, U.data(), n, 1.0, &p[f.off[S]], m);
    }
}
static Vd expand(const Fam& f, const Vd& p, size_t dim) {
    const Space& sp = *f.sp; Vd O(dim * dim, 0.0);
    for (int S = 0; S <= sp.Smax; ++S) for (int M = -S; M <= S; ++M) {
        const Vi& st = sp.st[M + sp.Smax]; int n = (int)st.size(), m = sp.mult[S]; if (!m) continue;
        Vd T((size_t)m * n), D((size_t)n * n); const Vd& U = sp.U[S][M + S];
        gemm(false, false, m, n, m, 1.0, &p[f.off[S]], m, U.data(), n, 0.0, T.data(), n); gemm(true, false, n, n, m, 1.0, U.data(), n, T.data(), n, 0.0, D.data(), n);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) O[st[i] * dim + st[j]] += D[(size_t)i * n + j];
    }
    return O;
}

// Loop over sectors; threads that run out of sectors are lent to the filters still running.
template <class F> static void par(int n, F&& f) {
    idle_threads = 0; std::atomic<int> next{0}; std::vector<std::thread> ts; for (int t = 0; t < NT; ++t) ts.emplace_back([&] { for (int i; (i = next++) < n;) f(i); ++idle_threads; }); for (auto& t : ts) t.join();
}

struct Problem {
    Setup& s; Engine& E; const ParamSet& P; size_t N; int ns; double t = 1, gd, hd; Vd pP, pG, sm; // couplings t * (gd, hd); parameters p = pP + t pG + sm x
    EigOpt eo; std::vector<EigState> st; std::vector<std::mt19937_64> rng; Vd ph; std::array<double, 7> phic{}, lamc{}; double gt = 0, secs = 0; int evals = 0, skipped = 0; double skip = 1e-3; int nmax = 1 << 30; bool dense_all = false; Vi last, done; Vd xl, moved; double tl = 0; // moved: length of the path in x since the block was evaluated; done: blocks finished in the last evaluation // blocks above nmax are left out (tests)
#ifdef USE_GPU
    GpuEngine G;
#endif

    Problem(Setup& S, double g, double h) : s(S), E(S.E), P(S.E.P), N(P.N), ns((int)E.sec.size()), gd(g), hd(h), st(ns) {
        pP.assign(N, 0.0); pG = pP; sm = pP; for (size_t i = 0; i < N; ++i) sm[i] = std::sqrt(P.imet[i]);
        contract(P.F[s.H8], [&](int i, int j) { return s.h8P[i * 256 + j]; }, pP); contract(P.F[s.H8], [&](int i, int j) { return s.h8G[i * 256 + j]; }, pG, gd); pG[P.C[s.one].off] = hd / H_J;
        for (int i = 0; i < ns; ++i) rng.emplace_back(100 + i);
    }
    Vd params(const Vd& x) const { Vd p(N); for (size_t i = 0; i < N; ++i) p[i] = pP[i] + t * pG[i] + sm[i] * x[i]; return p; }
    Vd from_params(const Vd& p) const { Vd x(N, 0.0); for (size_t i = 0; i < N; ++i) if (sm[i] > 0) x[i] = p[i] / sm[i]; return x; }
    // returns infinity as soon as one sector alone exceeds fmax. full: also re-examine the sectors that were far from negative in the last evaluations
    double eval(const Vd& x, Vd& g, bool full = false, double fmax = 1e300) {
        ++evals; double t0 = now(); E.set_params(params(x)); if (moved.empty()) moved.assign(ns, 0.0); if (!xl.empty()) { double d = 0; for (size_t i = 0; i < N; ++i) d += (x[i] - xl[i]) * (x[i] - xl[i]); d = std::sqrt(d) + 5 * std::abs(t - tl); for (double& m : moved) m += d; } xl = x; tl = t; 
#ifdef USE_GPU
        if (G.id.empty()) G.init(E, 10000); G.set_params();
#endif
        Acc A; E.init(A); ph.assign(ns, 0.0); last.resize(ns); done.assign(ns, 0); std::atomic<int> sk{0}; std::atomic<bool> stop{false};
        Vi ord(ns); std::iota(ord.begin(), ord.end(), 0); std::sort(ord.begin(), ord.end(), [&](int a, int b) { return std::pair(st[a].sec, E.sec[a].n) > std::pair(st[b].sec, E.sec[b].n); });
        par(ns, [&](int j) {
            if (stop) return; int i = ord[j]; const Sector& q = E.sec[i]; auto& e = st[i]; int n = q.n; if (n > nmax) { e.th = {1.0}; e.k = 1; e.nneg = 0; return; } if (!full && e.k && e.th[0] > eo.shift + skip + 2 * moved[i] && (evals + i) % 6) { ++sk; return; }
            last[i] = evals; e.over = false; EigOpt o = eo; o.two = full; if (full) o.fresh = 40; o.stop = &stop; o.pmax = 2 * fmax / CW[q.cl]; o.kmax = (int)std::min((double)o.kmax, 5e7 / n); 
#ifdef USE_GPU
            if (G.id[i] >= 0) o.deg = 60, o.gpu = [&, i](const float* a, float* b, int k, int deg, double c, double h, double s0) { G.g.run(G.id[i], a, b, k, deg, c, h, s0); };
#endif
            if (dense_all && n <= 4000) dense_neg(n, q.phi.empty() ? nullptr : &q.phi, q.zero, [&](const double* a, double* b, int k) { E.apply(q, a, b, k); }, e, o, true); else solve_neg(n, q.phi.empty() ? nullptr : &q.phi, q.zero, [&](const float* a, float* b, int k) { E.apply(q, a, b, k); }, [&](const double* a, double* b, int k) { E.apply(q, a, b, k); }, e, o, rng[i]);
            if (stop && !e.over) return; done[i] = 1; moved[i] = 0; for (int b = 0; b < e.nneg; ++b) ph[i] += 0.5 * CW[q.cl] * (e.th[b] - eo.shift) * (e.th[b] - eo.shift); if (stop) return;
            int m = e.nneg; Vd Z((size_t)n * m); for (int a = 0; a < n; ++a) for (int b = 0; b < m; ++b) Z[(size_t)a * m + b] = e.X[(size_t)a * e.k + b] * std::sqrt(eo.shift - e.th[b]);
            if (m) by_columns(n, m, Z.data(), nullptr, [&](const double* z, int b, double*) { E.grad(q, z, b, -CW[q.cl], A); });
        });
        if (stop) { if (getenv("TIMES")) { printf("  stopped after %.1f s\n", now() - t0); } return INFINITY; } Vd gp = E.collect(A); gt = dot(N, gp.data(), pG.data()); P.project(gp); g.resize(N); for (size_t i = 0; i < N; ++i) g[i] = sm[i] * gp[i];
        double p = 0; phic.fill(0); lamc.fill(1e9); for (int i = 0; i < ns; ++i) { p += ph[i]; int c = E.sec[i].cl; phic[c] += ph[i]; lamc[c] = std::min(lamc[c], st[i].th[0]); } secs = now() - t0; skipped = sk;
        if (getenv("TIMES")) { Vi o(ns); std::iota(o.begin(), o.end(), 0); std::sort(o.begin(), o.end(), [&](int a, int b) { return st[a].sec > st[b].sec; }); for (int j = 0; j < 9; ++j) printf("  %s %.1fs k%d mv%d", E.sec[o[j]].name.c_str(), st[o[j]].sec, st[o[j]].k, st[o[j]].nmv);
#ifdef USE_GPU
            printf("  GPU %.1fs", G.g.busy); G.g.busy = 0;
#endif
            printf("\n"); }
        return p;
    }
    void project(Vd& x) const { Vd q(N); for (size_t i = 0; i < N; ++i) q[i] = sm[i] * x[i]; P.project(q); for (size_t i = 0; i < N; ++i) x[i] = sm[i] > 0 ? q[i] / sm[i] : 0; } // onto the operators that cancel in the lattice sum
    void save_states(const std::string& f) const { std::ofstream o(f, std::ios::binary); for (auto& e : st) { int h[2] = {e.k, e.nneg}; o.write((char*)h, 8); o.write((char*)&e.ub, 8); o.write((char*)e.th.data(), 8 * e.k); o.write((char*)e.X.data(), 8 * e.X.size()); } }
    void load_states(const std::string& f) { std::ifstream i(f, std::ios::binary); for (int j = 0; j < ns; ++j) { auto& e = st[j]; int h[2]; i.read((char*)h, 8); e.k = h[0]; e.nneg = h[1]; i.read((char*)&e.ub, 8); e.th.resize(e.k); e.X.resize((size_t)E.sec[j].n * e.k); i.read((char*)e.th.data(), 8 * e.k); i.read((char*)e.X.data(), 8 * e.X.size()); } assert(i.good()); }
    // Scale at which H_c(l y + (1 - l) y0, l t) >= 0 follows from the lowest eigenvalues, with the gaps of y0 shared in proportion.
    double t_low() const { double z = 1; for (int c = 0; c < 7; ++c) z += KD[c] * std::max(0.0, -lamc[c]); return t / z; }

    // Point at zero coupling where cluster c equals or exceeds d[c] times (1 - dimer projector); d is rescaled to use one triplet energy per dimer.
    Vd interior(std::array<double, 7> d) const {
        if (!s.l42) d[5] = 0; if (!s.l43) d[6] = 0; double z = 0; for (int c = 0; c < 7; ++c) z += KD[c] * d[c]; for (double& v : d) v /= z;
        Vd p(N, 0.0); std::array<Mat256, 4> n; for (int k = 0; k < 4; ++k) { n[k] = mat256_sdot(2 * k, 2 * k + 1); for (int i = 0; i < 256; ++i) n[k][i][i] += 0.75; }
        auto put = [&](int f, std::array<double, 4> c) { contract(P.F[f], [&](int i, int j) { double v = 0; for (int k = 0; k < 4; ++k) v += c[k] * n[k][i][j]; return v; }, p); };
        auto pair = [&](const F2& f, double m) { contract(P.F[f.PP], [&](int i, int j) { return i == j && i ? m : 0.0; }, p); for (int q : f.PQ) contract(P.F[q], [&](int i, int j) { return i == j ? m : 0.0; }, p); for (int a = 0; a < 3; ++a) for (int b = a; b < 3; ++b) p[P.C[f.QQ[a][b]].off] = m; };
        double m2 = d[3], m3 = d[4], mv = d[4], u2 = 3.5 * d[5], uh = d[6], uv = d[6], wp = 4 * (d[2] + m2 + m3 + u2 + uh), wc = (s.c9 ? 2.25 : 2) * d[1] + mv + uv, u = (11 * d[0] - 1) / 16;
        put(s.WP, {wp, wp, wp, wp}); put(s.WC, {wc, wc, wc, wc}); put(s.O4, {(3 * d[0] - 1) / 4 - u, d[0] / 2 - u, d[0] - u, d[0] / 2 - u}); p[P.C[s.cv0].off] = d[0];
        pair(s.MH2D, m2); pair(s.MH3D, m3); pair(s.MV, mv); if (s.l42) pair(s.U2D, u2); if (s.l43) { pair(s.UH3D, uh); pair(s.UV3D, uv); }
        if (s.c9) for (int J = 0; J <= s.sp5.Smax; ++J) { const int m = s.sp5.mult[J], o = J < 5 ? s.sp8.mult[J] : 0, k = m - o; for (int i = 0; i < k; ++i) { p[P.F[s.G58].off[J] + (size_t)i * (k + 1)] = d[1]; for (int f : s.G5) p[P.F[f].off[J] + (size_t)(o + i) * (m + 1)] = -d[1] / 8; } }
        return from_params(p);
    }
};

// ---------------- checkpoints in the format of p4 (16-byte header, one number, parameters); the number is the scale t
static Vd load_p4(const std::string& f, double& c) { std::ifstream i(f, std::ios::binary); assert(i.good()); uint64_t h[2]; i.read((char*)h, 16); i.read((char*)&c, 8); assert(h[0] == 0); Vd p(h[1]); i.read((char*)p.data(), 8 * h[1]); assert(i.good()); return p; }
static Vd load_params(const std::string& f, double& c, size_t N) { Vd p = load_p4(f, c); assert(p.size() <= N); p.resize(N, 0.0); return p; }
static void save_p4(const std::string& f, const Vd& p, double c) { std::ofstream o(f + ".tmp", std::ios::binary); uint64_t h[2] = {0, p.size()}; o.write((char*)h, 16); o.write((char*)&c, 8); o.write((char*)p.data(), 8 * p.size()); o.close(); std::rename((f + ".tmp").c_str(), f.c_str()); }

// Adds the operator U on the plaquette states K to the family M on all 23 states, so that the L2 clusters do not change when U is switched off.
static void fold(const Setup& s, Vd& p, const F2& U, const F2& M) {
    const ParamSet& P = s.E.P; const Vi& K = U.Ku; int d = (int)K.size(), dd = d * d; Vd PP = expand(P.F[U.PP], p, dd), PQ[3]; for (int k = 0; k < 3; ++k) PQ[k] = expand(P.F[U.PQ[k]], p, d);
    auto pos = [&](int r) { auto it = std::find(K.begin(), K.end(), r); return it == K.end() ? -1 : int(it - K.begin()); }; const auto& cls = s.pb.spin_q; auto qq = [&](int a, int b) { return p[P.C[U.QQ[a][b]].off]; };
    auto el = [&](int i, int j, int k, int l) -> double {
        int a = pos(i), b = pos(j), c = pos(k), e = pos(l); if ((a < 0) != (c < 0) || (b < 0) != (e < 0)) return 0;
        if (a >= 0 && b >= 0) return PP[(size_t)(a * d + b) * dd + c * d + e];
        if (a >= 0) return j == l ? PQ[cls[j]][a * d + c] : 0;
        if (b >= 0) return i == k ? PQ[cls[i]][b * d + e] : 0;
        return i == k && j == l ? qq(cls[i], cls[j]) : 0; };
    contract(P.F[M.PP], [&](int i, int j) { return el(i / 23, i % 23, j / 23, j % 23); }, p);
    for (int k = 0; k < 3; ++k) contract(P.F[M.PQ[k]], [&](int i, int j) -> double { int a = pos(i), c = pos(j); if ((a < 0) != (c < 0)) return 0; return a >= 0 ? PQ[k][a * d + c] : (i == j ? qq(cls[i], k) : 0); }, p);
    for (int a = 0; a < 3; ++a) for (int b = a; b < 3; ++b) p[P.C[M.QQ[a][b]].off] += qq(a, b);
    for (int f : {U.PP, U.PQ[0], U.PQ[1], U.PQ[2]}) for (int S = 0; S <= P.F[f].sp->Smax; ++S) std::fill_n(&p[P.F[f].off[S]], (size_t)P.F[f].sp->mult[S] * P.F[f].sp->mult[S], 0.0);
    for (auto& x : U.QQ) for (int q : x) p[P.C[q].off] = 0;
}
