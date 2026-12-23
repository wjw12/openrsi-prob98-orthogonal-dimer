// Minimise phi(y) = 1/2 sum_c v_c sum_sectors ||negative part of (H_c(y) - shift)||_F^2 over the 2D operator families with L-BFGS.
// One copy (Sz = 0) of each SU(2) multiplet is counted; v_c = tiling weights of the clusters.
#include "batch2d.hpp"
#include "eig.hpp"
static const double CW[4] = {1.0, 0.5, 0.25, 0.5};
template <class F> static void par(int n, F&& f, int nt) {
    struct C { std::atomic<int> k{0}; int n; std::remove_reference_t<F>* f; } c; c.n = n; c.f = &f; auto body = [](void* q) -> void* { auto& c = *(C*)q; for (int j; (j = c.k++) < c.n;) (*c.f)(j); ++idle_threads; return nullptr; };
    idle_threads = 0; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at, 64 << 20); std::vector<pthread_t> t(nt); for (auto& x : t) pthread_create(&x, &at, body, &c); for (auto& x : t) pthread_join(x, nullptr);
}
struct Problem {
    Solver& s; Batch B; bool freeze; Mat256 HP, HG; double t = 1; std::vector<EigState> st; EigOpt eo; std::vector<std::mt19937_64> rng; int nthreads = 3, evals = 0;
    std::vector<Batch::Low> low; std::array<double, 4> phic{}, lamc{}; double gt = 0, tsolve = 0, tgrad = 0;
    Problem(Solver& S, bool noW) : s(S), B(S, !noW), freeze(noW), st(B.secs.size()) {
        HP = mat256_sdot(0, 1); for (int i = 0; i < 256; ++i) HP[i][i] += 0.75; for (auto& r : HP) for (double& v : r) v *= 0.25;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) HG[i][j] = s.H0[i][j] - HP[i][j]; for (size_t i = 0; i < st.size(); ++i) rng.emplace_back(100 + i); }
    void set_t(double tt) { t = tt; for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) s.H0[i][j] = HP[i][j] + t * HG[i][j]; }
    double fmax = 1e300; std::atomic<bool> stop{false}; // evaluations with phi > fmax, or with far more negative levels than before, are given up and return 1e300
    double eval(const vd& x, vd& g) {
        stop = false;
        ++evals; double t0 = now(); auto o = s.build(x); OpsT<float> of(s, o, B.l4); OpsT<double> od(s, o, B.l4); int ns = (int)st.size(); std::vector<vd> gs(ns); vd gts(ns, 0.0), ph(ns, 0.0); g.assign(s.N, 0.0);
        std::vector<int> ord(ns); std::iota(ord.begin(), ord.end(), 0); std::sort(ord.begin(), ord.end(), [&](int a, int b) { return st[a].sec > st[b].sec; }); vd gsm(s.N, 0.0); double psm = 0;
        par(ns + 1, [&](int j) {
            if (j == ns) { low.clear(); psm = B.small(o, CW[2], CW[3], eo.shift, gsm, low); return; }
            int i = ord[j]; auto& q = B.secs[i]; auto& e = st[i]; EigOpt op = eo; op.stop = &stop; op.pmax = 2 * fmax / CW[q.cl]; if (fmax < 1e300) op.kmax = 2 * e.k + 500; solve_neg(q.n, q.phi, q.zero, [&](const float* a, float* b, int k) { B.mv(i, of, a, b, k); }, [&](const double* a, double* b, int k) { B.mv(i, od, a, b, k); }, e, op, rng[i]); if (stop) return;
            double t1 = now(); int k = e.k, m = e.nneg; vd Z((size_t)q.n * m); for (int a = 0; a < q.n; ++a) for (int b = 0; b < m; ++b) Z[(size_t)a * m + b] = e.X[(size_t)a * k + b] * std::sqrt(eo.shift - e.th[b]);
            for (int b = 0; b < m; ++b) ph[i] += 0.5 * (e.th[b] - eo.shift) * (e.th[b] - eo.shift); gs[i].assign(s.N, 0.0); if (m) B.grad(i, Z.data(), m, -CW[q.cl], gs[i], HG, gts[i]); if (i == 0) tgrad = now() - t1;
        }, nthreads);
        if (stop) return 1e300;
        double p = psm; phic.fill(0); lamc.fill(1e9); gt = 0; for (int i = 0; i < ns; ++i) { p += CW[B.secs[i].cl] * ph[i]; phic[B.secs[i].cl] += CW[B.secs[i].cl] * ph[i]; lamc[B.secs[i].cl] = std::min(lamc[B.secs[i].cl], st[i].th[0]); gt += gts[i]; cblas_daxpy((int)s.N, 1.0, gs[i].data(), 1, g.data(), 1); } cblas_daxpy((int)s.N, 1.0, gsm.data(), 1, g.data(), 1);
        for (auto& l : low) { phic[l.cl] += CW[l.cl] * l.phi; lamc[l.cl] = std::min(lamc[l.cl], l.lam + eo.shift); }
        if (freeze) std::fill(g.begin() + s.oW, g.end(), 0.0); tsolve = now() - t0; return p;
    }
};
#include "describe.hpp"
static vd load(const std::string& f, const Solver& s, bool noW) { std::ifstream i(f, std::ios::binary); assert(i.good()); int64_t n; i.read((char*)&n, 8); vd y(n); i.read((char*)y.data(), n * 8); assert(i.good()); vd x(s.N, 0.0); std::copy_n(y.begin(), noW ? s.oW : std::min<size_t>(n, s.N), x.begin()); return x; }
// Orthogonal projection onto the parameters whose operators cancel in the tiling and annihilate the dimer state.
static vd project(const Solver& s, const vd& x) {
    vd y(s.N, 0.0); auto r8 = [&](size_t o, auto&& avg) { s.r8.to_x(avg(s.r8.from_x(&x[o])), &y[o]); };
    for (size_t o : {s.oEv, s.oOd, s.oOR}) r8(o, [&](const Mat256& M) { return s.r8.c4avg(M, true); }); r8(s.oWP, [&](const Mat256& M) { return s.r8.c4avg(M, false); }); r8(s.oWB, [&](const Mat256& M) { return s.r8.c2avg(M); });
    for (size_t o : {s.oO6, s.oW6}) s.r12.to_x(s.r12.from_x(&x[o], s.pt12), &y[o]);
    GM M; M.PP = s.r2.from_x(&x[s.oPP]); for (int q = 0; q < NQ; ++q) M.PQ[q] = s.r1.from_x(&x[s.oPQ + q * s.r1.n]); for (int i = 0; i < 6; ++i) M.QQ[i] = x[s.oQQ + i]; s.M_to_x(M, y);
    for (auto& b : s.ps.wb) for (int i = 0; i < b.m; ++i) for (int j = 0; j < b.m; ++j) if (!(b.S == 0 && b.par == 1 && (i == 0 || j == 0))) y[s.oW + b.off + i * b.m + j] = 0.5 * (x[s.oW + b.off + i * b.m + j] + x[s.oW + b.off + j * b.m + i]);
    for (auto& b : s.ps.ub) { int m = (int)b.idx.size(); for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) if (!(&b == &s.ps.ub[0] && (i == 0 || j == 0))) y[s.oU + b.off + i * m + j] = 0.5 * (x[s.oU + b.off + i * m + j] + x[s.oU + b.off + j * m + i]); }
    y[s.oEnd] = x[s.oEnd]; y[s.oMid] = x[s.oMid];
    return y;
}
// Explicit point at t = 0 with gaps d1, d2, d3 of L1, L2, L3 above the dimer state, 9 d1 + 4 d2 + 4 d3 = 1 (energy of one triplet shared by the clusters).
static vd interior(const Solver& s, double d2_, double d3) {
    double d1 = (1 - 4 * d2_ - 4 * d3) / 9, w = 4 * (d2_ + d3); vd x(s.N, 0.0); std::array<Mat256, 4> n; for (int k = 0; k < 4; ++k) { n[k] = mat256_sdot(2 * k, 2 * k + 1); for (int i = 0; i < 256; ++i) n[k][i][i] += 0.75; }
    auto put = [&](size_t o, std::array<double, 4> c) { Mat256 m = mat256_zero(); for (int k = 0; k < 4; ++k) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) m[i][j] += c[k] * n[k][i][j]; s.r8.to_x(m, &x[o]); };
    double pa = 0.5 * (0.25 - 0.5 * w - 1.25 * d1), pb = 0.5 * (0.25 - 1.25 * d1), e = 0.125 * w;
    put(s.oWP, {w, w, w, w}); put(s.oEv, {d1 / 4 - 0.25 + e, pa + e, d1 + e, pa + e}); put(s.oOd, {d1 / 4 - 0.25, pb, d1, pb});
    GM M; for (int i = 1; i < d2; ++i) M.PP[(size_t)i * d2 + i] = d3; for (auto& q : M.PQ) for (int i = 0; i < d; ++i) q[i * d + i] = d3; M.QQ.fill(d3); s.M_to_x(M, x); return x;
}
static void save(const std::string& f, const vd& x) { std::ofstream o(f + ".tmp", std::ios::binary); int64_t n = x.size(); o.write((char*)&n, 8); o.write((char*)x.data(), n * 8); o.close(); std::rename((f + ".tmp").c_str(), f.c_str()); }

int main(int argc, char** argv) { setvbuf(stdout, nullptr, _IOLBF, 0);
    std::map<std::string, std::string> A{{"P", "snap/P_product.bin"}, {"start", "snap/x_noW_long_snap.bin"}, {"mode", "run"}, {"noW", "1"}, {"t", "1"}, {"iters", "1000"}, {"secs", "1e9"}, {"mem", "120"}, {"shift", "0"}, {"rtol", "2e-3"}, {"deg", "30"}, {"out", ""}, {"threads", "3"}, {"pert", "1e-8"}, {"fd", "1e-5"}, {"fam", ""}, {"verbose", "0"}, {"mix", "1"}, {"d2", "0.0588235"}, {"d3", "0.0588235"}};
    for (int i = 1; i + 1 < argc; i += 2) A[argv[i] + 2] = argv[i + 1];
    static Solver s; s.init(A["P"]); bool noW = A["noW"] == "1"; static Problem p(s, noW); p.set_t(std::stod(A["t"])); p.eo.shift = std::stod(A["shift"]); p.eo.rtol = std::stod(A["rtol"]); p.nthreads = std::stoi(A["threads"]); p.eo.deg = std::stoi(A["deg"]); p.eo.verbose = std::stoi(A["verbose"]);
    vd x = A["start"] == "test2d" ? s.load_old(ROOT + "test2d_6551_best.bin") : load(A["start"], s, noW); { vd y = project(s, x), z = project(s, y); double a = 0, b = 0; for (size_t i = 0; i < s.N; ++i) { a = std::max(a, std::abs(x[i] - y[i])); b = std::max(b, std::abs(z[i] - y[i])); } printf("projection onto the cancelling operators: change %.1e, repeated %.1e\n", a, b); x = y; }
    { double a = std::stod(A["mix"]); vd x0 = interior(s, std::stod(A["d2"]), std::stod(A["d3"])), z = project(s, x0); double e = 0; for (size_t i = 0; i < s.N; ++i) e = std::max(e, std::abs(z[i] - x0[i])); printf("interior point: projection change %.1e\n", e); for (size_t i = 0; i < s.N; ++i) x[i] = a * x[i] + (1 - a) * x0[i]; }
    printf("N=%zu (without W,U: %zu) dims L1 %d L2 %d L3 %d %d L4 %d  t=%.4f shift=%g\n", s.N, s.oW, p.B.secs[0].n, p.B.secs[1].n, s.dim4, s.dim3, s.dim6, p.t, p.eo.shift);
    if (A["mode"] == "check") {
        std::mt19937_64 r(3); std::normal_distribution<double> nd; const double pert = std::stod(A["pert"]);
        // block matrix-vector products and gradients against the single-vector routines, at a point with all families switched on
        vd z = x; std::vector<Ritz> R; { std::map<int, vd> w; vd xx = x; R = s.eval(xx, w, 40, 2); } for (auto& q : R) if (q.cl >= 2 || q.sec == 0) { if (q.cl == 3 && q.sec == 3) break; vd g = s.grad(q); cblas_daxpy((int)s.N, pert * nd(r), g.data(), 1, z.data(), 1); }
        if (noW) std::fill(z.begin() + s.oW, z.end(), 0.0);
        auto o = s.build(z); OpsT<double> od(s, o, p.B.l4); OpsT<float> of(s, o, p.B.l4); auto PQ = s.patches(o); auto o0 = s.build(vd(s.N, 0.0)); OpsT<double> od0(s, o0, p.B.l4); auto PQ0 = s.patches(o0);
        auto ref = [&](const Sec& q, const Solver::Ops& o, const auto& PQ, const vd& a, vd& b) { if (q.cl == 0) s.mvL1(o, a, b); else if (q.cl == 1) s.mvL2(o, a, b); else if (q.cl == 2 && q.sec == 0) s.mvL3(o, a, b); else if (q.cl == 2) s.mvL3q(o, q.sec - 1, a, b); else s.mvL4(PQ, a, b); };
        for (size_t i = 0; i < p.B.secs.size(); ++i) { auto& q = p.B.secs[i]; int k = 5, n = q.n; vd X((size_t)n * k), Y((size_t)n * k); for (double& v : X) v = nd(r); p.B.mv((int)i, od, X.data(), Y.data(), k); vf Xf(X.begin(), X.end()), Yf(X.size()); p.B.mv((int)i, of, Xf.data(), Yf.data(), k); double e = 0, ef = 0, m = 0, eg = 0, mg = 0; vd g(s.N, 0.0), gr(s.N, 0.0); double gt = 0; Mat256 HG = p.HG; p.B.grad((int)i, X.data(), k, 1.0, g, HG, gt);
            for (int j = 0; j < k; ++j) { vd a(n), b; for (int l = 0; l < n; ++l) a[l] = X[(size_t)l * k + j]; ref(q, o, PQ, a, b); for (int l = 0; l < n; ++l) { e = std::max(e, std::abs(b[l] - Y[(size_t)l * k + j])); ef = std::max(ef, std::abs(b[l] - Yf[(size_t)l * k + j])); m = std::max(m, std::abs(b[l])); } vd h = s.grad({q.cl, q.sec, 0, a}); cblas_daxpy((int)s.N, 1.0, h.data(), 1, gr.data(), 1); }
            if (noW) std::fill(gr.begin() + s.oW, gr.end(), 0.0);
            vd Y0(X.size()); p.B.mv((int)i, od0, X.data(), Y0.data(), k); double eb = 0, er = 0; for (int j = 0; j < k; ++j) { vd a(n), b, b0; for (int l = 0; l < n; ++l) a[l] = X[(size_t)l * k + j]; ref(q, o, PQ, a, b); ref(q, o0, PQ0, a, b0); for (int l = 0; l < n; ++l) { eb += a[l] * (Y[(size_t)l * k + j] - Y0[(size_t)l * k + j]); er += a[l] * (b[l] - b0[l]); } }
            printf("cl %d sec %d: <x|H(z)-H(0)|x> block product %.10e, reference %.10e, gradient.z block %.10e, reference %.10e\n", q.cl, q.sec, eb, er, dot(g, z), dot(gr, z));
            for (size_t j = 0; j < s.N; ++j) { eg = std::max(eg, std::abs(g[j] - gr[j])); mg = std::max(mg, std::abs(gr[j])); } printf("cl %d sec %d n %d: max|Hx| %.2f, block product error %.1e (float %.1e); max|g| %.3f, gradient error %.1e\n", q.cl, q.sec, n, m, e, ef, mg, eg); }
        p.eo.rtol = 1e-5; p.eo.maxpass = 40; vd g, g2; double f0 = p.eval(z, g); printf("phi at the perturbed point %.10e (L1 %.3e L2 %.3e L3 %.3e L4 %.3e)\n", f0, p.phic[0], p.phic[1], p.phic[2], p.phic[3]); double gt0 = p.gt;
        std::vector<std::pair<const char*, std::pair<size_t, size_t>>> fam{{"O4 even", {s.oEv, s.oOd}}, {"O4 odd", {s.oOd, s.oWP}}, {"WP", {s.oWP, s.oWB}}, {"WB", {s.oWB, s.oOR}}, {"OR", {s.oOR, s.oO6}}, {"O6", {s.oO6, s.oW6}}, {"W6", {s.oW6, s.oPP}}, {"PP", {s.oPP, s.oPQ}}, {"PQ", {s.oPQ, s.oQQ}}, {"QQ", {s.oQQ, s.oW}}, {"W", {s.oW, s.oU}}, {"U", {s.oU, s.oEnd}}, {"u_end,u_mid", {s.oEnd, s.N}}};
        for (auto& [nm, r2] : fam) { if ((noW && r2.first >= s.oW) || (A["fam"] != "" && A["fam"] != nm)) continue; vd dd(s.N, 0.0); double n2 = 0; for (size_t i = r2.first; i < r2.second; ++i) { dd[i] = g[i]; n2 += g[i] * g[i]; } double gn = std::sqrt(n2); if (gn == 0) continue; for (double& v : dd) v /= gn; double h = std::stod(A["fd"]); vd a = z, b = z; cblas_daxpy((int)s.N, h, dd.data(), 1, a.data(), 1); cblas_daxpy((int)s.N, -h, dd.data(), 1, b.data(), 1); double fa = p.eval(a, g2), fb = p.eval(b, g2); printf("%-12s gradient norm %.8e, central difference %.8e, difference %.1e\n", nm, gn, (fa - fb) / (2 * h), std::abs(gn - (fa - fb) / (2 * h))); }
        double h = std::stod(A["fd"]), t0 = p.t; p.set_t(t0 + h); double fa = p.eval(z, g2); p.set_t(t0 - h); double fb = p.eval(z, g2); printf("t            gradient      %.8e, central difference %.8e\n", gt0, (fa - fb) / (2 * h));
        return 0;
    }
    if (A["mode"] == "verify") { // lowest levels from the Lanczos routine of the older solver
        std::map<int, vd> w; s.lanL1 = 450; auto R = s.eval(x, w, 450, 4); std::map<std::array<int, 2>, double> lo; for (auto& r : R) { std::array<int, 2> k{r.cl, r.sec < 4 ? r.sec : r.sec / 100 * 100}; if (!lo.count(k)) lo[k] = r.ev; lo[k] = std::min(lo[k], r.ev); }
        for (auto& [k, v] : lo) printf("Lanczos, cluster %d sector %d: lowest %.6e\n", k[0], k[1], v); return 0; }
    vd g; double t0 = now(), tbest = 0; auto report = [&](const char* tag, int it, double f, double step) {
        double gy = dot(g, x), gn = std::sqrt(dot(g, g)); int c[7]; for (int i = 0; i < 7; ++i) c[i] = i < (int)p.st.size() ? p.st[i].nneg : 0; int cs = 0; for (auto& l : p.low) cs += l.nneg;
        auto ng = [&](int c) { return std::max(0.0, -p.lamc[c]); }; double tlow = p.t / (1 + 9 * ng(0) + 4 * ng(1) + 4 * ng(2)); tbest = std::max(tbest, tlow);
        printf("%s %4d phi=%.6e |g|=%.2e t_low=%.5f (best %.5f) t_up=%.5f (%.5f without the gradient term) lam L1 %.3e L2 %.3e L3 %.3e L4 %.3e | phi L1 %.2e L2 %.2e L3 %.2e L4 %.2e | neg %d %d %d (%d %d %d) %d small %d | k %d err %.0e step %.2g ev %d eval %.2fs t=%.0f\n", tag, it, f, gn, tlow, tbest, p.t - (2 * f - gy) / p.gt, p.t - 2 * f / p.gt, p.lamc[0], p.lamc[1], p.lamc[2], p.lamc[3], p.phic[0], p.phic[1], p.phic[2], p.phic[3], c[0], c[1], c[2], c[3], c[4], c[5], c[6], cs, p.st[0].k, p.st[0].err, step, p.evals, p.tsolve, now() - t0); fflush(stdout); };
    double f = p.eval(x, g); report("init", 0, f, 0); if (A["mode"] == "run") { f = p.eval(x, g); report("init", 0, f, 0); } if (A["mode"] == "describe") { f = p.eval(x, g); report("again", 0, f, 0); describe(p, x, g); return 0; } if (A["mode"] == "count") { f = p.eval(x, g); report("again", 0, f, 0); for (size_t i = 0; i < p.st.size(); ++i) printf("sector %d %d: k %d neg %d nmv %d err %.1e time %.2f lowest %.4e ub %.3f\n", p.B.secs[i].cl, p.B.secs[i].sec, p.st[i].k, p.st[i].nneg, p.st[i].nmv, p.st[i].err, p.st[i].sec, p.st[i].th[0], p.st[i].ub); return 0; }
    std::vector<vd> S, Y; std::vector<double> rho; const size_t mem = std::stoi(A["mem"]); const int iters = std::stoi(A["iters"]); const double tmax = std::stod(A["secs"]); double last = now();
    for (int it = 1; it <= iters && now() - t0 < tmax && f > 0 && *std::min_element(p.lamc.begin(), p.lamc.end()) < 0; ++it) {
        vd q = g; std::vector<double> al(S.size()); for (int i = (int)S.size() - 1; i >= 0; --i) { al[i] = rho[i] * dot(S[i], q); cblas_daxpy((int)q.size(), -al[i], Y[i].data(), 1, q.data(), 1); }
        double ga = S.empty() ? std::min(1.0, f / dot(g, g)) : 1 / (rho.back() * dot(Y.back(), Y.back()));
        cblas_dscal((int)q.size(), ga, q.data(), 1); for (size_t i = 0; i < S.size(); ++i) { double b = rho[i] * dot(Y[i], q); cblas_daxpy((int)q.size(), al[i] - b, S[i].data(), 1, q.data(), 1); }
        double sl = -dot(g, q); if (sl >= 0) { S.clear(); Y.clear(); rho.clear(); q = g; sl = -dot(g, g); }
        double a = 1, fn, lo = 0, hi = 0; vd xn, gn; int tr = 0; for (;; ++tr) { xn = x; cblas_daxpy((int)x.size(), -a, q.data(), 1, xn.data(), 1); p.fmax = tr > 8 ? 1e300 : f + 1e-4 * a * sl; fn = p.eval(xn, gn); p.fmax = 1e300; if (fn == 1e300) { hi = a; a = lo + 0.3 * (a - lo); continue; } double sn = -dot(gn, q); if (tr > 8) break; if (fn > f + 1e-4 * a * sl) { hi = a; double z = -sl * a * a / (2 * (fn - f - sl * a)); a = std::clamp(z, lo + 0.1 * (a - lo), lo + 0.6 * (a - lo)); continue; } if (sn < 0.9 * sl && tr < 4) { lo = a; a = hi > 0 ? 0.5 * (lo + hi) : 2.5 * a; continue; } break; }
        vd ds(x.size()), dy(x.size()); for (size_t i = 0; i < x.size(); ++i) { ds[i] = xn[i] - x[i]; dy[i] = gn[i] - g[i]; } double sy = dot(ds, dy); if (sy > 1e-14 * dot(dy, dy)) { S.push_back(ds); Y.push_back(dy); rho.push_back(1 / sy); if (S.size() > mem) { S.erase(S.begin()); Y.erase(Y.begin()); rho.erase(rho.begin()); } }
        x = xn; g = gn; f = fn; report("it", it, f, a); if (!A["out"].empty() && (now() - last > 60 || f == 0)) { save(A["out"], x); last = now(); }
    }
    if (*std::min_element(p.lamc.begin(), p.lamc.end()) >= 0) printf("all levels above zero at t=%.5f\n", p.t);
    if (!A["out"].empty()) save(A["out"], x);
}
