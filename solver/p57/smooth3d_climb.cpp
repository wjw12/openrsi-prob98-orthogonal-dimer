// L-BFGS minimisation of phi at couplings t * (g, h). Run from prob98/. Usage: smooth3d_climb --start <p4 checkpoint or "interior"> --t <scale> ...
#include "problem.hpp"
int main(int argc, char** argv) { setvbuf(stdout, nullptr, _IOLBF, 0);
    std::map<std::string, std::string> A{{"g", "0.63"}, {"h", "0.09"}, {"l42", "0"}, {"l43", "0"}, {"start", "p54/five/x_t0.9850.bin"}, {"t", "1"}, {"mix", "1"}, {"iters", "1000"}, {"secs", "1e9"}, {"mem", "30"}, {"shift", "0"}, {"rtol", "2e-3"}, {"deg", "30"}, {"out", ""}, {"threads", "4"}, {"verbose", "0"}, {"d", "1,1,1,1,1,1,1"}, {"mode", "run"}, {"climb", ""}, {"dir", ""}, {"step", "1e-5"}, {"extrap", "1"}, {"keep", "1"}, {"prev", ""}, {"secant", "0"}, {"memory", ""}, {"kmax", "400"}, {"wvt", "1"}, {"ws", "1"}, {"c9", "1"}};
    for (int i = 1; i + 1 < argc; i += 2) { assert(A.count(argv[i] + 2)); A[argv[i] + 2] = argv[i + 1]; }
    auto num = [&](const char* k) { return std::stod(A[k]); }; NT = (int)num("threads"); double t0 = now();
    auto S = std::make_unique<Setup>(); S->build(num("l42") > 0, num("l43") > 0, num("wvt") > 0, num("ws") > 0, num("c9") > 0); if (num("c9") == 0) CW[1] = 1; Problem p(*S, num("g"), num("h")); p.t = num("t"); p.eo.shift = num("shift"); p.eo.rtol = num("rtol"); p.eo.deg = (int)num("deg"); p.eo.verbose = (int)num("verbose"); p.eo.kmax = (int)num("kmax"); const size_t N = p.N;
    std::array<double, 7> d; { std::stringstream ss(A["d"]); std::string v; for (double& x : d) { std::getline(ss, v, ','); x = std::stod(v); } } Vd x0 = p.interior(d), x = x0;
    if (A["start"] != "interior") {
        double c; Vd q = load_params(A["start"], c, N); if (!S->l42) fold(*S, q, S->U2D, S->MH2D); if (!S->l43) { fold(*S, q, S->UH3D, S->MH3D); fold(*S, q, S->UV3D, S->MV); } x = p.from_params(q);
        double m = num("mix"); for (size_t i = 0; i < N; ++i) x[i] = m * x[i] + (1 - m) * x0[i];
    }
    { Vd q(N); for (size_t i = 0; i < N; ++i) q[i] = p.sm[i] * x[i]; Vd r = q; p.P.project(r); double e = 0; for (size_t i = 0; i < N; ++i) if (p.sm[i] > 0) { e = std::max(e, std::abs(q[i] - r[i])); x[i] = r[i] / p.sm[i]; } printf("%d sectors, %zu parameters, projection onto the cancelling operators changes the start by %.1e (%.1f s)\n", p.ns, N, e, now() - t0); }
    printf("couplings (%.6f, %.6f), t = %.5f\n", p.t * p.gd, p.t * p.hd, p.t); t0 = now(); double tbest = 0, tup = 1e9;
    auto report = [&](const char* tag, int it, double f, const Vd& g, double step) {
        double gy = dot(N, g.data(), x.data()), gn = std::sqrt(dot(N, g.data(), g.data())), lo = p.t_low(); tbest = std::max(tbest, lo); tup = p.t - (2 * f - gy) / p.gt; int nn[7] = {}, k = 0; double er = 0; for (int i = 0; i < p.ns; ++i) { nn[p.E.sec[i].cl] += p.st[i].nneg; if (p.st[i].k > k && p.E.sec[i].n > 400) k = p.st[i].k; er = std::max(er, p.st[i].err); }
        printf("%s %4d phi=%.6e |g|=%.2e t_low=%.5f (best %.5f) t_up=%.5f (%.5f without the gradient term) lam", tag, it, f, gn, lo, tbest, tup, p.t - 2 * f / p.gt); for (int c = 0; c < 7; ++c) if (p.lamc[c] < 1e8) printf(" %s %+.2e", CLN[c], p.lamc[c]); printf(" | phi"); for (int c = 0; c < 7; ++c) if (p.lamc[c] < 1e8) printf(" %.2e", p.phic[c]); printf(" | neg"); for (int c = 0; c < 7; ++c) if (p.lamc[c] < 1e8) printf(" %d", nn[c]); printf(" | k %d err %.0e skip %d step %.2g ev %d eval %.1fs t=%.0f cpu %.0f %.1fGB\n", k, er, p.skipped, step, p.evals, p.secs, now() - t0, cpu_s(), rss_gb()); };
    Vd g; double f = p.eval(x, g, true); report("init", 0, f, g, 0);
    if (A["mode"] == "eval") { f = p.eval(x, g, true); report("again", 0, f, g, 0); for (int i = 0; i < p.ns; ++i) if (p.st[i].th[0] < 2e-3 || p.E.sec[i].cl < 3) printf("%-14s n %6d k %3d neg %3d lowest %+.6e err %.0e time %.1f\n", p.E.sec[i].name.c_str(), p.E.sec[i].n, p.st[i].k, p.st[i].nneg, p.st[i].th[0], p.st[i].err, p.st[i].sec); return 0; }
    if (A["mode"] == "verify") { // every sector again from random vectors, tight tolerance, larger filter degree
        for (auto& e : p.st) e = EigState(); for (int i = 0; i < p.ns; ++i) p.rng[i].seed(7000 + i); p.eo.rtol = 1e-7; p.eo.deg = 24; p.eo.maxpass = 12; p.eo.kstart = 48; f = p.eval(x, g, true); report("cold", 0, f, g, 0); double mn = 1e9; for (int i = 0; i < p.ns; ++i) mn = std::min(mn, p.st[i].th[0]);
        std::map<int, int> cnt; for (int i = 0; i < p.ns; ++i) { const auto& e = p.st[i]; if (++cnt[p.E.sec[i].cl] <= 5 || e.th[0] < mn + 2e-5) printf("%-14s n %6d lowest %+.9e next %+.3e error %.0e\n", p.E.sec[i].name.c_str(), p.E.sec[i].n, e.th[0], e.th[std::min<size_t>(1, e.th.size() - 1)], e.err); }
        printf("lowest eigenvalue over all %d sectors %+.6e\n", p.ns, mn); return 0; }
    if (A["mode"] == "fd") { // central differences of phi along the gradient of each family, and in t
        std::map<std::string, std::vector<std::pair<size_t, size_t>>> fam; for (auto& q : p.P.F) if (!q.frozen) for (int k = 0; k <= q.sp->Smax; ++k) fam[q.name.substr(0, q.name.find('.'))].emplace_back(q.off[k], (size_t)q.sp->mult[k] * q.sp->mult[k]); for (auto& q : p.P.C) if (!q.frozen) fam[q.name.substr(0, q.name.find('.'))].emplace_back(q.off, 1);
        for (auto& q : p.P.V) if (!q.frozen) for (size_t k = 0; k < q.m.size(); ++k) { fam[q.name].emplace_back(q.diag[k], (size_t)q.m[k] * q.m[k]); if (k + 1 < q.m.size()) fam[q.name].emplace_back(q.up[k], (size_t)q.m[k] * q.m[k + 1]); }
        p.eo.maxpass = 60; p.eval(x, g, true); f = p.eval(x, g); double gt0 = p.gt, h = num("step"); Vd g2, y; report("fd", 0, f, g, 0);
        for (auto& [nm, rg] : fam) { Vd d(N, 0.0); double n2 = 0; for (auto [o, l] : rg) for (size_t j = o; j < o + l; ++j) { d[j] = g[j]; n2 += g[j] * g[j]; } double gn = std::sqrt(n2); if (gn == 0) { printf("%-6s gradient zero\n", nm.c_str()); continue; } double v[2]; for (int k = 0; k < 2; ++k) { y = x; cblas_daxpy((int)N, (k ? -h : h) / gn, d.data(), 1, y.data(), 1); v[k] = p.eval(y, g2); } double fd = (v[0] - v[1]) / (2 * h); printf("%-6s gradient norm %.8e central difference %.8e relative difference %.1e (%.0f s)\n", nm.c_str(), gn, fd, std::abs(fd / gn - 1), now() - t0); }
        double t = p.t; p.t = t + h; double a = p.eval(x, g2); p.t = t - h; double b = p.eval(x, g2); printf("t      derivative    %.8e central difference %.8e\n", gt0, (a - b) / (2 * h)); return 0; }
    auto name = [&] { std::string v = std::to_string(p.t); return A["dir"].empty() ? A["out"] : A["dir"] + "/x_t" + v.substr(0, 6) + ".bin"; }; auto save = [&] { if (!name().empty()) save_p4(name(), p.params(x), p.t); }; std::vector<Vd> Sv, Yv; Vd rho; const size_t mem = (size_t)num("mem"); const int iters = (int)num("iters"); double last = now(); const int n = (int)N;
    auto save_memory = [&] { if (A["dir"].empty()) return; std::ofstream o(A["dir"] + "/memory.bin", std::ios::binary); size_t m = Sv.size(); o.write((char*)&m, 8); for (size_t i = 0; i < m; ++i) { o.write((char*)&rho[i], 8); o.write((char*)Sv[i].data(), 8 * N); o.write((char*)Yv[i].data(), 8 * N); } };
    if (!A["memory"].empty()) { std::ifstream f(A["memory"], std::ios::binary); size_t m; f.read((char*)&m, 8); Sv.assign(m, Vd(N)); Yv = Sv; rho.resize(m); for (size_t i = 0; i < m; ++i) { f.read((char*)&rho[i], 8); f.read((char*)Sv[i].data(), 8 * N); f.read((char*)Yv[i].data(), 8 * N); } }
    auto psd = [&] { double m = 1e9; for (double v : p.lamc) m = std::min(m, v); return m >= 0; }; // all sectors non-negative; with a shift phi may still be positive
    std::stringstream list(A["climb"]); std::string next; Vd xprev; double tprev = 0; if (!A["prev"].empty()) { Vd q = load_params(A["prev"], tprev, N); xprev = p.from_params(q); }
    for (;;) { // one pass per scale in --climb
    int failed = 0; for (int it = 1; it <= iters && now() - t0 < num("secs") && !psd(); ++it) {
        Vd q = g, al(Sv.size()); for (int i = (int)Sv.size() - 1; i >= 0; --i) { al[i] = rho[i] * dot(N, Sv[i].data(), q.data()); cblas_daxpy(n, -al[i], Yv[i].data(), 1, q.data(), 1); }
        if (!Sv.empty()) cblas_dscal(n, 1 / (rho.back() * dot(N, Yv.back().data(), Yv.back().data())), q.data(), 1); for (size_t i = 0; i < Sv.size(); ++i) { double b = rho[i] * dot(N, Yv[i].data(), q.data()); cblas_daxpy(n, al[i] - b, Sv[i].data(), 1, q.data(), 1); }
        double sl = -dot(N, g.data(), q.data()); if (sl >= 0) { Sv.clear(); Yv.clear(); rho.clear(); q = g; sl = -dot(N, g.data(), g.data()); }
        double a = Sv.empty() ? 0.02 : 1, fn, lo = 0, hi = 0; Vd xn, gn; const auto st0 = p.st; const Vd mv0 = p.moved; const Vi seen = p.done; bool hidden = false; int tr = 0;
        for (;; ++tr) {
            if (tr) { p.st = st0; p.moved = mv0; p.xl = x; } if (tr > 8) break; xn = x; cblas_daxpy(n, -a, q.data(), 1, xn.data(), 1); if (getenv("TIMES")) printf("  trial step %.3g\n", a);
            fn = p.eval(xn, gn, false, f); if (fn != INFINITY && p.skipped && psd()) fn = p.eval(xn, gn, true);
            if (fn > f) { hidden = p.trig >= 0 && !seen[p.trig]; for (int i = 0; i < p.ns; ++i) hidden |= p.done[i] && !seen[i] && p.st[i].nneg > 0; if (hidden) break; } // a block that was not evaluated at x is negative: phi(x) has to be computed again
            if (fn == INFINITY) { hi = a; a = lo + 0.25 * (a - lo); continue; } double sn = -dot(N, gn.data(), q.data());
            if (fn > f + 1e-4 * a * sl) { hi = a; double z = -sl * a * a / (2 * (fn - f - sl * a)); a = std::clamp(z, lo + 0.1 * (a - lo), lo + 0.6 * (a - lo)); continue; } if (sn < 0.9 * sl && tr < 4) { lo = a; a = hi > 0 ? 0.5 * (lo + hi) : 2.5 * a; continue; } break; }
        if (hidden || tr > 8) { if (!hidden) { Sv.clear(); Yv.clear(); rho.clear(); if (++failed > 3) break; } p.st = st0; p.moved = mv0; f = p.eval(x, g, true); report(hidden ? "again" : "reset", it, f, g, a); continue; } failed = 0;
        Vd ds(N), dy(N); for (size_t i = 0; i < N; ++i) { ds[i] = xn[i] - x[i]; dy[i] = gn[i] - g[i]; } double sy = dot(N, ds.data(), dy.data()); if (sy > 1e-14 * dot(N, dy.data(), dy.data())) { Sv.push_back(ds); Yv.push_back(dy); rho.push_back(1 / sy); if (Sv.size() > mem) { Sv.erase(Sv.begin()); Yv.erase(Yv.begin()); rho.erase(rho.begin()); } }
        x = xn; g = gn; f = fn; report("it", it, f, g, a); if (now() - last > 120 || psd()) { save(); save_memory(); last = now(); }
    }
    save(); printf("end t=%.5f %s couplings (%.6f, %.6f) phi=%.6e best t_low %.5f wall %.0f s\n", p.t, psd() ? "PSD" : "not PSD", p.t * p.gd, p.t * p.hd, f, tbest, now() - t0);
    if (!psd() || !std::getline(list, next, ',')) break;
    // start at the next scale: either the interior-point extrapolation or the line through the last two solutions, whichever has the smaller phi
    double t1 = p.t, t2 = std::stod(next), m = t2 / t1; Vd xa(N), xb = x; for (size_t i = 0; i < N; ++i) xa[i] = m * x[i] + (1 - m) * x0[i]; t0 = now(); tbest = 0; p.t = t2; Vd ga; double fa = p.eval(xa, ga, true); report("line", 0, fa, ga, m);
    if (!xprev.empty() && num("secant") > 0) { double q = (t2 - t1) / (t1 - tprev); for (size_t i = 0; i < N; ++i) xb[i] = x[i] + q * (x[i] - xprev[i]); f = p.eval(xb, g, true); report("sec", 0, f, g, q); } else f = 1e300;
    xprev = x; tprev = t1; if (fa < f) { x = xa; g = ga; f = f == 1e300 ? fa : p.eval(x, g, true); } else x = xb; if (num("keep") == 0) { Sv.clear(); Yv.clear(); rho.clear(); } report("init", 0, f, g, 0);
    }
}
