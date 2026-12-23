// L-BFGS minimisation of phi at couplings t * (g, h). Run from prob98/. Usage: smooth3d --start <p4 checkpoint or "interior"> --t <scale> ...
#include "problem.hpp"
int main(int argc, char** argv) { setvbuf(stdout, nullptr, _IOLBF, 0);
    std::map<std::string, std::string> A{{"g", "0.63"}, {"h", "0.09"}, {"l42", "0"}, {"l43", "0"}, {"start", "p54/start_tmp_h.bin"}, {"t", "1"}, {"mix", "1"}, {"iters", "1000"}, {"secs", "1e9"}, {"mem", "30"}, {"shift", "0"}, {"rtol", "1e-3"}, {"deg", "14"}, {"out", ""}, {"threads", "4"}, {"verbose", "0"}, {"d", "1,1,1,1,1,1,1"}, {"mode", "run"}, {"kmax", "300"}};
    for (int i = 1; i + 1 < argc; i += 2) { assert(A.count(argv[i] + 2)); A[argv[i] + 2] = argv[i + 1]; }
    auto num = [&](const char* k) { return std::stod(A[k]); }; NT = (int)num("threads"); double t0 = now();
    auto S = std::make_unique<Setup>(); S->build(num("l42") > 0, num("l43") > 0); Problem p(*S, num("g"), num("h")); p.t = num("t"); p.eo.shift = num("shift"); p.eo.rtol = num("rtol"); p.eo.deg = (int)num("deg"); p.eo.verbose = (int)num("verbose"); p.eo.kmax = (int)num("kmax"); const size_t N = p.N;
    std::array<double, 7> d; { std::stringstream ss(A["d"]); std::string v; for (double& x : d) { std::getline(ss, v, ','); x = std::stod(v); } } Vd x0 = p.interior(d), x = x0;
    if (A["start"] != "interior") {
        double c; Vd q = load_p4(A["start"], c); assert(q.size() == N); if (!S->l42) fold(*S, q, S->U2D, S->MH2D); if (!S->l43) { fold(*S, q, S->UH3D, S->MH3D); fold(*S, q, S->UV3D, S->MV); } x = p.from_params(q);
        double m = num("mix"); for (size_t i = 0; i < N; ++i) x[i] = m * x[i] + (1 - m) * x0[i];
    }
    { Vd q(N); for (size_t i = 0; i < N; ++i) q[i] = p.sm[i] * x[i]; Vd r = q; p.P.project(r); double e = 0; for (size_t i = 0; i < N; ++i) if (p.sm[i] > 0) { e = std::max(e, std::abs(q[i] - r[i])); x[i] = r[i] / p.sm[i]; } printf("%d sectors, %zu parameters, projection onto the cancelling operators changes the start by %.1e (%.1f s)\n", p.ns, N, e, now() - t0); }
    printf("couplings (%.6f, %.6f), t = %.5f\n", p.t * p.gd, p.t * p.hd, p.t); t0 = now(); double tbest = 0, tup = 1e9;
    auto report = [&](const char* tag, int it, double f, const Vd& g, double step) {
        double gy = dot(N, g.data(), x.data()), gn = std::sqrt(dot(N, g.data(), g.data())), lo = p.t_low(); tbest = std::max(tbest, lo); tup = p.t - (2 * f - gy) / p.gt; int nn[7] = {}, k = 0; double er = 0; for (int i = 0; i < p.ns; ++i) { nn[p.E.sec[i].cl] += p.st[i].nneg; if (p.st[i].k > k && p.E.sec[i].n > 400) k = p.st[i].k; er = std::max(er, p.st[i].err); }
        printf("%s %4d phi=%.6e |g|=%.2e t_low=%.5f (best %.5f) t_up=%.5f lam", tag, it, f, gn, lo, tbest, tup); for (int c = 0; c < 7; ++c) if (p.lamc[c] < 1e8) printf(" %s %+.2e", CLN[c], p.lamc[c]); printf(" | phi"); for (int c = 0; c < 7; ++c) if (p.lamc[c] < 1e8) printf(" %.2e", p.phic[c]); printf(" | neg"); for (int c = 0; c < 7; ++c) if (p.lamc[c] < 1e8) printf(" %d", nn[c]); printf(" | k %d err %.0e skip %d step %.2g ev %d eval %.1fs t=%.0f %.1fGB\n", k, er, p.skipped, step, p.evals, p.secs, now() - t0, rss_gb()); };
    Vd g; double f = p.eval(x, g, true); report("init", 0, f, g, 0);
    if (A["mode"] == "eval") { f = p.eval(x, g, true); report("again", 0, f, g, 0); for (int i = 0; i < p.ns; ++i) if (p.st[i].th[0] < 2e-3 || p.E.sec[i].cl < 3) printf("%-14s n %6d k %3d neg %3d lowest %+.6e err %.0e time %.1f\n", p.E.sec[i].name.c_str(), p.E.sec[i].n, p.st[i].k, p.st[i].nneg, p.st[i].th[0], p.st[i].err, p.st[i].sec); return 0; }
    auto save = [&] { if (!A["out"].empty()) save_p4(A["out"], p.params(x), p.t); }; std::vector<Vd> Sv, Yv; Vd rho; const size_t mem = (size_t)num("mem"); const int iters = (int)num("iters"); double last = now(); const int n = (int)N;
    for (int it = 1; it <= iters && now() - t0 < num("secs") && f > 0; ++it) {
        Vd q = g, al(Sv.size()); for (int i = (int)Sv.size() - 1; i >= 0; --i) { al[i] = rho[i] * dot(N, Sv[i].data(), q.data()); cblas_daxpy(n, -al[i], Yv[i].data(), 1, q.data(), 1); }
        if (!Sv.empty()) cblas_dscal(n, 1 / (rho.back() * dot(N, Yv.back().data(), Yv.back().data())), q.data(), 1); for (size_t i = 0; i < Sv.size(); ++i) { double b = rho[i] * dot(N, Yv[i].data(), q.data()); cblas_daxpy(n, al[i] - b, Sv[i].data(), 1, q.data(), 1); }
        double sl = -dot(N, g.data(), q.data()); if (sl >= 0) { Sv.clear(); Yv.clear(); rho.clear(); q = g; sl = -dot(N, g.data(), g.data()); }
        double a = 1, fn, lo = 0, hi = 0; Vd xn, gn; for (int tr = 0;; ++tr) { xn = x; cblas_daxpy(n, -a, q.data(), 1, xn.data(), 1); fn = p.eval(xn, gn); if (fn == 0 && p.skipped) fn = p.eval(xn, gn, true); double sn = -dot(N, gn.data(), q.data()); if (tr > 8) break; if (fn > f + 1e-4 * a * sl) { hi = a; double z = -sl * a * a / (2 * (fn - f - sl * a)); a = std::clamp(z, lo + 0.1 * (a - lo), lo + 0.6 * (a - lo)); continue; } if (sn < 0.9 * sl && tr < 4) { lo = a; a = hi > 0 ? 0.5 * (lo + hi) : 2.5 * a; continue; } break; }
        Vd ds(N), dy(N); for (size_t i = 0; i < N; ++i) { ds[i] = xn[i] - x[i]; dy[i] = gn[i] - g[i]; } double sy = dot(N, ds.data(), dy.data()); if (sy > 1e-14 * dot(N, dy.data(), dy.data())) { Sv.push_back(ds); Yv.push_back(dy); rho.push_back(1 / sy); if (Sv.size() > mem) { Sv.erase(Sv.begin()); Yv.erase(Yv.begin()); rho.erase(rho.begin()); } }
        x = xn; g = gn; f = fn; report("it", it, f, g, a); if (now() - last > 120 || f == 0) { save(); last = now(); }
    }
    save(); printf("end t=%.5f couplings (%.6f, %.6f) phi=%.6e best t_low %.5f wall %.0f s\n", p.t, p.t * p.gd, p.t * p.hd, f, tbest, now() - t0);
}
