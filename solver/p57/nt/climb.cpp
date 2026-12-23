// Finds y with all blocks H_i(y, t) >= 0 by successive minimisation of the convex model of model.hpp with preconditioned L-BFGS. Run from prob98/.
// --climb: further values of t after the first is solved. --nu > 0: t is a variable and phi(y, t) - nu t is minimised, which leads to the largest feasible t.
#include "model.hpp"
int main(int argc, char** argv) { setvbuf(stdout, nullptr, _IOLBF, 0);
    std::map<std::string, std::string> A{{"start", ""}, {"states", ""}, {"t", "0.99"}, {"climb", ""}, {"shift", "1e-5"}, {"rtol", "2e-3"}, {"threads", "4"}, {"mem", "60"}, {"guard", "0.25"}, {"inner", "8"}, {"maxinner", "80"}, {"outer", "1000"}, {"secs", "1e9"}, {"size", "1"}, {"dir", ""}, {"mix", "1"}, {"nu", "0"}, {"st", "1e-3"}, {"floor", "1e-4"}, {"lift", "5e-5"}, {"verbose", "0"}};
    for (int i = 1; i + 1 < argc; i += 2) { assert(A.count(argv[i] + 2)); A[argv[i] + 2] = argv[i + 1]; } auto num = [&](const char* k) { return std::stod(A[k]); }; NT = (int)num("threads");
    Setup S; S.build(false, false); Problem p(S, 0.63, 0.09); p.t = num("t"); p.eo.shift = num("shift"); p.eo.rtol = num("rtol"); p.eo.guard = num("guard"); const double nu = num("nu"), fl = num("floor"), mix = num("mix"); double c; Vd x = p.from_params(load_params(A["start"], c, p.N)), g, gy; const size_t N = p.N; const Vd x0 = p.interior({1, 1, 1, 1, 1, 1, 1}); for (size_t i = 0; i < N; ++i) x[i] = mix * x[i] + (1 - mix) * x0[i]; if (!A["states"].empty()) p.load_states(A["states"]);
    const double tb = p.t, t0 = now(); double f = 0; // f: value of phi - nu (t - tb)
    auto value = [&](const Vd& y, Vd& q, bool full, double fmax) { double v = p.eval(y, q, full, fmax); if (v == INFINITY) return v; q.push_back(nu > 0 ? num("st") * (p.gt - nu) : 0.0); return v - nu * (p.t - tb); };
    auto low = [&] { double m = 1e9; for (double v : p.lamc) m = std::min(m, v); return m; };
    auto line = [&](const char* tag, int it, double phi, double gn, const char* more) { int nn[5] = {}; for (int i = 0; i < p.ns; ++i) nn[p.E.sec[i].cl] += p.st[i].nneg; printf("%s %3d t=%.6f phi=%.6e |g|=%.2e t_up=%.5f lam", tag, it, p.t, phi, gn, p.t - 2 * phi / p.gt); for (int c = 0; c < 5; ++c) printf(" %+.2e", p.lamc[c]); printf(" | phi"); for (int c = 0; c < 5; ++c) printf(" %.2e", p.phic[c]); printf(" | neg"); for (int n : nn) printf(" %d", n); printf(" | %s skip %d eval %.1fs t=%.0f cpu %.0f %.1fGB\n", more, p.skipped, p.secs, now() - t0, cpu_s(), rss_gb()); };
    auto norm = [&](const Vd& v) { return std::sqrt(dot(N, v.data(), v.data())); }; auto phi = [&](double v) { return v + nu * (p.t - tb); };
    auto save = [&] { if (!A["dir"].empty()) save_p4(A["dir"] + "/x_t" + (nu > 0 ? "free" : std::to_string(p.t).substr(0, 6)) + ".bin", p.params(x), p.t); };
    std::stringstream list(A["climb"]); std::string next; Model M(p); M.size = num("size"); M.st = nu > 0 ? num("st") : 0; Lbfgs L; L.mem = (size_t)num("mem"); Precond H0; if (fl > 0) L.H0 = &H0; int inner = (int)num("inner"); double wall = now();
    f = value(x, g, false, 1e300); line("init", 0, phi(f), norm(g), "");
    for (;;) {
        std::vector<EigState> st = p.st; bool solved = false; if (low() < 0 || nu > 0) M.build(x, st);
        for (int it = 1; it <= num("outer") && now() - t0 < num("secs"); ++it) {
            if (nu == 0 && low() >= 0) { f = value(x, g, true, 1e300); st = p.st; line("full", it, phi(f), norm(g), ""); if (low() >= 0) { solved = true; break; } M.keep(nullptr); M.build(x, st); }
            if (fl > 0) H0.build(p, st, M.w, fl, num("lift")); Vd d(N + 1, 0.0), gm; M.secs = 0; M.count = 0; const double t1 = now(), told = p.t; auto fun = [&](const Vd& y, Vd& q) { double v = M.eval(y, q); q[N] -= nu * M.st; return v - nu * (p.t + M.st * y[N] - tb); };
            double fm = fun(d, gm); const double f0 = fm; L.run(fun, d, fm, gm, inner, [&](int, const Vd&, double, const Vd&) { return true; }); const double tin = now() - t1; std::array<double, 5> mc{}; for (auto& b : M.B) mc[p.E.sec[b.sec].cl] += b.f;
            Vd y = x; cblas_daxpy((int)N, 1.0, d.data(), 1, y.data(), 1); p.t = told + M.st * d[N]; M.predict(p.st); const double fy = value(y, gy, false, 1.05 * phi(f)), ratio = (f - fy) / (f0 - fm);
            if (num("verbose") > 0) for (auto& b : M.B) if (b.n > 1000 && p.done[b.sec]) printf("  %-9s K %3d k %3d w %.2e top %.1e model %.3e exact %.3e neg %d/%d lowest %.2e/%.2e\n", p.E.sec[b.sec].name.c_str(), b.K, b.k, b.w, b.lam[b.K - 1], b.f, p.ph[b.sec], b.r, p.st[b.sec].nneg, b.lam[0], p.st[b.sec].th[0]);
            M.adapt(); char s[400]; snprintf(s, 400, "model %.4e by cluster %.2e %.2e %.2e %.2e %.2e ratio %.2f |d| %.1e, %d products %.0fs build %.0fs", phi(fm), mc[0], mc[1], mc[2], mc[3], mc[4], ratio, norm(d), M.count, tin, M.tbuild); M.tbuild = 0;
            const bool ok = ratio > 0.05; if (fy == INFINITY) printf("stop %3d %s\n", it, s); else line(ok ? "step" : "null", it, phi(fy), norm(gy), s);
            if (ok) { M.keep(nullptr); x = y; f = fy; g = gy; st = p.st; if (now() - wall > 60) save(), wall = now(); } else { p.t = told; M.keep(&p.st); } if (ok && nu == 0 && low() >= 0) continue; M.build(x, st);
            if (ratio < 0.3) inner = std::max(5, inner / 2); else if (ratio > 0.6) inner = std::min((int)num("maxinner"), ratio > 0.85 ? 2 * inner : inner * 4 / 3);
        }
        save(); printf("end t=%.6f %s phi=%.6e wall %.0f s\n", p.t, solved ? "all blocks non-negative" : "not solved", phi(f), now() - t0); if (!solved || !std::getline(list, next, ',')) break;
        const double m = std::stod(next) / p.t; for (size_t i = 0; i < N; ++i) x[i] = m * x[i] + (1 - m) * x0[i]; p.t = std::stod(next); f = value(x, g, false, 1e300); line("next", 0, phi(f), norm(g), ""); M.keep(nullptr); inner = (int)num("inner");
    }
}
