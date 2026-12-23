// Outer loop of the spectral bundle method and command line (included by phase50_main.hpp).
struct LoopOpt { int iters = 1, inner = 150; double mu = 8, window = 2e-3, gap = 0.1; std::string out, out49, state; bool verbose = false; Vd scan; bool scale = true; double clip = 0.05, tmin = 1e-5; int rounds = 3; };

static void report(const Engine& E, const std::vector<SecState>& st) {
    double mn[7], rs[7], sc[7]; std::fill_n(mn, 7, 1e300); std::fill_n(rs, 7, 0.0); std::fill_n(sc, 7, 0.0);
    for (size_t i = 0; i < st.size(); ++i) { int c = E.sec[i].cl; if (st[i].lam < mn[c]) { mn[c] = st[i].lam; rs[c] = st[i].res; } sc[c] += st[i].sec; }
    printf("   "); for (int c = 0; c < 7; ++c) printf(" %s %+.4e(%.0e,%.0fs)", CLN[c], mn[c], rs[c], sc[c]); printf("\n   ");
    for (size_t i = 0; i < st.size(); ++i) if (E.sec[i].cl == 0) printf(" %s %+.4e", E.sec[i].name.c_str(), st[i].lam);
    printf("\n");
}

// Lowest vectors of every sector, stored so that a restart does not begin from random vectors.
static void save_state(const std::string& path, const Engine& E, const std::vector<SecState>& st) {
    std::ofstream f(path, std::ios::binary); for (size_t i = 0; i < st.size(); ++i) if (E.sec[i].n > 400) { int h[3] = {(int)i, st[i].r, (int)st[i].W.size()}; Vf v(st[i].V.begin(), st[i].V.end()); f.write((char*)h, 12); f.write((char*)&st[i].lam, 8); f.write((char*)v.data(), 4 * v.size()); f.write((char*)st[i].W.data(), 8 * h[2]); }
}
static void load_state(const std::string& path, const Engine& E, std::vector<SecState>& st, EvalOpt& first, const EvalOpt& eo) {
    std::ifstream f(path, std::ios::binary); if (!f.good()) return;
    int h[3]; while (f.read((char*)h, 12)) {
        SecState& x = st[h[0]]; int n = E.sec[h[0]].n; f.read((char*)&x.lam, 8); Vf v((size_t)n * h[1]); f.read((char*)v.data(), 4 * v.size()); x.V.assign(v.begin(), v.end()); x.r = h[1]; x.W.resize(h[2]); f.read((char*)x.W.data(), 8 * h[2]);
        for (int a = 0; a < x.r; ++a) { double* w = &x.V[(size_t)a * n]; for (int rep = 0; rep < 2; ++rep) for (int b = 0; b < a; ++b) cblas_daxpy(n, -dot(n, w, &x.V[(size_t)b * n]), &x.V[(size_t)b * n], 1, w, 1); cblas_dscal(n, 1 / std::sqrt(dot(n, w, w)), w, 1); }
    }
    first = eo; printf("read the lowest vectors from %s\n", path.c_str());
}

// Step penalty per operator family, proportional to the largest |gradient|^2 of the lowest vector over the active sectors.
static void set_metric(ParamSet& P, const Vd& base, std::vector<Red>& R, const std::vector<SecState>& st, double clip, bool verbose) {
    std::vector<double> k(P.F.size(), 0.0), kc(P.C.size(), 0.0); double top = 0; std::mutex mu;
    pfor((int)R.size(), [&](int q) {
        Red& r = R[q]; const auto& x = st[r.sec]; if (x.W.empty() && x.lam > x.fref + 5e-4) return;
        std::map<int, double> g, gc;
        Vf W(r.r * r.r, 0.0f); W[0] = 1; for (auto& e : r.ents) { e.adj(W, r.r); double t = 0; for (float v : e.G) t += double(v) * v; for (auto [f, c] : *e.fams) g[f] += c * c * t / P.F[f].met[e.S]; }
        for (auto& [fl, A] : r.scal) for (auto [j, c] : *fl) gc[j] += std::abs(c * A[0]);
        std::lock_guard<std::mutex> lk(mu); for (auto [f, v] : g) k[f] = std::max(k[f], v); for (auto [j, v] : gc) kc[j] = std::max(kc[j], v * v / P.C[j].met);
    });
    for (size_t f = 0; f < k.size(); ++f) if (!P.F[f].frozen) top = std::max(top, k[f]);
    P.imet = base; if (verbose) printf("      step penalty:");
    auto rel = [&](double v) { return std::clamp(v / top, clip, 1.0); };
    for (size_t f = 0; f < k.size(); ++f) if (!P.F[f].frozen) { double c = rel(k[f]); if (verbose) printf(" %s %.2g", P.F[f].name.c_str(), c); for (int S = 0; S <= P.F[f].sp->Smax; ++S) { size_t m2 = (size_t)P.F[f].sp->mult[S] * P.F[f].sp->mult[S]; for (size_t i = 0; i < m2; ++i) P.imet[P.F[f].off[S] + i] /= c; } }
    for (size_t j = 0; j < kc.size(); ++j) if (!P.C[j].frozen) { double c = rel(kc[j]); if (verbose && P.C[j].name.find(".QQ") == std::string::npos) printf(" %s %.2g", P.C[j].name.c_str(), c); P.imet[P.C[j].off] /= c; }
    if (verbose) printf("\n");
}

static void optimize(Setup& s, Vd p, const LoopOpt& o, EvalOpt eo) {
    Engine& E = s.E; const ParamSet& P = E.P; const Vd base = P.imet; int ns = (int)E.sec.size(); std::vector<SecState> st(ns); double t0 = now(), mu = o.mu;
    EvalOpt first = eo; first.depth = 0; first.krylov = {130, 60, 60, 40, 40, 40, 40};
    if (!o.state.empty()) load_state(o.state, E, st, first, eo);
    double f = evaluate(E, p, st, first, 1); Vd pc = p, dp; bool serious = true; std::vector<Agg> agg;
    printf("start: f_c %+.6e  (%.1f s, %.2f GB)\n", f, now() - t0, rss_gb()); report(E, st); if (!o.state.empty()) save_state(o.state, E, st);
    // L1 and the large L4_3D sectors dominate the evaluation time; the other clusters are re-evaluated within an iteration.
    std::vector<char> cheap(ns), rest(ns); for (int i = 0; i < ns; ++i) { cheap[i] = E.sec[i].cl != 0 && E.sec[i].cl != 6; rest[i] = !cheap[i]; }
    for (int it = 1; it <= o.iters; ++it) {
        double t1 = now(), tb = 0, ts = 0, te = 0, ft = 0; std::vector<Red> R; for (auto& x : st) x.fref = f;
        auto active = [&](int i) { return st[i].lam < f + o.window || !st[i].W.empty(); };
        auto build = [&](size_t j0, bool at_trial) { // reduced sectors R[j0..]; Theta is referred to the centre
            double c0 = now(); std::vector<int> ord(R.size() - j0); std::iota(ord.begin(), ord.end(), (int)j0); std::sort(ord.begin(), ord.end(), [&](int a, int b) { return E.sec[R[a].sec].n > E.sec[R[b].sec].n; });
            pfor((int)ord.size(), [&](int q) { Red& r = R[ord[q]]; const SecState& x = st[r.sec]; r.r = x.r; r.V = x.V; r.Theta = x.Th; r.W = x.W; build_red(E, r); });
            if (at_trial) { Model M(P, R); for (size_t j = 0; j < j0; ++j) M.on[j] = 0; auto D = M.forward(dp); for (size_t j = j0; j < R.size(); ++j) cblas_daxpy((int)D[j].size(), -1.0, D[j].data(), 1, R[j].Theta.data(), 1); }
            tb += now() - c0;
        };
        auto keep_weights = [&](const InnerResult& in) { for (size_t j = 0; j < R.size(); ++j) { SecState& x = st[R[j].sec]; double tr = 0; for (int a = 0; a < x.r; ++a) tr += in.W[j][a * x.r + a]; if (tr > 1e-7) x.W = in.W[j]; else x.W.clear(); } };
        for (int i = 0; i < ns; ++i) if (active(i)) { R.emplace_back(); R.back().sec = i; }
        build(0, !serious);
        double fl = f; for (auto& r : R) { Vd A = r.Theta, w; eigh(r.r, A, w); fl = std::min(fl, w[0]); }
        if (fl < f - 1e-9) { printf("    f_c at the centre corrected by %.2e\n", fl - f); f = fl; }
        if (!o.scan.empty()) { // upper bounds on f_c(p) from the same model with weaker and weaker step penalty
            Model M(P, R); Vd y0;
            for (double m : o.scan) {
                double t2 = now(); InnerResult in = solve_inner(M, agg, m, f, o.inner, 0.03, o.tmin, y0.empty() ? nullptr : &y0, o.verbose); y0 = in.dp;
                printf("scan mu %-8g f(p) <= %+.6e + %g |p-p_c|^2   model maximum found %+.6e at |step| %.4f, %d steps (%.0f s)\n", m, in.dual, m / 2, in.model, std::sqrt(in.step2), in.iters, now() - t2);
            }
            return;
        }
        if (o.scale && it % 4 == 1) set_metric(E.P, base, R, st, o.clip, o.verbose);
        if (o.verbose) { std::map<std::pair<int, int>, size_t> h; for (auto& r : R) for (auto& e : r.ents) h[{E.sec[r.sec].cl, E.sec[r.sec].n > 400}] += e.size(); printf("     "); for (auto& [k, v] : h) printf(" %s %s %.0f MB,", CLN[k.first], k.second ? "large" : "small", v * 4e-6); printf("\n"); }
        InnerResult in; int steps = 0, round = 0; double fc = 0;
        for (;; ++round) {
            double c0 = now(); { Model M(P, R); in = solve_inner(M, agg, mu, f, round ? o.inner / 2 : o.inner, o.gap, o.tmin, round ? &dp : nullptr, o.verbose); } steps += in.iters; dp = in.dp; keep_weights(in);
            ts += now() - c0; c0 = now(); p = pc; cblas_daxpy((int)P.N, 1.0, dp.data(), 1, p.data(), 1); fc = evaluate(E, p, st, eo, 100 * it + round, &cheap); te += now() - c0;
            if (round == o.rounds || fc > in.model - 0.4 * (in.model - f)) break;
            size_t n1 = 0; for (size_t j = 0; j < R.size(); ++j) if (!cheap[R[j].sec]) { if (n1 != j) R[n1] = std::move(R[j]); ++n1; }
            R.resize(n1); for (int i = 0; i < ns; ++i) if (cheap[i] && active(i)) { R.emplace_back(); R.back().sec = i; }
            build(n1, true);
        }
        size_t nr = 0, nx = 0; for (auto& r : R) { nr += r.r; for (auto& e : r.ents) nx += e.size(); }
        R.clear(); double c0 = now(); ft = std::min(fc, evaluate(E, p, st, eo, 100 * it + 99, &rest)); te += now() - c0;
        std::vector<Agg> na; na.push_back({in.e, in.g}); for (size_t j = 0; j < agg.size() && na.size() < 4; ++j) if (in.a[j] > 1e-3) na.push_back(agg[j]);
        agg = std::move(na); double gain = ft - f, pred = in.model - f; serious = gain > 0.1 * pred;
        printf("it %3d %s f_trial %+.6e f_c %+.6e model %+.6e bound %+.6e ratio %+.2f mu %.3g |step| %.3g steps %d rounds %d | build %.1f inner %.1f eval %.1f total %.1f s, blocks %zu/%zu MB, %.2f GB, t %.0f\n", it, serious ? "SER" : "nul", ft, serious ? ft : f, in.model, in.dual, gain / pred, mu, std::sqrt(in.step2), steps, round + 1, tb, ts, te, now() - t1, nr, nx * 4 / 1000000, rss_gb(), now() - t0);
        report(E, st);
        if (serious) {
            pc = p; f = ft; for (auto& a : agg) a.e += dot(P.N, a.g.data(), dp.data());
            save50(o.out, s, pc, f); if (!o.state.empty()) save_state(o.state, E, st); if (!o.out49.empty() && !s.het) to49(s, pc, f, o.out49);
            if (gain > 0.5 * pred) mu *= 0.6;
        } else mu *= gain < 0 ? 1.6 : 1.25;
    }
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> a; for (int i = 1; i < argc; ++i) { std::string k = argv[i]; bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0; a[k] = val ? argv[++i] : "1"; }
    auto num = [&](const char* k, double d) { return a.count(k) ? std::stod(a[k]) : d; };
    NT = (int)num("--threads", 10); double t0 = now(); setvbuf(stdout, nullptr, _IOLBF, 0);
    auto s = std::make_unique<Setup>(); bool het = a.count("--het"), loaded_het = false; s->build(false); printf("built 7 clusters: %zu sectors, %zu parameters, %zu operators (%.1f s, %.2f GB)\n", s->E.sec.size(), s->E.P.N, s->E.ops.size(), now() - t0, rss_gb());
    if (a.count("--test-sum")) { if (het) { s = std::make_unique<Setup>(); s->build(true); } test_sum(*s); return 0; }
    if (a.count("--test-ref")) { test_ref(*s, a["--test-ref"], "p4/ref_mv.bin"); return 0; }
    double fc = 0; Vd p;
    if (a.count("--resume")) {
        std::ifstream f(a["--resume"], std::ios::binary); assert(f.good()); uint64_t h[2]; f.read((char*)h, 16); f.read((char*)&fc, 8); p.resize(h[1]); f.read((char*)p.data(), 8 * h[1]); assert(f.good());
        loaded_het = h[0] == 1; assert(!loaded_het || het);
    } else p = from49(*s, a["--from49"], fc);
    if (het) {
        auto s2 = std::make_unique<Setup>(); s2->build(true); printf("12 states on the central plaquettes of L4_2D: %zu sectors, %zu parameters (%.1f s, %.2f GB)\n", s2->E.sec.size(), s2->E.P.N, now() - t0, rss_gb());
        if (!loaded_het) p = to_het(*s, p, *s2);
        s = std::move(s2);
    }
    Engine& E = s->E; assert(p.size() == E.P.N);
    {
        Vd q = p; E.P.project(q); for (size_t i = 0; i < p.size(); ++i) if (E.P.imet[i] == 0) q[i] = p[i];
        double d = 0; for (size_t i = 0; i < p.size(); ++i) d += (p[i] - q[i]) * (p[i] - q[i]);
        printf("loaded parameters: recorded f_c %+.6e, distance to the symmetric subspace %.2e\n", fc, std::sqrt(d)); p = q;
    }
    double dm = dimer_check(E, p); printf("dimer state check: largest |H phi| %.2e\n", dm); assert(dm < 1e-10);
    if (a.count("--test-grad")) { test_grad(*s, p, (int)num("--test-grad", 40)); return 0; }
    EvalOpt eo; eo.depth = (int)num("--depth", 1);
    auto list = [&](const char* k, std::array<int, 7>& v) { if (a.count(k)) { std::stringstream ss(a[k]); std::string t; for (int c = 0; c < 7 && std::getline(ss, t, ','); ++c) v[c] = std::stoi(t); } };
    list("--ritz", eo.m); list("--krylov", eo.krylov); list("--block", eo.block);
    if (a.count("--eval")) {
        std::vector<SecState> st(E.sec.size()); eo.depth = 0; if (!a.count("--krylov")) eo.krylov = {130, 60, 60, 40, 40, 40, 40}; double t1 = now(); double f = evaluate(E, p, st, eo, 3); printf("f_c %+.10e (%.1f s, %.2f GB)\n", f, now() - t1, rss_gb()); report(E, st);
        std::vector<int> o(st.size()); std::iota(o.begin(), o.end(), 0); std::sort(o.begin(), o.end(), [&](int x, int y) { return st[x].lam < st[y].lam; });
        int cnt[7] = {}; for (int i = 0; i < (int)o.size(); ++i) { if (++cnt[E.sec[o[i]].cl] > 8) continue; const SecState& x = st[o[i]]; printf("  %-14s dim %7d min %+.12e residual %.1e, %d within 1e-3\n", E.sec[o[i]].name.c_str(), E.sec[o[i]].n, x.lam, x.res, (int)std::count_if(x.ev.begin(), x.ev.end(), [&](double e) { return e < x.lam + 1e-3; })); }
        return 0;
    }
    LoopOpt lo; lo.iters = (int)num("--iters", 1); lo.mu = num("--mu", 8); lo.window = num("--window", 2e-3); lo.inner = (int)num("--inner", 150); lo.gap = num("--gap", 0.1); lo.verbose = a.count("--verbose"); lo.scale = !a.count("--no-scale"); lo.clip = num("--clip", 0.05); lo.tmin = num("--tmin", 1e-5); lo.rounds = (int)num("--rounds", 3); if (a.count("--scan")) { std::stringstream ss(a["--scan"]); std::string t; while (std::getline(ss, t, ',')) lo.scan.push_back(std::stod(t)); }
    lo.out = a.count("--out") ? a["--out"] : (het ? "p4/phase50_het_best.bin" : "p4/phase50_best.bin"); if (a.count("--out49")) lo.out49 = a["--out49"]; if (a.count("--state")) lo.state = a["--state"];
    optimize(*s, p, lo, eo); return 0;
}
