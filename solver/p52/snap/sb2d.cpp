// Spectral bundle method (Helmberg-Rendl) for E = sum_c w_c min(0, lambda_min(H_c)) or f = min_c lambda_min(H_c).
// Model of cluster c: minimum of tr(rho H_c(x)) over rho = V S V' + a * aggregate, S >= 0, a >= 0, trace <= w_c.
#include "feat.hpp"
static const double CW[4] = {1.0, 0.5, 0.25, 0.5};
static double secs() { static auto t0 = std::chrono::steady_clock::now(); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
template <class F> static void par(int n, F&& f, int nt = 3) { // Mat256 lives on the stack, so the threads need more than the 512 kB default
    struct C { std::atomic<int> k{0}; int n; std::remove_reference_t<F>* f; } c; c.n = n; c.f = &f; auto body = [](void* q) -> void* { auto& c = *(C*)q; for (int j; (j = c.k++) < c.n;) (*c.f)(j); return nullptr; };
    pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at, 64 << 20); std::vector<pthread_t> t(nt); for (auto& x : t) pthread_create(&x, &at, body, &c); for (auto& x : t) pthread_join(x, nullptr);
}
static std::array<double, 4> mins(const std::vector<Ritz>& r) { std::array<double, 4> m; m.fill(1e9); for (auto& x : r) m[x.cl] = std::min(m[x.cl], x.ev); return m; }
static double Eof(const std::array<double, 4>& m) { double e = 0; for (int c = 0; c < 4; ++c) e += CW[c] * std::min(0.0, m[c]); return e; }
static double fof(const std::array<double, 4>& m) { return std::min(0.0, *std::min_element(m.begin(), m.end())); }
static double fdot(const float* a, const double* b, size_t n) { double s = 0; for (size_t i = 0; i < n; ++i) s += (double)a[i] * b[i]; return s; }

struct Blk { int cl, sec, sub; std::vector<Feat> v; std::vector<vf> g; vd c; vd S; int r() const { return (int)v.size(); } }; // g, c over pairs i <= j in row order
static size_t tri(int r) { return (size_t)r * (r + 1) / 2; }
static int pid(int i, int j, int r) { if (i > j) std::swap(i, j); return i * r - i * (i - 1) / 2 + (j - i); }

// min t.s + s'Qs/2 over the product of PSD blocks and nonnegative scalars, traces of each group at most w: primal barrier with Newton steps
struct Cone { std::vector<int> r, grp; int na; std::vector<int> agrp; vd w; };
static vd solve_qsdp(const Cone& K, const vd& t, const vd& Q, double tau_end) {
    int n = (int)t.size(), nb = (int)K.r.size(), G = (int)K.w.size(); vd s(n, 0.0); std::vector<int> cnt(G, 1); const double r2 = std::sqrt(2.0);
    for (int b = 0; b < nb; ++b) cnt[K.grp[b]] += K.r[b]; for (int a = 0; a < K.na; ++a) cnt[K.agrp[a]]++;
    std::vector<int> off(nb + 1, 0); for (int b = 0; b < nb; ++b) { off[b + 1] = off[b] + (int)tri(K.r[b]); for (int i = 0; i < K.r[b]; ++i) s[off[b] + pid(i, i, K.r[b])] = K.w[K.grp[b]] / cnt[K.grp[b]]; }
    for (int a = 0; a < K.na; ++a) s[off[nb] + a] = K.w[K.agrp[a]] / cnt[K.agrp[a]];
    vd tr(n, 0.0); std::vector<int> tg(n, -1); for (int b = 0; b < nb; ++b) for (int i = 0; i < K.r[b]; ++i) { int k = off[b] + pid(i, i, K.r[b]); tr[k] = 1; tg[k] = K.grp[b]; } for (int a = 0; a < K.na; ++a) { tr[off[nb] + a] = 1; tg[off[nb] + a] = K.agrp[a]; }
    auto val = [&](const vd& x, double tau, bool& ok) { ok = true; vd q(n); cblas_dsymv(CblasRowMajor, CblasUpper, n, 1.0, Q.data(), n, x.data(), 1, 0.0, q.data(), 1); double f = 0.5 * dot(q, x) + dot(t, x); vd sl(K.w);
        for (int i = 0; i < n; ++i) if (tr[i] != 0) sl[tg[i]] -= x[i]; for (double z : sl) { if (z <= 0) { ok = false; return 0.0; } f -= tau * std::log(z); } for (int a = 0; a < K.na; ++a) { double z = x[off[nb] + a]; if (z <= 0) { ok = false; return 0.0; } f -= tau * std::log(z); }
        for (int b = 0; b < nb; ++b) { int r = K.r[b]; vd A(r * r); for (int i = 0; i < r; ++i) for (int j = i; j < r; ++j) A[i * r + j] = A[j * r + i] = x[off[b] + pid(i, j, r)] / (i == j ? 1 : r2); char u = 'U'; __LAPACK_int N = r, info; dpotrf_(&u, &N, A.data(), &N, &info); if (info) { ok = false; return 0.0; } for (int i = 0; i < r; ++i) f -= 2 * tau * std::log(A[i * r + i]); } return f; };
    double tau = 1e-3; for (int it = 0; it < 200; ++it) {
        vd g(t), H(Q), q(n); cblas_dsymv(CblasRowMajor, CblasUpper, n, 1.0, Q.data(), n, s.data(), 1, 0.0, q.data(), 1); for (int i = 0; i < n; ++i) g[i] += q[i]; vd sl(K.w); for (int i = 0; i < n; ++i) if (tr[i] != 0) sl[tg[i]] -= s[i];
        std::vector<std::vector<int>> di(G); for (int i = 0; i < n; ++i) if (tr[i] != 0) { g[i] += tau / sl[tg[i]]; di[tg[i]].push_back(i); } for (int c = 0; c < G; ++c) for (int i : di[c]) for (int j : di[c]) H[(size_t)i * n + j] += tau / (sl[c] * sl[c]);
        for (int a = 0; a < K.na; ++a) { int k = off[nb] + a; g[k] -= tau / s[k]; H[(size_t)k * n + k] += tau / (s[k] * s[k]); }
        for (int b = 0; b < nb; ++b) { int r = K.r[b]; vd A(r * r); for (int i = 0; i < r; ++i) for (int j = i; j < r; ++j) A[i * r + j] = A[j * r + i] = s[off[b] + pid(i, j, r)] / (i == j ? 1 : r2); char u = 'U'; __LAPACK_int N = r, info; dpotrf_(&u, &N, A.data(), &N, &info); dpotri_(&u, &N, A.data(), &N, &info); for (int i = 0; i < r; ++i) for (int j = 0; j < i; ++j) A[j * r + i] = A[i * r + j];
            for (int i = 0; i < r; ++i) for (int j = i; j < r; ++j) { int p = off[b] + pid(i, j, r); double cp = i == j ? 1 : r2; g[p] -= tau * cp * A[i * r + j]; for (int k = 0; k < r; ++k) for (int l = k; l < r; ++l) { int m = off[b] + pid(k, l, r); if (m < p) continue; double v = tau * cp * (k == l ? 1 : r2) * 0.5 * (A[i * r + k] * A[j * r + l] + A[i * r + l] * A[j * r + k]); H[(size_t)p * n + m] += v; if (m != p) H[(size_t)m * n + p] += v; } } }
        vd dx(g); char u = 'U'; __LAPACK_int N = n, one = 1, info; dpotrf_(&u, &N, H.data(), &N, &info); if (info) break; dpotrs_(&u, &N, &one, H.data(), &N, dx.data(), &N, &info); double dec = dot(dx, g);
        if (dec < 0.05 * tau) { if (tau <= tau_end) break; tau = std::max(tau_end, tau * 0.15); continue; }
        double st = 1; bool ok; double f0 = val(s, tau, ok); vd y; for (int k = 0; k < 60; ++k, st *= 0.6) { y = s; cblas_daxpy(n, -st, dx.data(), 1, y.data(), 1); double f1 = val(y, tau, ok); if (ok && f1 <= f0 - 0.1 * st * dec + 1e-16) break; }
        if (!ok || st < 1e-10) { if (tau <= tau_end) break; tau = std::max(tau_end, tau * 0.15); continue; } s = y;
    }
    return s;
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> A{{"P", "P_product.bin"}, {"start", "test2d"}, {"iters", "30"}, {"obj", "E"}, {"out", ""}, {"mu", "8"}, {"lan", "80"}, {"keep", "10"}, {"new", "7"}, {"mode", "run"}, {"noW", "0"}, {"secs", "1e9"}, {"mumin", "0.02"}, {"dual", ""}, {"lan1", "160"}};
    for (int i = 1; i + 1 < argc; i += 2) A[argv[i] + 2] = argv[i + 1];
    secs(); static Solver s; s.init(A["P"]); s.lanL1 = std::stoi(A["lan1"]); static Feats F(s); const size_t NP = F.NP; const bool Eobj = A["obj"] == "E", freeze = A["noW"] == "1";
    printf("P=%s np=%d parameters=%zu (packed) L4 dim=%d obj=%s%s\n", A["P"].c_str(), s.ps.np, NP, s.dim6, A["obj"].c_str(), freeze ? " W=U=0" : "");
    vd x; if (A["start"] == "test2d") x = s.load_old(ROOT + "test2d_6551_best.bin"); else { std::ifstream f(A["start"], std::ios::binary); int64_t n; f.read((char*)&n, 8); vd y(n); f.read((char*)y.data(), n * 8); assert(f.good()); x.assign(s.N, 0.0); std::copy(y.begin(), y.begin() + s.oW, x.begin()); if (n == (int64_t)s.N && !freeze) x = y; }
    std::map<int, vd> warm; const int lan = std::stoi(A["lan"]), kmax = std::stoi(A["keep"]), nnew = std::stoi(A["new"]);
    if (A["mode"] == "check") { // fast pair gradients against the reference gradients
        for (size_t i = s.oW; i < s.N; ++i) x[i] = 0; vd y0 = x; auto r = s.eval(x, warm, 60, 3); std::map<std::pair<int, int>, std::vector<Ritz*>> by; for (auto& q : r) by[{q.cl, q.sec}].push_back(&q);
        for (auto& [k, L] : by) if (k.second < 4 || k.second == 102 || k.second == 305) { if (L.size() < 2 || (k.first == 3 && k.second > 0)) continue; Feat a = F.make(k.first, k.second, L[0]->v), b = F.make(k.first, k.second, L[1]->v); vf g(NP), h(NP), ab(NP); double c1 = F.pair(k.first, k.second, a, a, g.data()); vd ga = F.packd(s.grad(*L[0])); double e = 0, nn = 0; for (size_t i = 0; i < NP; ++i) { e = std::max(e, std::abs(g[i] - ga[i])); nn = std::max(nn, std::abs(ga[i])); }
            Ritz p = *L[0]; for (size_t i = 0; i < p.v.size(); ++i) p.v[i] = (L[0]->v[i] + L[1]->v[i]) / std::sqrt(2.0); Ritz m = p; for (size_t i = 0; i < p.v.size(); ++i) m.v[i] = (L[0]->v[i] - L[1]->v[i]) / std::sqrt(2.0); vd gp = F.packd(s.grad(p)), gm = F.packd(s.grad(m)); auto t0 = secs(); double c2 = F.pair(k.first, k.second, a, b, ab.data()); auto t1 = secs(); double e2 = 0; for (size_t i = 0; i < NP; ++i) e2 = std::max(e2, std::abs(ab[i] - 0.5 * (gp[i] - gm[i]) * (k.first == 3 || k.second < 100 ? 1 : 1)));
            printf("cl %d sec %d: max|g|=%.3e, diagonal error %.1e, off-diagonal error %.1e, eigenvalue from g %.1e, <u|H|v> %.1e, pair time %.1f ms\n", k.first, k.second, nn, e, e2, c1 + fdot(g.data(), F.packd(y0).data(), NP) - L[0]->ev, c2 + fdot(ab.data(), F.packd(y0).data(), NP), 1e3 * (t1 - t0)); }
        return 0;
    }
    vd xp = F.packd(x); std::vector<Blk> bl; std::array<vf, 4> ag; std::array<double, 4> ac{}; std::array<bool, 4> has{}; for (auto& g : ag) g.assign(NP, 0.f);
    auto mask = [&](float* g) { if (freeze) { size_t a = F.tri[0].pk; for (auto& t : F.tri) if (t.full == s.oW) a = t.pk; std::fill(g + a, g + F.pQQ, 0.f); g[F.pEnd] = g[F.pEnd + 1] = 0; } };
    auto subof = [&](const Ritz& r) { return r.cl == 3 && r.sec == 1 ? (int)r.v.back() : 0; };
    int uniq = 1000;
    auto insert = [&](std::vector<Ritz>& R) {
        auto m = mins(R); double f = *std::min_element(m.begin(), m.end()); std::vector<Ritz*> o; for (auto& r : R) o.push_back(&r); std::sort(o.begin(), o.end(), [](auto a, auto b) { return a->ev < b->ev; }); std::array<int, 4> cnt{}; std::map<std::array<int, 3>, int> per;
        std::map<int, int> first; std::vector<std::pair<int, int>> todo; std::vector<int> old(bl.size()); for (size_t b = 0; b < bl.size(); ++b) old[b] = bl[b].r();
        for (auto* r : o) { double ref = Eobj ? m[r->cl] : std::min(m[r->cl], f + 0.002); if (r->ev > ref + 0.0025 || cnt[r->cl] >= nnew + (r->cl >= 2 ? 6 : 0)) continue; int sub = subof(*r); bool prod = r->cl == 2 && r->sec >= 200 && r->sec < 300; if (prod || (r->cl == 2 && r->sec >= 400) || (r->cl == 3 && r->sec == 5)) sub = prod ? uniq++ : 0; std::array<int, 3> key{r->cl, r->sec, sub}; if (per[key] >= nnew) continue;
            Blk* B = nullptr; for (auto& b : bl) if (b.cl == r->cl && b.sec == r->sec && b.sub == sub) B = &b; if (!B) { bl.push_back({r->cl, r->sec, sub, {}, {}, {}, {}}); old.push_back(0); B = &bl.back(); }
            vd v = r->v; size_t n = v.size() - (r->cl == 3 && r->sec == 1 ? 1 : 0); if (n == 0) { if (B->r()) continue; } else { double n0 = cblas_dnrm2((int)n, v.data(), 1); for (int rep = 0; rep < 2; ++rep) for (auto& u : B->v) cblas_daxpy((int)n, -cblas_ddot((int)n, u.dense.data(), 1, v.data(), 1), u.dense.data(), 1, v.data(), 1); double nr = cblas_dnrm2((int)n, v.data(), 1); if (prod) {} else if (nr < 0.03 * n0) continue; else cblas_dscal((int)n, 1 / nr, v.data(), 1); }
            B->v.push_back({{}, v}); ++cnt[r->cl]; ++per[key]; }
        std::vector<std::pair<int, int>> mk; for (size_t b = 0; b < bl.size(); ++b) for (int i = old[b]; i < bl[b].r(); ++i) mk.push_back({(int)b, i}); par((int)mk.size(), [&](int k) { auto& B = bl[mk[k].first]; auto& q = B.v[mk[k].second]; if (B.sec < (B.cl == 3 ? 1 : 4)) q = F.make(B.cl, B.sec, vd(q.dense)); });
        struct Job { int b, i, j, id; }; std::vector<Job> jobs; for (size_t b = 0; b < bl.size(); ++b) { auto& B = bl[b]; int r = B.r(), r0 = old[b]; if (r == r0) continue; std::vector<vf> g(tri(r)); vd c(tri(r), 0.0); for (int i = 0; i < r0; ++i) for (int j = i; j < r0; ++j) { g[pid(i, j, r)] = std::move(B.g[pid(i, j, r0)]); c[pid(i, j, r)] = B.c[pid(i, j, r0)]; } B.g = std::move(g); B.c = c; for (int i = 0; i < r; ++i) for (int j = std::max(i, r0); j < r; ++j) jobs.push_back({(int)b, i, j, pid(i, j, r)}); }
        par((int)jobs.size(), [&](int k) { auto& J = jobs[k]; auto& B = bl[J.b]; vf g(NP); double c = F.pair(B.cl, B.sec, B.v[J.i], B.v[J.j], g.data()); if (J.i != J.j) { for (float& z : g) z *= (float)std::sqrt(2.0); c *= std::sqrt(2.0); } mask(g.data()); B.g[J.id] = std::move(g); B.c[J.id] = c; });
    };
    auto keepw = [&](std::vector<Ritz>& r) { uint64_t q = 777; std::map<int, double> lo; for (auto& z : r) if (z.sec < 4 && !(z.cl == 3 && z.sec)) { int k = 10 * z.cl + z.sec; if (!lo.count(k)) lo[k] = z.ev; lo[k] = std::min(lo[k], z.ev); } std::map<int, vd> w; for (auto& z : r) if (z.sec < 4 && !(z.cl == 3 && z.sec)) { int k = 10 * z.cl + z.sec; q = q * 6364136223846793005ULL + 1442695040888963407ULL; double c = (z.ev < lo[k] + 1e-12 ? 1.5 : 0.7) * ((q >> 40) & 1 ? 1 : -1); auto& W = w[k]; if (W.empty()) W.assign(z.v.size(), 0.0); cblas_daxpy((int)z.v.size(), c, z.v.data(), 1, W.data(), 1); } for (auto& [k, v] : w) warm[k] = v; };
    auto R = s.eval(x, warm, 150, nnew + 3); keepw(R); auto m0 = mins(R); printf("init L1=%.4e L2=%.4e L3=%.4e L4=%.4e E=%.5e f=%.4e t=%.1f\n", m0[0], m0[1], m0[2], m0[3], Eof(m0), fof(m0), secs()); fflush(stdout);
    std::map<std::array<int, 2>, double> dualw;
    insert(R); double mu = std::stod(A["mu"]); int nul = 0; vd Q; double Fbest = -1e9;
    const int iters = std::stoi(A["iters"]); const double tmax = std::stod(A["secs"]);
    for (int it = 1; it <= iters && secs() < tmax; ++it) {
        Cone K; K.w = Eobj ? vd(CW, CW + 4) : vd{1.0}; std::vector<const float*> gp; vd c; for (auto& b : bl) { K.r.push_back(b.r()); K.grp.push_back(Eobj ? b.cl : 0); for (size_t i = 0; i < b.g.size(); ++i) { gp.push_back(b.g[i].data()); c.push_back(b.c[i]); } }
        K.na = 0; for (int k = 0; k < 4; ++k) if (has[k]) { ++K.na; K.agrp.push_back(Eobj ? k : 0); gp.push_back(ag[k].data()); c.push_back(ac[k]); }
        int n = (int)gp.size(); vd t(n); par(n, [&](int i) { t[i] = c[i] + fdot(gp[i], xp.data(), NP); });
        Q.assign((size_t)n * n, 0.0); { const int nc = 12; std::vector<vd> part(nc, vd()); par(nc, [&](int k) { size_t a = NP * k / nc, b = NP * (k + 1) / nc; vf M((size_t)n * (b - a)), G((size_t)n * n); for (int i = 0; i < n; ++i) std::copy(gp[i] + a, gp[i] + b, &M[(size_t)i * (b - a)]); cblas_ssyrk(CblasRowMajor, CblasUpper, CblasNoTrans, n, (int)(b - a), 1.f, M.data(), (int)(b - a), 0.f, G.data(), n); part[k].assign(G.begin(), G.end()); }); for (auto& p : part) for (size_t i = 0; i < p.size(); ++i) Q[i] += p[i]; }
        for (int i = 0; i < n; ++i) for (int j = i; j < n; ++j) Q[(size_t)i * n + j] = Q[(size_t)j * n + i] = Q[(size_t)i * n + j] / mu;
        // model value at the centre
        vd lo(K.w.size(), 0.0); { int o = 0; for (size_t b = 0; b < bl.size(); ++b) { int r = bl[b].r(); vd T(r * r); for (int i = 0; i < r; ++i) for (int j = i; j < r; ++j) T[i * r + j] = T[j * r + i] = t[o + pid(i, j, r)] / (i == j ? 1 : std::sqrt(2.0)); vd w = syev(r, T); lo[K.grp[b]] = std::min(lo[K.grp[b]], w[0]); o += (int)tri(r); } for (int a = 0; a < K.na; ++a) lo[K.agrp[a]] = std::min(lo[K.agrp[a]], t[o + a]); }
        double Fc = 0; for (size_t g = 0; g < lo.size(); ++g) Fc += K.w[g] * lo[g];
        vd sol = solve_qsdp(K, t, Q, 1e-9); vd step(NP, 0.0); { std::vector<vd> pt(3, vd(NP, 0.0)); par(3, [&](int k) { for (int i = k; i < n; i += 3) for (size_t j = 0; j < NP; ++j) pt[k][j] += sol[i] * gp[i][j]; }); for (auto& p : pt) for (size_t j = 0; j < NP; ++j) step[j] += p[j]; }
        double dm = dot(t, sol) - Fc + dot(step, step) / mu; if (dm < 2e-6) { printf("converged: predicted gain %.1e\n", dm); break; }
        vd yp = xp; cblas_daxpy((int)NP, 1 / mu, step.data(), 1, yp.data(), 1); vd y = F.unpack(yp);
        double tq = secs(); R = s.eval(y, warm, lan, nnew + 3); double te = secs(); auto m = mins(R); double Fn = Eobj ? Eof(m) : fof(m), gain = Fn - Fc; bool ser = gain > 0.1 * dm;
        // compress each block to the leading eigenvectors of S, move the rest to the aggregate
        { int o = 0; std::vector<vd> UU(bl.size()), LL(bl.size()); std::array<std::vector<double>, 4> all; for (size_t b = 0; b < bl.size(); ++b) { int r = bl[b].r(); vd M(r * r); for (int i = 0; i < r; ++i) for (int j = i; j < r; ++j) M[i * r + j] = M[j * r + i] = sol[o + pid(i, j, r)] / (i == j ? 1 : std::sqrt(2.0)); LL[b] = syev(r, M); UU[b] = M; for (double l : LL[b]) all[bl[b].cl].push_back(l); o += (int)tri(r); }
            dualw.clear(); for (size_t b = 0; b < bl.size(); ++b) for (double l : LL[b]) dualw[{bl[b].cl, bl[b].sec}] += l; { int q = o; for (int k = 0; k < 4; ++k) if (has[k]) dualw[{k, -1}] += sol[q++]; } // -1: aggregate
            std::array<double, 4> cut; for (int k = 0; k < 4; ++k) { auto& a = all[k]; std::sort(a.rbegin(), a.rend()); int kk = kmax + (k >= 2 ? 6 : 0); cut[k] = std::max(1e-5 * CW[k], (int)a.size() > kk ? a[kk] : 0.0); }
            std::array<vd, 4> na; std::array<double, 4> nc{}, wt{}; int ai = o; for (int k = 0; k < 4; ++k) { na[k].assign(NP, 0.0); if (has[k]) { double a = sol[ai++]; wt[k] += a; nc[k] += a * ac[k]; for (size_t j = 0; j < NP; ++j) na[k][j] += a * ag[k][j]; } }
            std::vector<vd> old_v; for (auto& B : bl) if (B.cl == 2 && B.sec == 0) for (auto& q : B.v) old_v.push_back(q.dense);
            std::vector<Blk> nb; for (size_t b = 0; b < bl.size(); ++b) { auto& B = bl[b]; int r = B.r(); std::vector<int> ks; for (int i = r - 1; i >= 0; --i) if (LL[b][i] > cut[B.cl]) ks.push_back(i); int q = (int)ks.size();
                vd rest(r * r, 0.0); bool any = false; for (int i = 0; i < r; ++i) if (LL[b][i] <= cut[B.cl]) { any = true; cblas_dger(CblasRowMajor, r, r, LL[b][i], &UU[b][i * r], 1, &UU[b][i * r], 1, rest.data(), r); wt[B.cl] += LL[b][i]; }
                bool same = q == 1 && r == 1; int nt = (int)tri(r), nq = same ? 0 : (int)tri(q); Blk N{B.cl, B.sec, B.sub, {}, std::vector<vf>(nq, vf(NP)), vd(nq, 0.0), {}};
                vf Cf((size_t)(nq + 1) * nt, 0.f); double cr = 0; // rows: new pairs, then the remainder; columns: old pairs
                for (int i = 0; i < r; ++i) for (int j = i; j < r; ++j) { double z = rest[i * r + j] * (i == j ? 1 : std::sqrt(2.0)); int p = pid(i, j, r); Cf[(size_t)nq * nt + p] = (float)z; cr += z * B.c[p]; } nc[B.cl] += cr;
                if (nq) for (int i = 0; i < q; ++i) for (int j = i; j < q; ++j) { const double *u = &UU[b][ks[i] * r], *w = &UU[b][ks[j] * r]; int id = pid(i, j, q); for (int a = 0; a < r; ++a) for (int e = a; e < r; ++e) { double z = (a == e ? u[a] * w[a] : (u[a] * w[e] + u[e] * w[a]) / std::sqrt(2.0)) * (i == j ? 1 : std::sqrt(2.0)); int p = pid(a, e, r); Cf[(size_t)id * nt + p] = (float)z; N.c[id] += z * B.c[p]; } }
                if (nq || any) { const int ch = nt > 20 ? 24 : 3; par(ch, [&](int k) { size_t l0 = NP * k / ch, l1 = NP * (k + 1) / ch, w = l1 - l0; vf M(nt * w), O((size_t)(nq + 1) * w); for (int p = 0; p < nt; ++p) std::copy(B.g[p].data() + l0, B.g[p].data() + l1, &M[p * w]); cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nq + 1, (int)w, nt, 1.f, Cf.data(), nt, M.data(), (int)w, 0.f, O.data(), (int)w); for (int p = 0; p < nq; ++p) std::copy(&O[p * w], &O[p * w] + w, N.g[p].data() + l0); for (size_t l = 0; l < w; ++l) na[B.cl][l0 + l] += O[nq * w + l]; }); }
                if (!q) continue; if (same) { nb.push_back(std::move(B)); continue; }
                N.v.resize(q); size_t nv = B.v[0].dense.size(); int fix = B.cl == 3 && B.sec == 1; par(q, [&](int i) { vd v(nv, 0.0); for (int a = 0; a < r; ++a) cblas_daxpy((int)nv - fix, UU[b][ks[i] * r + a], B.v[a].dense.data(), 1, v.data(), 1); if (fix) v.back() = B.v[0].dense.back(); if (B.v[0].e.empty()) N.v[i].dense = v; else N.v[i] = F.make(B.cl, B.sec, v); });
                nb.push_back(std::move(N)); }
            if (!A["dual"].empty() && it % 10 == 0) { std::ofstream f(A["dual"], std::ios::binary); int oo = 0; for (size_t b = 0; b < bl.size(); ++b) { int r = (int)LL[b].size(); if (bl[b].cl == 2 && bl[b].sec == 0) for (int i = r - 1; i >= 0; --i) if (LL[b][i] > 1e-5) { vd v(s.dim4, 0.0); for (int a = 0; a < r; ++a) cblas_daxpy(s.dim4, UU[b][i * r + a], old_v[oo + a].data(), 1, v.data(), 1); f.write((char*)&LL[b][i], 8); f.write((char*)v.data(), v.size() * 8); } if (bl[b].cl == 2 && bl[b].sec == 0) oo += r; } }
            bl = std::move(nb); for (int k = 0; k < 4; ++k) if (wt[k] > 1e-12) { has[k] = true; ac[k] = nc[k] / wt[k]; for (size_t j = 0; j < NP; ++j) ag[k][j] = (float)(na[k][j] / wt[k]); } }
        int nk = 0; for (auto& b : bl) nk += b.r(); insert(R); keepw(R);
        if (ser) { xp = yp; nul = 0; if (gain > 0.4 * dm) mu = std::max(std::stod(A["mumin"]), mu * 0.6); if (!A["out"].empty()) { vd z = F.unpack(xp); std::ofstream f(A["out"], std::ios::binary); int64_t nn = s.N; f.write((char*)&nn, 8); f.write((char*)z.data(), nn * 8); } }
        else if (++nul >= 5 || gain < -3 * dm) { mu *= gain < -3 * dm ? 1.6 : 1.25; nul = 0; }
        Fbest = std::max(Fbest, Fn);
        printf("it %3d %s L1=%.4e L2=%.4e L3=%.4e L4=%.4e E=%.5e f=%.4e centre=%.5e predicted gain=%.2e mu=%.3f n=%d kept=%d t=%.1f (eval %.1f)\n", it, ser ? "SER" : "nul", m[0], m[1], m[2], m[3], Eof(m), fof(m), ser ? Fn : Fc, dm, mu, n, nk, secs(), te - tq); fflush(stdout);
    }
    { std::map<std::array<int, 2>, double> w; for (auto& [k, v] : dualw) w[k] += v; printf("dual weight by cluster and sector:"); for (auto& [k, v] : w) if (v > 5e-4) printf(" (%d,%d) %.3f", k[0], k[1], v); puts(""); }
    x = F.unpack(xp); warm.clear(); auto r = s.eval(x, warm, 450, 3); auto m = mins(r); printf("FINAL (450 Lanczos steps) L1=%.6e L2=%.6e L3=%.6e L4=%.6e E=%.6e f=%.6e t=%.1f\n", m[0], m[1], m[2], m[3], Eof(m), fof(m), secs());
}
