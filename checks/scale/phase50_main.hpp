// Checkpoint conversion, tests and the outer loop of Phase 50 (included by phase50.cpp).
#include <sys/resource.h>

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
// Inverse of expand for an SU(2)-invariant operator, read off the highest-weight components.
static void contract(const Fam& f, const std::function<double(int, int)>& O, Vd& p) {
    const Space& sp = *f.sp;
    for (int S = 0; S <= sp.Smax; ++S) {
        const Vi& st = sp.st[S + sp.Smax]; int n = (int)st.size(), m = sp.mult[S]; if (!m) continue;
        Vd D((size_t)n * n), T((size_t)m * n); for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) D[(size_t)i * n + j] = O(st[i], st[j]);
        const Vd& U = sp.U[S][2 * S]; gemm(false, false, m, n, n, 1.0, U.data(), n, D.data(), n, 0.0, T.data(), n); gemm(false, true, m, m, n, 1.0, T.data(), n, U.data(), n, 0.0, &p[f.off[S]], m);
    }
}

struct Layout49 {
    static constexpr size_t d2 = 529, d4 = d2 * d2, m2 = d4 + 3 * d2 + 6, u6 = 36 * 36 + 3 * 36 + 6, u5 = 25 * 25 + 3 * 25 + 6;
    size_t op12 = 0, o12[13]; size_t O4ev = 0, O4od = 65536, WP = 131072, WB = 196608, O4R = 262144, WC = 327680, MH2D = 393216, MH3D = MH2D + m2, MV = MH3D + m2, O6, W6, CV, AL, WV, CT1, CT2, W42D, U2D, UH3D, UV3D, W4H3D, W4V3D, N;
    explicit Layout49(const Setup& s) {
        for (int pc = 0; pc <= 12; ++pc) { o12[pc] = op12; op12 += s.pt12.states_by_pc[pc].size() * s.pt12.states_by_pc[pc].size(); }
        O6 = MV + m2; W6 = O6 + op12; CV = W6 + op12; AL = CV + 1; WV = AL + 1; CT1 = WV + 65536; CT2 = CT1 + 1; W42D = CT2 + 1;
        U2D = W42D + s.old6->n_w4_params; UH3D = U2D + u6; UV3D = UH3D + u5; W4H3D = UV3D + u5; W4V3D = W4H3D + s.old5->n_w4_params; N = W4V3D + s.old5->n_w4_params;
    }
};
static int qq6(int a, int b) { if (a > b) std::swap(a, b); return a == 0 ? b : (a == 1 ? 2 + b : 5); }

static Vd physical_start(const Setup& s) {
    const ParamSet& P = s.E.P; Vd p(P.N, 0.0); p[P.C[s.one].off] = 1.0;
    contract(P.F[s.H8], [&](int i, int j) { return s.h8full[i * 256 + j]; }, p); return p;
}

static Vd from49(const Setup& s, const std::string& path, double& f_c) {
    Layout49 L(s); std::ifstream f(path, std::ios::binary); assert(f.good()); double hd[3]; uint64_t n; f.read((char*)hd, 24); f.read((char*)&n, 8); assert(n == L.N);
    Vd x(n); f.read((char*)x.data(), 8 * n); assert(f.good()); f_c = hd[2];
    const ParamSet& P = s.E.P; Vd p = physical_start(s);
    auto m256 = [&](int fam, size_t off) { contract(P.F[fam], [&, off](int i, int j) { return x[off + i * 256 + j]; }, p); };
    m256(s.O4, L.O4ev); m256(s.WP, L.WP); m256(s.WB, L.WB); m256(s.O4R, L.O4R); m256(s.WC, L.WC); m256(s.WV, L.WV);
    auto two = [&](const F2& u, size_t off, size_t d, double sc) {
        size_t dd = d * d;
        contract(P.F[u.PP], [&](int i, int j) { return sc * x[off + i * dd + j]; }, p);
        for (int q = 0; q < 3; ++q) contract(P.F[u.PQ[q]], [&](int i, int j) { return sc * x[off + dd * dd + q * dd + i * d + j]; }, p);
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) p[P.C[u.QQ[a][b]].off] = sc * x[off + dd * dd + 3 * dd + qq6(a, b)];
    };
    two(s.MH2D, L.MH2D, 23, 1); two(s.MH3D, L.MH3D, 23, 1); two(s.MV, L.MV, 23, 1); two(s.U2D, L.U2D, 6, 2); two(s.UH3D, L.UH3D, 5, 2); two(s.UV3D, L.UV3D, 5, 2);
    auto m12 = [&](int fam, size_t off) {
        const Space& sp = s.sp12; std::vector<int> pos(4096); for (const auto& st : sp.st) for (size_t i = 0; i < st.size(); ++i) pos[st[i]] = (int)i;
        contract(P.F[fam], [&](int i, int j) { int pc = __builtin_popcount(i); return x[off + L.o12[pc] + pos[i] * sp.st[pc].size() + pos[j]]; }, p);
    };
    m12(s.O6, L.O6); m12(s.W6, L.W6);
    auto quad = [&](int fam, size_t off, const auto& old) {
        Vd w(x.begin() + off, x.begin() + off + old.n_w4_params); cblas_dscal((int)w.size(), 3.0, w.data(), 1); auto W = old.expand_sz(w);
        const Space& sp = *P.F[fam].sp; std::vector<std::pair<int, int>> pos(old.ds4); for (int M = 0; M < 9; ++M) for (size_t i = 0; i < sp.st[M].size(); ++i) pos[sp.st[M][i]] = {M, (int)i};
        contract(P.F[fam], [&](int i, int j) { auto [M, a] = pos[i]; return W[M][a * sp.st[M].size() + pos[j].second]; }, p);
    };
    quad(s.W42D, L.W42D, *s.old6); quad(s.W4H3D, L.W4H3D, *s.old5); quad(s.W4V3D, L.W4V3D, *s.old5);
    p[P.C[s.cv0].off] = 0.25 * x[L.CV]; p[P.C[s.alpha].off] = 0.5 * x[L.AL]; p[P.C[s.ct1].off] = 0.25 * x[L.CT1]; p[P.C[s.ct2].off] = 0.25 * x[L.CT2];
    return p;
}

static void to49(const Setup& s, const Vd& p, double f_c, const std::string& path) {
    Layout49 L(s); const ParamSet& P = s.E.P; Vd x(L.N, 0.0);
    auto put = [&](size_t off, int fam, size_t dim, double sc) { Vd O = expand(P.F[fam], p, dim); for (size_t i = 0; i < O.size(); ++i) x[off + i] = sc * O[i]; };
    put(L.O4ev, s.O4, 256, 1); put(L.O4od, s.O4, 256, 1); put(L.WP, s.WP, 256, 1); put(L.WB, s.WB, 256, 1); put(L.O4R, s.O4R, 256, 1); put(L.WC, s.WC, 256, 1); put(L.WV, s.WV, 256, 1);
    auto two = [&](const F2& u, size_t off, size_t d, double sc) {
        size_t dd = d * d; put(off, u.PP, dd, sc); for (int q = 0; q < 3; ++q) put(off + dd * dd + q * dd, u.PQ[q], d, sc);
        for (int a = 0; a < 3; ++a) for (int b = a; b < 3; ++b) x[off + dd * dd + 3 * dd + qq6(a, b)] = sc * p[P.C[u.QQ[a][b]].off];
    };
    two(s.MH2D, L.MH2D, 23, 1); two(s.MH3D, L.MH3D, 23, 1); two(s.MV, L.MV, 23, 1); two(s.U2D, L.U2D, 6, 0.5); two(s.UH3D, L.UH3D, 5, 0.5); two(s.UV3D, L.UV3D, 5, 0.5);
    for (auto [fam, off] : {std::pair{s.O6, L.O6}, std::pair{s.W6, L.W6}}) { Vd O = expand(P.F[fam], p, 4096); for (int pc = 0; pc <= 12; ++pc) { const Vi& st = s.sp12.st[pc]; for (size_t i = 0; i < st.size(); ++i) for (size_t j = 0; j < st.size(); ++j) x[off + L.o12[pc] + i * st.size() + j] = O[(size_t)st[i] * 4096 + st[j]]; } }
    auto quad = [&](int fam, size_t off, const auto& old) {
        const Space& sp = *P.F[fam].sp;
        for (int S = 0; S <= 4; ++S) {
            int m = sp.mult[S], n = sp.na(S); Vd T((size_t)m * m), A((size_t)m * m), B((size_t)m * m);
            gemm(false, true, m, m, n, 1.0, old.U[S][2 * S].data(), n, sp.U[S][2 * S].data(), n, 0.0, T.data(), m);
            gemm(false, false, m, m, m, 1.0, T.data(), m, &p[P.F[fam].off[S]], m, 0.0, A.data(), m); gemm(false, true, m, m, m, 1.0 / 3, A.data(), m, T.data(), m, 0.0, B.data(), m);
            std::copy(B.begin(), B.end(), x.begin() + off + old.w4_off[S]);
        }
    };
    quad(s.W42D, L.W42D, *s.old6); quad(s.W4H3D, L.W4H3D, *s.old5); quad(s.W4V3D, L.W4V3D, *s.old5);
    x[L.CV] = 4 * p[P.C[s.cv0].off]; x[L.AL] = 2 * p[P.C[s.alpha].off]; x[L.CT1] = 4 * p[P.C[s.ct1].off]; x[L.CT2] = 4 * p[P.C[s.ct2].off];
    std::ofstream f(path, std::ios::binary); double hd[3] = {G_J, H_J, f_c}; uint64_t n = L.N; f.write((char*)hd, 24); f.write((char*)&n, 8); f.write((char*)x.data(), 8 * n);
}

// Parameters of the sub6 clusters written in the larger family set (12 states on the central plaquettes).
static Vd to_het(const Setup& a, const Vd& p, const Setup& b) {
    const ParamSet &A = a.E.P, &B = b.E.P; Vd q(B.N, 0.0);
    for (const auto& f : B.F) for (const auto& g : A.F) if (f.name == g.name) for (int S = 0; S <= f.sp->Smax; ++S) std::copy_n(&p[g.off[S]], (size_t)g.sp->mult[S] * g.sp->mult[S], &q[f.off[S]]);
    for (const auto& f : B.C) for (const auto& g : A.C) if (f.name == g.name) q[f.off] = p[g.off];
    const F2& u = a.U2D; Vd PP = expand(A.F[u.PP], p, 36), PQ[3]; for (int k = 0; k < 3; ++k) PQ[k] = expand(A.F[u.PQ[k]], p, 6);
    auto pos = [&](int r) { auto it = std::find(a.K6.begin(), a.K6.end(), r); return it == a.K6.end() ? -1 : int(it - a.K6.begin()); };
    const auto& cls = a.pb.spin_q;
    auto el = [&](int i, int j, int k, int l) -> double { // <i j| U |k l> for kept-state labels
        int pi = pos(i), pj = pos(j), pk = pos(k), pl = pos(l);
        if ((pi < 0) != (pk < 0) || (pj < 0) != (pl < 0)) return 0;
        if (pi >= 0 && pj >= 0) return PP[(pi * 6 + pj) * 36 + pk * 6 + pl];
        if (pi >= 0) return j == l ? PQ[cls[j]][pi * 6 + pk] : 0;
        if (pj >= 0) return i == k ? PQ[cls[i]][pj * 6 + pl] : 0;
        return i == k && j == l ? p[A.C[u.QQ[cls[i]][cls[j]]].off] : 0;
    };
    auto one = [&](int i, int k, int qo) -> double { int pi = pos(i), pk = pos(k); if ((pi < 0) != (pk < 0)) return 0; return pi >= 0 ? PQ[qo][pi * 6 + pk] : (i == k ? p[A.C[u.QQ[cls[i]][qo]].off] : 0); };
    for (const F2* f : {&b.Uoc, &b.Uoo, &b.Ucc}) {
        int dv = (int)f->Kv.size();
        contract(B.F[f->PP], [&](int i, int j) { return el(f->Ku[i / dv], f->Kv[i % dv], f->Ku[j / dv], f->Kv[j % dv]); }, q);
        for (int k = 0; k < 3; ++k) { contract(B.F[f->PQ[k]], [&](int i, int j) { return one(f->Ku[i], f->Ku[j], k); }, q); contract(B.F[f->QP[k]], [&](int i, int j) { return one(f->Kv[i], f->Kv[j], k); }, q); }
        for (int x = 0; x < 3; ++x) for (int y = 0; y < 3; ++y) q[B.C[f->QQ[x][y]].off] = p[A.C[u.QQ[x][y]].off];
    }
    Vd W = expand(A.F[a.W42D], p, 1296); const auto& K = B.F[b.W4het].sp->K;
    auto code6 = [&](int c) { int d[4]; for (int s = 3; s >= 0; --s) { d[s] = pos(K[s][c % K[s].size()]); c /= (int)K[s].size(); if (d[s] < 0) return -1; } return ((d[0] * 6 + d[1]) * 6 + d[2]) * 6 + d[3]; };
    contract(B.F[b.W4het], [&](int i, int j) { int ci = code6(i), cj = code6(j); return ci < 0 || cj < 0 ? 0.0 : W[(size_t)ci * 1296 + cj]; }, q);
    return q;
}

static void save50(const std::string& path, const Setup& s, const Vd& p, double f_c) {
    std::ofstream f(path + ".tmp", std::ios::binary); uint64_t h[2] = {s.het ? 1u : 0u, p.size()}; f.write((char*)h, 16); f.write((char*)&f_c, 8); f.write((char*)p.data(), 8 * p.size()); f.close();
    std::rename((path + ".tmp").c_str(), path.c_str());
}

// ---------------------------------------------------------------- evaluation of all sectors
struct SecState { Vd V, W, T, Th, ev; int r = 0; double lam = 1e300, res = 0, sec = 0, fref = 0; };
struct EvalOpt { int m_small = 20, depth = 1; std::array<int, 7> m{32, 200, 56, 56, 48, 40, 40}, krylov{25, 15, 15, 10, 10, 10, 10}, block{6, 4, 4, 4, 4, 4, 4}; double window = 1e-2; }; // per cluster: Ritz vectors kept, block Krylov steps, block size

static double evaluate(Engine& E, const Vd& p, std::vector<SecState>& st, const EvalOpt& o, uint64_t seed, const std::vector<char>* which = nullptr) {
    E.set_params(p); int ns = (int)E.sec.size(); std::vector<int> ord(ns); std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return double(E.sec[a].n) * E.sec[a].terms.size() > double(E.sec[b].n) * E.sec[b].terms.size(); });
    pfor(ns, [&](int q) {
        int i = ord[q]; if (which && !(*which)[i]) return; const Sector& s = E.sec[i]; SecState& x = st[i]; double t0 = now(); int n = s.n;
        bool far = !x.V.empty() && x.lam > 5e-3; // inactive sectors get a cheap check
        RR R = rayleigh_ritz(E, s, x.V, far ? 0 : o.depth, far ? 6 : o.krylov[s.cl], far ? 2 : o.block[s.cl], seed * 7919 + i); int k = R.k;
        Vd C; int c = 0;
        auto add = [&](Vd v) {
            double n0 = std::sqrt(dot(k, v.data(), v.data())); if (n0 < 1e-12) return;
            for (int rep = 0; rep < 2; ++rep) for (int a = 0; a < c; ++a) cblas_daxpy(k, -dot(k, &C[(size_t)a * k], v.data()), &C[(size_t)a * k], 1, v.data(), 1);
            double nr = std::sqrt(dot(k, v.data(), v.data())); if (nr < 1e-6 * n0) return;
            for (double& e : v) e /= nr; C.insert(C.end(), v.begin(), v.end()); ++c;
        };
        for (int a = 0; a < std::min(k, n <= 400 ? o.m_small : o.m[s.cl]) && (a < 2 || R.ev[a] < R.ev[0] + o.window); ++a) add(Vd(&R.Z[(size_t)a * k], &R.Z[(size_t)a * k] + k));
        if (!x.W.empty()) {
            Vd Q = x.W, w; eigh(x.r, Q, w);
            for (int a = x.r - 1, cnt = 0; a >= 0 && cnt < std::max(8, o.m[s.cl] / 2) && w[a] > 1e-4 * w[x.r - 1] && w[a] > 1e-9; --a, ++cnt) {
                Vd v(k, 0.0); if (R.dense) gemm(false, false, 1, n, x.r, 1.0, &Q[(size_t)a * x.r], x.r, x.V.data(), n, 0.0, v.data(), n); else std::copy_n(&Q[(size_t)a * x.r], x.r, v.data());
                add(v);
            }
        }
        x.T.assign((size_t)c * x.r, 0.0);
        if (R.dense) gemm(false, true, c, x.r, n, 1.0, C.data(), n, x.V.data(), n, 0.0, x.T.data(), x.r); else for (int a = 0; a < c; ++a) std::copy_n(&C[(size_t)a * k], x.r, &x.T[(size_t)a * x.r]);
        if (!x.W.empty()) { Vd A((size_t)c * x.r), B((size_t)c * c); gemm(false, false, c, x.r, x.r, 1.0, x.T.data(), x.r, x.W.data(), x.r, 0.0, A.data(), x.r); gemm(false, true, c, c, x.r, 1.0, A.data(), x.r, x.T.data(), x.r, 0.0, B.data(), c); x.W = std::move(B); }
        if (R.dense) x.V = C; else { x.V.assign((size_t)c * n, 0.0); gemm(false, false, c, n, k, 1.0, C.data(), k, R.S.data(), n, 0.0, x.V.data(), n); }
        Vd A((size_t)c * k); x.Th.assign((size_t)c * c, 0.0); gemm(false, false, c, k, k, 1.0, C.data(), k, R.H.data(), k, 0.0, A.data(), k); gemm(false, true, c, c, k, 1.0, A.data(), k, C.data(), k, 0.0, x.Th.data(), c);
        x.r = c; x.lam = R.ev[0]; x.ev.assign(R.ev.begin(), R.ev.begin() + std::min<size_t>(R.ev.size(), 400)); x.res = 0;
        if (!R.dense) { Vd y(n); E.apply(s, x.V.data(), y.data(), 1); cblas_daxpy(n, -x.lam, x.V.data(), 1, y.data(), 1); if (s.zero >= 0) y[s.zero] = 0; x.res = std::sqrt(dot(n, y.data(), y.data())); }
        x.sec = now() - t0;
    });
    double f = 1e300; for (int i = 0; i < ns; ++i) if (!which || (*which)[i]) f = std::min(f, st[i].lam); return f;
}

static const char* CLN[7] = {"L1", "L2V", "L2H", "L32D", "L33D", "L42D", "L43D"};
static double rss_gb() { rusage u; getrusage(RUSAGE_SELF, &u); return u.ru_maxrss / 1073741824.0; }

static double dimer_check(Engine& E, const Vd& p) {
    E.set_params(p); double mx = 0;
    for (const auto& s : E.sec) if (!s.phi.empty() || s.zero >= 0) {
        Vd x = s.phi.empty() ? Vd(s.n, 0.0) : s.phi, y(s.n); if (s.phi.empty()) x[s.zero] = 1; E.apply(s, x.data(), y.data(), 1);
        double r = std::sqrt(dot(s.n, y.data(), y.data())); printf("  |H phi| %-12s dim %7d  %.2e\n", s.name.c_str(), s.n, r); mx = std::max(mx, r);
    }
    return mx;
}

static void test_ref(Setup& s, const std::string& snap, const std::string& ref) {
    double fc; Vd p = from49(s, snap, fc), q = p; s.E.P.project(q); double dn = 0, nn = 0, worst = 0; std::string wn;
    for (const auto& f : s.E.P.F) { if (f.frozen) continue; double a = 0, b = 0; for (int S = 0; S <= f.sp->Smax; ++S) for (size_t i = 0; i < (size_t)f.sp->mult[S] * f.sp->mult[S]; ++i) { double x = p[f.off[S] + i], y = q[f.off[S] + i]; a += (x - y) * (x - y); b += x * x; } dn += a; nn += b; if (a > worst) { worst = a; wn = f.name; } }
    printf("converted parameters: norm %.6f, distance to the symmetric subspace %.2e (largest in %s)\n", std::sqrt(nn), std::sqrt(dn), wn.c_str());
    Engine& E = s.E; size_t n0 = E.sec.size(); std::vector<const Sector*> L; auto byname = [&](const std::string& n) { for (size_t i = 0; i < n0; ++i) if (E.sec[i].name == n) return (int)i; assert(false); return -1; };
    std::vector<Sector> own; own.reserve(40); auto mk = [&](const std::string& nm, Vi a) { own.push_back(s.make_plaq(nm, a)); return &own.back(); };
    for (auto n : {"L2V", "L1:S0", "L1:S1", "L1:S2", "L2H"}) L.push_back(&E.sec[byname(n)]);
    L.push_back(mk("L32D", {0, 0, 0, 0})); for (int k = 1; k < 4; ++k) L.push_back(mk("L32D", {0, 0, 0, k}));
    L.push_back(mk("L42D", Vi(6, 0))); for (int ip = 0; ip < 2; ++ip) for (int k = 1; k < 4; ++k) { Vi a(6, 0); a[ip] = k; L.push_back(mk("L42D", a)); }
    L.push_back(mk("L33D", {0, 0, 0, 0})); for (int k = 1; k < 4; ++k) L.push_back(mk("L33D", {0, 0, 0, k}));
    L.push_back(&E.sec[byname("L1:S0n2")]); L.push_back(&E.sec[byname("L1:S1n2")]); L.push_back(mk("L43D", Vi(8, 0))); for (int k = 1; k < 4; ++k) { Vi a(8, 0); a[0] = k; L.push_back(mk("L43D", a)); }
    E.set_params(p); std::ifstream f(ref, std::ios::binary); double mx = 0;
    for (const Sector* t : L) {
        int64_t n; f.read((char*)&n, 8); Vd y0(n); f.read((char*)y0.data(), 8 * n); if (n != t->n) { printf("  %-14s DIMENSION %d vs %lld\n", t->name.c_str(), t->n, (long long)n); continue; }
        Vd x(n), y(n); for (int i = 0; i < n; ++i) x[i] = std::sin(i * 1.7 + 0.3); E.apply(*t, x.data(), y.data(), 1);
        double d = 0, a = 0; for (int i = 0; i < n; ++i) { d = std::max(d, std::abs(y[i] - y0[i])); a = std::max(a, std::abs(y0[i])); } mx = std::max(mx, d);
        printf("  %-14s dim %7lld  max|Hx| %.3f  max difference %.2e\n", t->name.c_str(), (long long)n, a, d);
    }
    double m[3]; f.read((char*)m, 24); assert(f.good()); printf("largest difference over 26 sectors: %.2e\n", mx);
    double c2 = 1e300, c3 = 1e300, c4 = 1e300;
    for (size_t i = 0; i < n0; ++i) { const Sector& t = E.sec[i]; if (t.cl < 3) continue; int out = 0; for (char ch : t.name.substr(5)) out += ch != 'P'; if (out < 2) continue;
        SecState z; std::vector<SecState> zz; RR R = rayleigh_ritz(E, t, Vd(), 0, 60, 4, i); double l = R.ev[0]; double& c = t.cl == 4 ? c3 : (t.cl == 6 ? c4 : c2); c = std::min(c, l); }
    printf("sectors with >= 2 discarded plaquettes, old/new minimum: 2D %.12f %.12f | L3_3D %.12f %.12f | L4_3D %.12f %.12f\n", m[0], c2, m[1], c3, m[2], c4);
}

static void test_grad(Setup& s, const Vd& p, int nsec) {
    Engine& E = s.E; const ParamSet& P = E.P; std::mt19937_64 rng(5); std::normal_distribution<double> nd;
    std::vector<int> pick; std::vector<char> fam_seen(P.F.size() + P.C.size(), 0);
    auto fams = [&](const Sector& t) { std::set<int> o; for (auto& x : t.terms) for (auto [f, c] : E.ops[x.op].fams) o.insert(f); for (auto& x : t.st) for (auto [j, c] : x.pars) o.insert((int)P.F.size() + j); return o; };
    for (int i = 0; i < (int)E.sec.size(); ++i) if ((int)pick.size() < nsec && E.sec[i].n < 100000) { bool nw = false; for (int f : fams(E.sec[i])) nw |= !fam_seen[f]; if (nw) { pick.push_back(i); for (int f : fams(E.sec[i])) fam_seen[f] = 1; } }
    std::vector<Red> R(pick.size()); E.set_params(p);
    pfor((int)pick.size(), [&](int j) { const Sector& t = E.sec[pick[j]]; std::mt19937_64 g(j + 1); std::normal_distribution<double> nn; int r = std::min(4, t.n); R[j].sec = pick[j]; R[j].r = r; R[j].V.resize((size_t)r * t.n);
        for (double& v : R[j].V) v = nn(g); for (int a = 0; a < r; ++a) { double* v = &R[j].V[(size_t)a * t.n]; for (int b = 0; b < a; ++b) cblas_daxpy(t.n, -dot(t.n, v, &R[j].V[(size_t)b * t.n]), &R[j].V[(size_t)b * t.n], 1, v, 1); cblas_dscal(t.n, 1 / std::sqrt(dot(t.n, v, v)), v, 1); } build_red(E, R[j]); });
    Model M(P, R); std::vector<Vd> W(R.size()); for (size_t j = 0; j < R.size(); ++j) { int r = R[j].r; W[j].resize(r * r); for (int a = 0; a < r; ++a) for (int b = a; b < r; ++b) W[j][a * r + b] = W[j][b * r + a] = nd(rng); }
    auto quad = [&](const Vd& q) { E.set_params(q); std::vector<Vd> o(R.size()); pfor((int)R.size(), [&](int j) { const Sector& t = E.sec[R[j].sec]; int r = R[j].r; Vd X((size_t)t.n * r), Y((size_t)t.n * r); transpose(r, t.n, R[j].V.data(), X.data()); E.apply(t, X.data(), Y.data(), r); o[j].resize(r * r); gemm(true, false, r, r, t.n, 1.0, X.data(), r, Y.data(), r, 0.0, o[j].data(), r); }); return o; };
    Vd g = M.adjoint(W); printf("gradient test on %zu sectors: central difference of sum <W, V^T H V> against <gradient, direction>\n", R.size());
    int nf = (int)P.F.size();
    std::map<std::string, std::vector<int>> grp; for (int f = 0; f < nf; ++f) if (!P.F[f].frozen) grp[P.F[f].name].push_back(f); for (int c = 0; c < (int)P.C.size(); ++c) if (!P.C[c].frozen) grp[P.C[c].name.substr(0, P.C[c].name.find(".QQ") == std::string::npos ? 99 : P.C[c].name.find(".QQ") + 3)].push_back(nf + c);
    for (auto& [name, ids] : grp) {
        Vd d(P.N, 0.0); for (int f : ids) { if (f < nf) { for (int S = 0; S <= P.F[f].sp->Smax; ++S) for (size_t i = 0; i < (size_t)P.F[f].sp->mult[S] * P.F[f].sp->mult[S]; ++i) d[P.F[f].off[S] + i] = nd(rng); } else d[P.C[f - nf].off] = nd(rng); }
        P.project(d); double nr = std::sqrt(dot(P.N, d.data(), d.data())); for (double& v : d) v /= nr;
        double eps = 1e-2; Vd a = p, b = p; cblas_daxpy((int)P.N, eps, d.data(), 1, a.data(), 1); cblas_daxpy((int)P.N, -eps, d.data(), 1, b.data(), 1);
        auto Qa = quad(a), Qb = quad(b); double fd = 0; for (size_t j = 0; j < R.size(); ++j) for (size_t i = 0; i < W[j].size(); ++i) fd += W[j][i] * (Qa[j][i] - Qb[j][i]) / (2 * eps);
        double an = dot(P.N, g.data(), d.data()); printf("  %-10s finite difference %+.8e  gradient %+.8e  difference %.1e\n", name.c_str(), fd, an, std::abs(fd - an));
    }
}
// Sum over a 3 x 3 x 2 lattice of plaquettes of weight * <cluster operator> in a random product state, for one random direction
// in each operator family that links the plaquette clusters. It must vanish if the family cancels in the lattice sum as coded.
// Plaquettes with odd z use a frame reflected by D(x, y) = (-y, -x), so a quarter turn acts there as R90^-1.
static void test_sum(Setup& s) {
    Engine& E = s.E; const ParamSet& P = E.P; const auto& pb = s.pb; std::mt19937_64 rng(11); std::normal_distribution<double> nd;
    auto sector = [&](const std::string& n) -> const Sector& { for (const auto& x : E.sec) if (x.name == n) return x; assert(false); return E.sec[0]; };
    const Sector &H2 = sector("L2H"), &V2 = sector("L2V"); size_t n0 = E.sec.size(); (void)n0;
    std::map<std::string, std::pair<Sector, Sys>> cache;
    auto plaq = [&](const std::string& nm, const Vi& a) -> std::pair<Sector, Sys>& {
        std::string key = nm; for (int x : a) key += char('0' + x); auto it = cache.find(key); if (it != cache.end()) return it->second;
        Sys y; for (size_t i = 0; i < a.size(); ++i) { std::vector<Loc> l; if (a[i] == 0) for (int r : s.plaq[nm].kept[i]) l.push_back({r, pb.spin_q[r], pb.sz[r]}); else l.push_back({-1, a[i] - 1, 0}); y.s.push_back(l); } y.init();
        return cache.emplace(key, std::make_pair(s.make_plaq(nm, a), y)).first->second;
    };
    for (const auto& a : {Vi(4, 0)}) { plaq("L32D", a); plaq("L33D", a); } plaq("L43D", Vi(8, 0));
    std::vector<Vi> asg; for (int c = 0; c < 16; ++c) { Vi a(6, 0); int o[4] = {0, 2, 3, 5}; for (int i = 0; i < 4; ++i) a[o[i]] = ((c >> i) & 1) ? 2 : 0; if (s.het || c == 0) { asg.push_back(a); plaq("L42D", a); } }
    auto turn = [&](const Vd& v, int k) { Vd o(23, 0.0); for (int i = 0; i < 23; ++i) for (int j = 0; j < 23; ++j) o[i] += s.Rk[k & 3][i * 23 + j] * v[j]; return o; };
    auto expect = [&](const Sector& c, const Vd& x) { Vd y(c.n); E.apply(c, x.data(), y.data(), 1); return dot(c.n, x.data(), y.data()); };
    auto spins = [&](const Vd& a, const Vd& b) { Vd A(256, 0.0), B(256, 0.0), x(s.sp16[0]->states.size()); for (int k = 0; k < 23; ++k) for (int i = 0; i < 256; ++i) { A[i] += a[k] * pb.V[k * 256 + i]; B[i] += b[k] * pb.V[k * 256 + i]; } for (size_t i = 0; i < x.size(); ++i) { uint32_t q = s.sp16[0]->states[i]; x[i] = A[q & 255] * B[q >> 8]; } return x; };
    auto cluster = [&](const std::string& nm, const std::vector<Vd>& v, const Vi& a) {
        auto& [sec, y] = plaq(nm, a); Vd x(y.n); Vi b(v.size()); double scale = 1;
        for (size_t i = 0; i < v.size(); ++i) if (a[i]) { double in = 0; for (int r : s.plaq[nm].kept[i]) in += v[i][r] * v[i][r]; scale *= dot(23, v[i].data(), v[i].data()) - in; }
        for (int i = 0; i < y.n; ++i) { y.digits(y.codes[i], b.data()); double t = 1; for (size_t j = 0; j < v.size(); ++j) if (!a[j]) t *= v[j][y.s[j][b[j]].rdm]; x[i] = t; }
        return scale * expect(sec, x);
    };
    auto test = [&](const std::vector<int>& fams, const std::vector<int>& scal, const Vi& support, const std::string& label) {
        Vd d(P.N, 0.0); for (int f : fams) for (int S = 0; S <= P.F[f].sp->Smax; ++S) for (size_t i = 0; i < (size_t)P.F[f].sp->mult[S] * P.F[f].sp->mult[S]; ++i) d[P.F[f].off[S] + i] = nd(rng);
        for (int c : scal) d[P.C[c].off] = nd(rng);
        P.project(d); E.set_params(d); Vd psi[3][3][2]; for (auto& a : psi) for (auto& b : a) for (auto& v : b) { v.assign(23, 0.0); for (int k : support) if (pb.sz[k] == 0) v[k] = nd(rng); double t = std::sqrt(dot(23, v.data(), v.data())); for (double& x : v) x /= t; }
        double tot = 0, mag = 0, part[6] = {};
        auto put = [&](int c, double w, double e) { tot += w * e; mag += std::abs(w * e); part[c] += w * e; };
        for (int bx = 0; bx < 3; ++bx) for (int by = 0; by < 3; ++by) for (int z = 0; z < 2; ++z) {
            auto at = [&](int dx, int dy, int dz, int o) { // plaquette at local offset (dx, dy, dz) of a cluster turned by o
                for (int i = 0; i < o; ++i) { int t = dx; dx = -dy; dy = t; } if (z == 1) { int t = dx; dx = -dy; dy = -t; }
                return turn(psi[(bx + dx + 9) % 3][(by + dy + 9) % 3][(z + dz) % 2], dz ? o : -o); };
            put(0, 1.0, expect(V2, spins(at(0, 0, 0, 0), at(0, 0, 1, 0))));
            put(1, 0.25, cluster("L32D", {at(0, 0, 0, 0), at(1, 0, 0, 0), at(0, 1, 0, 0), at(1, 1, 0, 0)}, Vi(4, 0)));
            if (support.size() <= 5) { std::vector<Vd> v; for (int dz = 0; dz < 2; ++dz) for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) v.push_back(at(dx, dy, dz, 0)); put(2, 0.25, cluster("L43D", v, Vi(8, 0))); }
            for (int o = 0; o < 2; ++o) {
                put(3, 0.25, expect(H2, spins(at(0, 0, 0, o), at(1, 0, 0, o))));
                put(4, 0.25, cluster("L33D", {at(0, 0, 0, o), at(1, 0, 0, o), at(0, 0, 1, o), at(1, 0, 1, o)}, Vi(4, 0)));
                if (support.size() <= 12) { std::vector<Vd> v; for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 3; ++dx) v.push_back(at(dx, dy, 0, o)); for (const auto& a : asg) put(5, 0.25, cluster("L42D", v, a)); }
            }
        }
        printf("  %-6s lattice sum %+.2e, sum of magnitudes %.2e   (L2V %+.3e L32D %+.3e L43D %+.3e L2H %+.3e L33D %+.3e L42D %+.3e)\n", label.c_str(), tot, mag, part[0], part[1], part[2], part[3], part[4], part[5]);
    };
    auto fam2 = [&](const F2& f, const Vi& sup) { std::set<int> F{f.PP}, C; for (int q = 0; q < 3; ++q) { F.insert(f.PQ[q]); F.insert(f.QP[q]); for (int r = 0; r < 3; ++r) C.insert(f.QQ[q][r]); } test({F.begin(), F.end()}, {C.begin(), C.end()}, sup, f.name); };
    printf("lattice sum of each operator family in random product states\n");
    fam2(s.MH2D, s.K23); fam2(s.MH3D, s.K23); fam2(s.MV, s.K23); fam2(s.UH3D, s.K5); fam2(s.UV3D, s.K5); test({s.W4H3D}, {}, s.K5, "W4H3D"); test({s.W4V3D}, {}, s.K5, "W4V3D");
    if (!s.het) { fam2(s.U2D, s.K6); test({s.W42D}, {}, s.K6, "W42D"); } else { fam2(s.Uoc, s.K12); fam2(s.Uoo, s.K12); fam2(s.Ucc, s.K12); test({s.W4het}, {}, s.K12, "W4het"); }
}
#include "phase50_loop.hpp"
