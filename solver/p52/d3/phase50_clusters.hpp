// Clusters, operator families and symmetry sectors of Phase 50 (included by phase50.cpp).
static constexpr double G_J = 0.63, H_J = 1.0; // h enters through the parameters one = h and alpha = h * (share of the vertical bonds moved to L2V)

struct Loc { int rdm, q, sz; };          // rdm >= 0: kept plaquette state; -1: outside it, spin class q = 0, 1, >=2
struct Sys {
    std::vector<std::vector<Loc>> s; Vi codes, idx; int tot = 1, n = 0;
    void init() {
        for (auto& x : s) tot *= (int)x.size();
        idx.assign(tot, -1); Vi b(s.size());
        for (int c = 0; c < tot; ++c) { digits(c, b.data()); int M = 0; for (size_t i = 0; i < s.size(); ++i) M += s[i][b[i]].sz; if (M == 0) { idx[c] = n++; codes.push_back(c); } }
    }
    void digits(int c, int* b) const { for (int i = (int)s.size() - 1; i >= 0; --i) { b[i] = c % (int)s[i].size(); c /= (int)s[i].size(); } }
    int stride(int site) const { int r = 1; for (int i = (int)s.size() - 1; i > site; --i) r *= (int)s[i].size(); return r; }
};

// Two-plaquette operator family, block-diagonal between kept states and the discarded spin classes on each plaquette.
struct F2 { std::string name; Vi Ku, Kv; int PP; int PQ[3], QP[3], QQ[3][3]; const Space *spPP, *spU, *spV; int kQP; };

struct Setup {
    PopTable pt12{12}, pt8{8}, pt6{6}, pt4{4};
    SU2Projector8 proj8; SU2Projector12 proj12; Plaq4Basis23 pb;
    std::unique_ptr<SubSpace4<6>> old6; std::unique_ptr<SubSpace4<5>> old5;
    std::map<std::vector<Vi>, std::unique_ptr<Space>> spaces; std::map<std::tuple<const Space*, char, int>, std::unique_ptr<UVar>> uvars;
    std::map<std::pair<const UVar*, FamList>, int> opidx;
    Space sp8, sp12; std::array<Vd, 4> Rk;
    Engine E; bool het = false;
    int H8, O4, WP, WB, O4R, WC, WV, O6, W6, W42D = -1, W4H3D, W4V3D, W4het = -1, one, cv0, alpha, ct1, ct2;
    F2 MH2D, MH3D, MV, U2D, UH3D, UV3D, Uoc, Uoo, Ucc;
    ProdBasis prod; std::vector<Vi> flip16; Sys sys2;
    std::vector<std::unique_ptr<Sz0Space>> sp16; std::vector<EnvSpace18> env;
    const Vi K23 = [] { Vi v(23); std::iota(v.begin(), v.end(), 0); return v; }();
    const Vi K6 = {0, 1, 2, 6, 7, 8}, K5 = {0, 1, 6, 7, 8}, K12 = {0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14};

    const Space* space(const std::vector<Vi>& K) { auto& p = spaces[K]; if (!p) p = std::make_unique<Space>(product_space(pb, K)); return p.get(); }
    double Rel(int k, const Space& sp, int ci, int cj) const {
        double v = 1; for (int s = (int)sp.K.size() - 1; s >= 0; --s) { int d = (int)sp.K[s].size(); v *= Rk[k][sp.K[s][ci % d] * 23 + sp.K[s][cj % d]]; ci /= d; cj /= d; if (v == 0) return 0; }
        return v;
    }
    const UVar* uvar(const Space* sp, int k) {
        k &= 3; auto& p = uvars[{sp, 'R', k}];
        if (!p) {
            std::function<double(int, int)> R;
            if (sp == &sp8) { const auto& pm = k == 1 ? proj8.r90 : (k == 2 ? proj8.r180 : proj8.r270); R = [&pm](int i, int j) { return pm[i] == j ? 1.0 : 0.0; }; }
            else R = [this, k, sp](int i, int j) { return Rel(k, *sp, i, j); };
            p = std::make_unique<UVar>(make_uvar(*sp, k ? &R : nullptr));
        }
        return p.get();
    }
    int op(const Space* sp, int k, FamList f) {
        const UVar* u = uvar(sp, k); auto key = std::make_pair(u, f); auto it = opidx.find(key); if (it != opidx.end()) return it->second;
        E.ops.push_back({u, std::move(f), {}}); return opidx[key] = (int)E.ops.size() - 1;
    }
    Rep rep(const Space& sp, const std::function<double(int, int)>& L) const {
        Rep out;
        for (int S = 0; S <= sp.Smax; ++S) {
            const Vi& st = sp.st[S + sp.Smax]; int n = (int)st.size(), m = sp.mult[S]; Vd A((size_t)n * n), T((size_t)m * n), R((size_t)m * m);
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A[(size_t)i * n + j] = L(st[i], st[j]);
            gemm(false, false, m, n, n, 1.0, sp.U[S][2 * S].data(), n, A.data(), n, 0.0, T.data(), n);
            gemm(false, true, m, m, n, 1.0, T.data(), n, sp.U[S][2 * S].data(), n, 0.0, R.data(), m); out.push_back(std::move(R));
        }
        return out;
    }
    // Site permutation combined with R90^k on every site: slot j of the row state is matched with slot perm[j] of the column state.
    Rep rep_perm(const Space& sp, Vi perm, std::vector<int> k) const {
        int ns = (int)sp.K.size();
        return rep(sp, [&, ns](int ci, int cj) {
            int bi[4], bj[4]; for (int s = ns - 1; s >= 0; --s) { int d = (int)sp.K[s].size(); bi[s] = sp.K[s][ci % d]; bj[s] = sp.K[s][cj % d]; ci /= d; cj /= d; }
            double v = 1; for (int s = 0; s < ns && v != 0; ++s) v *= Rk[k[s] & 3][bi[perm[s]] * 23 + bj[s]];
            return v;
        });
    }

    F2 make_f2(const std::string& nm, Vi Ku, Vi Kv, double met, bool qp_same, int kQP) {
        F2 f; f.name = nm; f.Ku = Ku; f.Kv = Kv; f.kQP = kQP; f.spPP = space({Ku, Kv}); f.spU = space({Ku}); f.spV = space({Kv});
        ParamSet& P = E.P; f.PP = P.add(nm + ".PP", f.spPP, met, true);
        for (int q = 0; q < 3; ++q) { f.PQ[q] = P.add(nm + ".PQ" + std::to_string(q), f.spU, met, true); P.F[f.PQ[q]].zero_vac = false; }
        for (int q = 0; q < 3; ++q) { f.QP[q] = f.PQ[q]; if (!qp_same) { f.QP[q] = P.add(nm + ".QP" + std::to_string(q), f.spV, met, true); P.F[f.QP[q]].zero_vac = false; } }
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) f.QQ[a][b] = (qp_same && b < a) ? f.QQ[b][a] : P.add_scalar(nm + ".QQ" + std::to_string(a) + std::to_string(b), met);
        return f;
    }

    // ---- gather tables on plaquette systems
    Slices slices(const Sys& y, const Vi& act, const std::vector<const Vi*>& K, const Space& sp, int osite = -1, const Vi* Ko = nullptr, int oq = 0) const {
        int ns = (int)y.s.size(), na = (int)act.size(), L = sp.Smax; std::vector<Vi> kp(na);
        auto keptpos = [](const Vi& Kx, int r) { if (r < 0) return -1; auto it = std::find(Kx.begin(), Kx.end(), r); return it == Kx.end() ? -1 : int(it - Kx.begin()); };
        for (int a = 0; a < na; ++a) for (const Loc& l : y.s[act[a]]) kp[a].push_back(keptpos(*K[a], l.rdm));
        int ltot = 1; for (auto* k : K) ltot *= (int)k->size();
        Vi lM(ltot), lr(ltot); for (int M = -L; M <= L; ++M) for (int i = 0; i < sp.na(M); ++i) { lM[sp.st[M + L][i]] = M; lr[sp.st[M + L][i]] = i; }
        std::vector<char> ook; if (osite >= 0) for (const Loc& l : y.s[osite]) ook.push_back(keptpos(*Ko, l.rdm) < 0 && l.q == oq);
        Vi str(na); for (int a = 0; a < na; ++a) str[a] = y.stride(act[a]);
        std::vector<int> envid(y.tot, -1), ne(2 * L + 1, 0); std::vector<std::array<int, 3>> ent; ent.reserve(y.n); Vi b(ns);
        for (int i = 0; i < y.n; ++i) {
            int c = y.codes[i]; y.digits(c, b.data()); if (osite >= 0 && !ook[b[osite]]) continue;
            int lc = 0, key = c; bool ok = true;
            for (int a = 0; a < na; ++a) { int p = kp[a][b[act[a]]]; if (p < 0) { ok = false; break; } lc = lc * (int)K[a]->size() + p; key -= b[act[a]] * str[a]; }
            if (!ok) continue;
            int M = lM[lc] + L; int& id = envid[key]; if (id < 0) id = ne[M]++;
            ent.push_back({M, lr[lc], id});
            codes_tmp.push_back(i);
        }
        auto out = std::make_shared<std::vector<Slice>>(); Vi at(2 * L + 1, -1);
        for (int M = 0; M <= 2 * L; ++M) if (ne[M]) { at[M] = (int)out->size(); out->push_back({M - L, ne[M], Vi((size_t)sp.na(M - L) * ne[M], -1)}); }
        for (size_t e = 0; e < ent.size(); ++e) { Slice& sl = (*out)[at[ent[e][0]]]; sl.tab[(size_t)ent[e][1] * sl.ne + ent[e][2]] = codes_tmp[e]; }
        codes_tmp.clear();
        for (auto& sl : *out) for (int t : sl.tab) assert(t >= 0);
        return out;
    }
    static inline thread_local Vi codes_tmp;

    void add_term(Sector& s, int o, int prep, Slices sl) { if (!sl->empty()) s.terms.push_back({o, prep, sl}); }

    // Operator R90^k O R90^-k of family f acting with its first slot on site u and its second on site v.
    void add_pair(Sector& s, const Sys& y, int u, int v, const F2& f, double c, int k, int prep) {
        auto has = [&](int site, const Vi& K, bool kept, int q) { for (const Loc& l : y.s[site]) { bool in = l.rdm >= 0 && std::count(K.begin(), K.end(), l.rdm); if (kept ? in : (!in && l.q == q)) return true; } return false; };
        bool ku = has(u, f.Ku, true, 0), kv = has(v, f.Kv, true, 0);
        if (ku && kv) add_term(s, op(f.spPP, k, {{f.PP, c}}), prep, slices(y, {u, v}, {&f.Ku, &f.Kv}, *f.spPP));
        for (int q = 0; q < 3; ++q) {
            if (ku && has(v, f.Kv, false, q)) add_term(s, op(f.spU, k, {{f.PQ[q], c}}), prep, slices(y, {u}, {&f.Ku}, *f.spU, v, &f.Kv, q));
            if (kv && has(u, f.Ku, false, q)) add_term(s, op(f.spV, k + f.kQP, {{f.QP[q], c}}), prep, slices(y, {v}, {&f.Kv}, *f.spV, u, &f.Ku, q));
        }
        for (int qa = 0; qa < 3; ++qa) for (int qb = 0; qb < 3; ++qb) {
            if (!has(u, f.Ku, false, qa) || !has(v, f.Kv, false, qb)) continue;
            auto A = std::make_shared<Csr>(); int cnt = 0; Vi b(y.s.size());
            auto out = [&](const Loc& l, const Vi& K, int q) { return !(l.rdm >= 0 && std::count(K.begin(), K.end(), l.rdm)) && l.q == q; };
            for (int i = 0; i < y.n; ++i) {
                y.digits(y.codes[i], b.data());
                if (out(y.s[u][b[u]], f.Ku, qa) && out(y.s[v][b[v]], f.Kv, qb)) { A->col.push_back(i); A->val.push_back(1.0); ++cnt; }
                A->ptr.push_back(cnt);
            }
            if (cnt) s.st.push_back({{{f.QQ[qa][qb], c}}, prep, cnt == y.n ? nullptr : A});
        }
    }
    void add_quad(Sector& s, const Sys& y, const Vi& sites, int fam, double c, int k) {
        const Space* sp = E.P.F[fam].sp; std::vector<const Vi*> K; for (const Vi& x : sp->K) K.push_back(&x);
        for (int j = 0; j < 4; ++j) { bool any = false; for (const Loc& l : y.s[sites[j]]) any |= l.rdm >= 0 && std::count(K[j]->begin(), K[j]->end(), l.rdm); if (!any) return; }
        add_term(s, op(sp, k, {{fam, c}}), 0, slices(y, sites, K, *sp));
    }

    // Product sectors of a plaquette cluster: each site is kept (0) or in a discarded class (1..3), up to the given site permutations.
    std::vector<Vi> assignments(int ns, const std::vector<Vi>& perms) const {
        std::vector<Vi> out; int tot = 1 << (2 * ns);
        for (int c = 0; c < tot; ++c) {
            Vi a(ns); for (int i = 0; i < ns; ++i) a[i] = (c >> (2 * (ns - 1 - i))) & 3;
            bool canon = true;
            for (const auto& p : perms) { Vi b(ns); for (int i = 0; i < ns; ++i) b[p[i]] = a[i]; if (b < a) { canon = false; break; } }
            if (canon) out.push_back(a);
        }
        return out;
    }
    struct Plaq { int cl; std::vector<Vi> kept; std::function<void(Sector&, const Sys&)> fill; };
    std::map<std::string, Plaq> plaq;
    Sector make_plaq(const std::string& nm, const Vi& a) {
        const Plaq& q = plaq[nm]; Sys y; int nk = 0; std::string lab;
        for (size_t i = 0; i < a.size(); ++i) {
            std::vector<Loc> l; if (a[i] == 0) for (int r : q.kept[i]) l.push_back({r, pb.spin_q[r], pb.sz[r]}); else { l.push_back({-1, a[i] - 1, 0}); ++nk; }
            y.s.push_back(l); lab += "P012"[a[i]];
        }
        y.init(); Sector s; s.name = nm + ":" + lab; s.cl = q.cl; s.n = y.n; if (nk == 0) s.zero = y.idx[0];
        q.fill(s, y); return s;
    }
    void plaq_sectors(const std::string& nm, int cl, const std::vector<Vi>& Kept, const std::vector<Vi>& perms, const std::function<void(Sector&, const Sys&)>& fill) {
        plaq[nm] = {cl, Kept, fill};
        for (const Vi& a : assignments((int)Kept.size(), perms)) E.sec.push_back(make_plaq(nm, a));
    }

    // ---- spin systems
    template <class Index> static Slices spin_slices(const std::vector<std::vector<uint32_t>>& groups, const std::vector<int>& act, const std::vector<Vi>& st, int Smax, Index&& index) {
        auto out = std::make_shared<std::vector<Slice>>(); uint32_t mask = 0; for (int b : act) mask |= 1u << b;
        int nb = (int)act.size(); std::vector<uint32_t> scat(1 << nb, 0); for (int p = 0; p < (1 << nb); ++p) for (int b = 0; b < nb; ++b) if ((p >> b) & 1) scat[p] |= 1u << act[b];
        for (size_t g = 0; g < groups.size(); ++g) {
            std::map<int, std::vector<uint32_t>> envs;
            for (uint32_t s : groups[g]) {
                int p = 0; for (int b = 0; b < nb; ++b) p |= ((s >> act[b]) & 1) << b;
                int M = __builtin_popcount(p) - Smax; if (p == st[M + Smax][0]) envs[M].push_back(s & ~mask);
            }
            for (auto& [M, ev] : envs) {
                const Vi& rows = st[M + Smax]; Slice sl{M, (int)ev.size(), Vi(rows.size() * ev.size())};
                for (size_t a = 0; a < rows.size(); ++a) for (size_t e = 0; e < ev.size(); ++e) sl.tab[a * ev.size() + e] = index((int)g, ev[e] | scat[rows[a]]);
                out->push_back(std::move(sl));
            }
        }
        return out;
    }
    static std::vector<int> bits(const std::vector<std::pair<int, int>>& dimers) { std::vector<int> b; for (auto [d, f] : dimers) { b.push_back(2 * d + (f ? 1 : 0)); b.push_back(2 * d + (f ? 0 : 1)); } return b; }
    static void coalesce(std::map<int, double>& row, Csr& A) { for (auto [c, v] : row) if (v != 0) { A.col.push_back(c); A.val.push_back(v); } A.ptr.push_back((int)A.col.size()); row.clear(); }

    void build(bool het_) {
        het = het_; const double g = G_J, h = H_J;
        proj8.load("su2_8spin_U.bin"); proj12.load("su2_12spin.bin", pt12); pb.init("rdm23_basis.bin", pt8, proj8);
        old6 = std::make_unique<SubSpace4<6>>(); old6->init(pb, {0, 1, 2, 6, 7, 8}); old5 = std::make_unique<SubSpace4<5>>(); old5->init(pb, {0, 1, 6, 7, 8});
        Rk[0].assign(529, 0.0); for (int i = 0; i < 23; ++i) Rk[0][i * 24] = 1; Rk[1] = pb.R90; Rk[2] = pb.R180; Rk[3] = pb.R270;
        for (auto& R : Rk) for (double& x : R) if (std::abs(x) < 1e-12) x = 0;
        sp8 = space8(pt8, proj8);
        sp12.Smax = 6; sp12.st = pt12.states_by_pc; sp12.mult.assign(proj12.mults.begin(), proj12.mults.end());
        for (auto& u : proj12.U) sp12.U.push_back(u);
        // 12-spin basis adapted to the mirror so that mirror-even operators are block-diagonal by parity
        std::vector<Vi> parity(7);
        for (int S = 0; S <= 6; ++S) {
            int m = sp12.mult[S], pc = S + 6, n = (int)sp12.st[pc].size(); const Vd& U = sp12.U[S][2 * S]; Vd T((size_t)m * n), R((size_t)m * m), w;
            for (int a = 0; a < m; ++a) for (int i = 0; i < n; ++i) T[(size_t)a * n + i] = U[(size_t)a * n + proj12.mx_perm[pc][i]];
            gemm(false, true, m, m, n, 1.0, T.data(), n, U.data(), n, 0.0, R.data(), m);
            Vd Q((size_t)m * m, 0.0); int o = S == 0 ? 1 : 0, mm = m - o; if (o) Q[0] = 1;
            Vd B((size_t)mm * mm); for (int a = 0; a < mm; ++a) for (int b = 0; b < mm; ++b) B[(size_t)a * mm + b] = 0.5 * (R[(size_t)(a + o) * m + b + o] + R[(size_t)(b + o) * m + a + o]);
            eigh(mm, B, w); parity[S].assign(m, R[0] > 0 ? 1 : -1);
            for (int a = 0; a < mm; ++a) { assert(std::abs(std::abs(w[a]) - 1) < 1e-8); parity[S][a + o] = w[a] > 0 ? 1 : -1; for (int b = 0; b < mm; ++b) Q[(size_t)(a + o) * m + b + o] = B[(size_t)a * mm + b]; }
            for (auto& u : sp12.U[S]) { int c = (int)(u.size() / m); Vd V(u.size()); gemm(false, false, m, c, m, 1.0, Q.data(), m, u.data(), c, 0.0, V.data(), c); u = std::move(V); }
        }

        ParamSet& P = E.P;
        auto rot8 = [&](int k) { const auto& pm = k == 1 ? proj8.r90 : (k == 2 ? proj8.r180 : proj8.r270); return rep(sp8, [&pm](int i, int j) { return pm[i] == j ? 1.0 : 0.0; }); };
        std::vector<Rep> c4 = {rot8(1), rot8(2), rot8(3)}, c2 = {rot8(2)};
        H8 = P.add("H8", &sp8, 1, true); P.F[H8].frozen = true;
        O4 = P.add("O4", &sp8, 2, true); P.F[O4].stages = {c4}; P.F[O4].traceless = true;
        WP = P.add("WP", &sp8, 1, true); P.F[WP].stages = {c4};
        WB = P.add("WB", &sp8, 1, true); P.F[WB].stages = {c2};
        O4R = P.add("O4R", &sp8, 1, true); P.F[O4R].stages = {c4}; P.F[O4R].traceless = true;
        WC = P.add("WC", &sp8, 1, true); P.F[WC].stages = {c4};
        WV = P.add("WV", &sp8, 1, true); P.F[WV].zero_vac = false;
        O6 = P.add("O6", &sp12, 1, true); P.F[O6].parity = parity; W6 = P.add("W6", &sp12, 1, true); P.F[W6].parity = parity;
        auto swap = [&](const F2& f, int k) { return rep_perm(*f.spPP, {1, 0}, {k, k}); };
        MH2D = make_f2("MH2D", K23, K23, 1, true, 2); P.F[MH2D.PP].stages = {{swap(MH2D, 2)}};
        MH3D = make_f2("MH3D", K23, K23, 1, true, 2); P.F[MH3D.PP].stages = {{swap(MH3D, 2)}};
        MV = make_f2("MV", K23, K23, 1, true, 0);
        P.F[MV.PP].stages = {{swap(MV, 0)}, {rep_perm(*MV.spPP, {0, 1}, {1, 3}), rep_perm(*MV.spPP, {0, 1}, {2, 2}), rep_perm(*MV.spPP, {0, 1}, {3, 1})}};
        for (int q = 0; q < 3; ++q) P.F[MV.PQ[q]].stages = {{rep_perm(*MV.spU, {0}, {1}), rep_perm(*MV.spU, {0}, {2}), rep_perm(*MV.spU, {0}, {3})}};
        UH3D = make_f2("UH3D", K5, K5, 0.25, true, 0); P.F[UH3D.PP].stages = {{swap(UH3D, 0)}};
        UV3D = make_f2("UV3D", K5, K5, 0.25, true, 0); P.F[UV3D.PP].stages = {{swap(UV3D, 0)}, {rep_perm(*UV3D.spPP, {0, 1}, {1, 1})}};
        const Space* q5 = space({K5, K5, K5, K5});
        std::vector<Rep> C4q5 = {rep_perm(*q5, {1, 3, 0, 2}, {1, 1, 1, 1}), rep_perm(*q5, {3, 2, 1, 0}, {2, 2, 2, 2}), rep_perm(*q5, {2, 0, 3, 1}, {3, 3, 3, 3})};
        W4H3D = P.add("W4H3D", q5, 1.0 / 9, false); P.F[W4H3D].stages = {C4q5, {rep_perm(*q5, {1, 0, 3, 2}, {0, 0, 0, 0})}};
        W4V3D = P.add("W4V3D", q5, 1.0 / 9, false); P.F[W4V3D].stages = {{rep_perm(*q5, {1, 0, 3, 2}, {0, 0, 0, 0})}, {rep_perm(*q5, {2, 3, 0, 1}, {1, 1, 1, 1})}};
        if (!het) {
            U2D = make_f2("U2D", K6, K6, 0.25, true, 0); P.F[U2D.PP].stages = {{swap(U2D, 0)}};
            const Space* q6 = space({K6, K6, K6, K6}); W42D = P.add("W42D", q6, 1.0 / 9, false);
            P.F[W42D].stages = {{rep_perm(*q6, {1, 3, 0, 2}, {1, 1, 1, 1}), rep_perm(*q6, {3, 2, 1, 0}, {2, 2, 2, 2}), rep_perm(*q6, {2, 0, 3, 1}, {3, 3, 3, 3})}, {rep_perm(*q6, {1, 0, 3, 2}, {0, 0, 0, 0})}};
        } else {
            Uoc = make_f2("Uoc", K6, K12, 0.25, false, 0); Uoo = make_f2("Uoo", K6, K6, 0.25, false, 0);
            Ucc = make_f2("Ucc", K12, K12, 0.25, true, 2); P.F[Ucc.PP].stages = {{swap(Ucc, 2)}};
            W4het = P.add("W4het", space({K6, K12, K6, K12}), 1.0 / 9, false);
        }
        one = P.add_scalar("one", 1, true); cv0 = P.add_scalar("cv0", 16); alpha = P.add_scalar("alpha", 4); ct1 = P.add_scalar("ct1", 16); ct2 = P.add_scalar("ct2", 16);
        P.finish();

        build_L1(g, h); build_L2(h);
        const Vi all4[4] = {K23, K23, K23, K23}; std::vector<Vi> kept4(all4, all4 + 4);
        plaq_sectors("L32D", 3, kept4, {{1, 3, 0, 2}, {3, 2, 1, 0}, {2, 0, 3, 1}}, [=, this](Sector& s, const Sys& y) {
            add_pair(s, y, 0, 1, MH2D, 0.5, 0, 0); add_pair(s, y, 2, 3, MH2D, 0.5, 0, 0); add_pair(s, y, 0, 2, MH2D, 0.5, 1, 0); add_pair(s, y, 1, 3, MH2D, 0.5, 1, 0);
            add_quad(s, y, {0, 1, 2, 3}, W4H3D, -1.0, 0);
            if (!het) add_quad(s, y, {0, 1, 2, 3}, W42D, -1.0, 0);
            else { const int o[4][4] = {{0, 1, 2, 3}, {1, 3, 0, 2}, {3, 2, 1, 0}, {2, 0, 3, 1}}; for (int k = 0; k < 4; ++k) add_quad(s, y, Vi(o[k], o[k] + 4), W4het, -0.25, k); }
        });
        plaq_sectors("L33D", 4, kept4, {{1, 0, 3, 2}, {2, 3, 0, 1}, {3, 2, 1, 0}}, [=, this](Sector& s, const Sys& y) {
            add_pair(s, y, 0, 1, MH3D, 0.5, 0, 0); add_pair(s, y, 2, 3, MH3D, 0.5, 3, 0); add_pair(s, y, 0, 2, MV, 0.5, 0, 0); add_pair(s, y, 1, 3, MV, 0.5, 0, 0);
            add_quad(s, y, {0, 1, 2, 3}, W4V3D, -1.0, 0);
        });
        const double u = 1.0 / 7;
        if (!het) plaq_sectors("L42D", 5, std::vector<Vi>(6, K6), {{2, 1, 0, 5, 4, 3}, {3, 4, 5, 0, 1, 2}, {5, 4, 3, 2, 1, 0}}, [=, this](Sector& s, const Sys& y) {
            for (int e = 0; e < 7; ++e) add_pair(s, y, L4_EUv[e], L4_EVv[e], U2D, u, e < 4 ? 0 : 1, 0);
            add_quad(s, y, {0, 1, 3, 4}, W42D, 0.25, 0); add_quad(s, y, {1, 2, 4, 5}, W42D, 0.25, 0);
        });
        else plaq_sectors("L42D", 5, {K6, K12, K6, K6, K12, K6}, {{5, 4, 3, 2, 1, 0}}, [=, this](Sector& s, const Sys& y) {
            add_pair(s, y, 0, 1, Uoc, u, 0, 0); add_pair(s, y, 3, 4, Uoc, u, 0, 0); add_pair(s, y, 5, 4, Uoc, u, 2, 0); add_pair(s, y, 2, 1, Uoc, u, 2, 0);
            add_pair(s, y, 0, 3, Uoo, u, 1, 0); add_pair(s, y, 5, 2, Uoo, u, 3, 0); add_pair(s, y, 1, 4, Ucc, u, 1, 0);
            add_quad(s, y, {0, 1, 3, 4}, W4het, 0.25, 0); add_quad(s, y, {5, 4, 2, 1}, W4het, 0.25, 2);
        });
        std::vector<Vi> G16;
        {
            auto id = [](int x, int y, int z) { return x + 2 * y + 4 * z; }; std::set<Vi> G; Vi e(8); std::iota(e.begin(), e.end(), 0); G.insert(e);
            Vi a(8), b(8), c(8), r(8); for (int z = 0; z < 2; ++z) for (int y = 0; y < 2; ++y) for (int x = 0; x < 2; ++x) { int i = id(x, y, z); a[i] = id(1 - x, y, z); b[i] = id(x, 1 - y, z); c[i] = id(x, y, 1 - z); r[i] = id(1 - y, x, z); }
            for (size_t last = 0; last != G.size();) { last = G.size(); std::vector<Vi> cur(G.begin(), G.end()); for (auto& p : cur) for (auto* q : {&a, &b, &c, &r}) { Vi t(8); for (int i = 0; i < 8; ++i) t[i] = (*q)[p[i]]; G.insert(t); } }
            assert(G.size() == 16); G16.assign(G.begin(), G.end());
        }
        const int U_[12] = {0, 2, 4, 5, 0, 1, 4, 6, 0, 1, 2, 3}, V_[12] = {1, 3, 6, 7, 2, 3, 5, 7, 4, 5, 6, 7}, T_[12] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2};
        const int Fc[6][4] = {{0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 4, 5}, {2, 3, 6, 7}, {0, 2, 4, 6}, {1, 3, 5, 7}};
        plaq_sectors("L43D", 6, std::vector<Vi>(8, K5), G16, [=, this](Sector& s, const Sys& y) {
            for (int e = 0; e < 12; ++e) add_pair(s, y, U_[e], V_[e], T_[e] == 2 ? UV3D : UH3D, T_[e] == 2 ? 0.5 : 0.25, T_[e] == 1 ? 1 : 0, 0);
            for (int f = 0; f < 6; ++f) add_quad(s, y, Vi(Fc[f], Fc[f] + 4), f < 2 ? W4H3D : W4V3D, 0.5, f == 1 || f >= 4 ? 1 : 0);
        });
    }
    static constexpr int L4_EUv[7] = {0, 1, 3, 4, 0, 1, 2}, L4_EVv[7] = {1, 2, 4, 5, 3, 4, 5};

    void build_L1(double g, double h) {
        const std::vector<std::vector<std::pair<int, int>>> sq = {{{0,0},{1,0},{2,0},{3,0}}, {{0,1},{4,1},{5,1},{6,1}}, {{0,1},{4,0},{7,1},{3,0}}, {{0,0},{1,1},{8,0},{6,1}}};
        const std::vector<std::vector<std::pair<int, int>>> rc = {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}, {{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}, {{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}, {{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}};
        for (int Se = 0; Se < 3; ++Se) env.emplace_back(Se);
        const int cases[5][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 2}, {1, 2}};
        std::array<std::vector<Slices>, 3> sqs, rcs; std::array<std::array<std::shared_ptr<Csr>, 4>, 3> csr; // P_T(0), T0.Te, neighbours, diagonals
        for (int Se = 0; Se < 3; ++Se) {
            const EnvSpace18& e = env[Se]; auto index = [&](int im, uint32_t s) { return e.m_offset[im] + e.state_to_idx_18[s]; };
            for (auto& x : sq) sqs[Se].push_back(spin_slices(e.states_m, bits(x), sp8.st, 4, index));
            for (auto& x : rc) rcs[Se].push_back(spin_slices(e.states_m, bits(x), sp12.st, 6, index));
            for (auto& c : csr[Se]) c = std::make_shared<Csr>();
            const int cls[9] = {1, 2, 3, 2, 2, 3, 2, 3, 3}; std::map<int, double> row[4];
            for (int im = 0; im <= 2 * Se; ++im) for (uint32_t s : e.states_m[im]) {
                double M = im - Se; int i = index(im, s), b0 = s & 1, b1 = (s >> 1) & 1;
                if (b0 == b1) row[0][i] = 1; else { row[0][i] = 0.5; row[0][index(im, s ^ 3u)] = 0.5; }
                if (Se) for (int d = 0; d < 9; ++d) {
                    auto& r = row[cls[d]]; int t0 = (s >> (2 * d)) & 1, t1 = (s >> (2 * d + 1)) & 1; r[i] += ((t0 + t1) - 1.0) * M;
                    double cm = im > 0 ? std::sqrt(Se * (Se + 1) - M * (M - 1)) : 0, cp = im < 2 * Se ? std::sqrt(Se * (Se + 1) - M * (M + 1)) : 0;
                    for (int a = 0; a < 2; ++a) { uint32_t m = 1u << (2 * d + a); bool up = s & m; if (!up && cm > 0) r[index(im - 1, s | m)] += 0.5 * cm; if (up && cp > 0) r[index(im + 1, s ^ m)] += 0.5 * cp; }
                }
                for (int c = 0; c < 4; ++c) coalesce(row[c], *csr[Se][c]);
            }
        }
        const char* nm[5] = {"L1:S0", "L1:S1", "L1:S2", "L1:S0n2", "L1:S1n2"};
        for (int c = 0; c < 5; ++c) {
            int Se = cases[c][0]; double nud = cases[c][1]; Sector s; s.name = nm[c]; s.cl = 0; s.n = env[Se].dim; if (c == 0) s.phi = env[0].phi_d;
            FamList f = {{H8, 1}, {O4, 1}, {WP, -0.0625}, {WB, -0.125}, {WC, -0.25}}; if (nud) f.push_back({WV, nud});
            for (auto& sl : sqs[Se]) s.terms.push_back({op(&sp8, 0, f), 0, sl});
            for (int r = 0; r < 4; ++r) s.terms.push_back({op(&sp12, 0, {{O6, r < 2 ? 1.0 : -1.0}, {W6, -0.25}}), 0, rcs[Se][r]});
            s.st.push_back({{{cv0, nud}}, 0, nullptr}); s.st.push_back({{{cv0, -2.0}}, 0, csr[Se][0]});
            if (Se) { s.st.push_back({{{one, 0.5 * h}, {alpha, -0.5 * h}}, 0, csr[Se][1]}); s.st.push_back({{{ct1, 1}}, 0, csr[Se][2]}); s.st.push_back({{{ct2, 1}}, 0, csr[Se][3]}); }
            E.sec.push_back(std::move(s));
        }
        // Frozen physical part per plaquette: P_T/4 + g/4 of the triangular bonds
        Mat256 H = mat256_sdot(0, 1); for (int i = 0; i < 256; ++i) { H[i][i] += 0.75; for (int j = 0; j < 256; ++j) H[i][j] *= 0.25; }
        const int bu[8] = {1, 1, 3, 3, 4, 4, 6, 6}, bv[8] = {2, 3, 4, 5, 6, 7, 0, 1};
        for (int b = 0; b < 8; ++b) { Mat256 m = mat256_sdot(bu[b], bv[b]); for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H[i][j] += 0.125 * g * m[i][j]; }
        h8full.resize(65536); for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) h8full[i * 256 + j] = H[i][j];
    }
    Vd h8full;

    void build_L2(double h) {
        sp16.push_back(std::make_unique<Sz0Space>(16)); const Sz0Space& z = *sp16[0]; int n = (int)z.states.size();
        std::vector<std::vector<uint32_t>> grp = {z.states}; auto index = [&](int, uint32_t s) { return z.state_to_idx[s]; };
        Slices A = spin_slices(grp, bits({{0,0},{1,0},{2,0},{3,0}}), sp8.st, 4, index), B = spin_slices(grp, bits({{4,0},{5,0},{6,0},{7,0}}), sp8.st, 4, index), Mid = spin_slices(grp, bits({{4,1},{1,0},{2,1},{7,0}}), sp8.st, 4, index);
        // Orthonormal plaquette basis: the 23 kept states, then the complement sorted by S_z and spin class
        sys2.s.resize(2); std::array<Vi, 9> tpc; std::vector<Loc> loc; for (int k = 0; k < 23; ++k) { loc.push_back({k, pb.spin_q[k], pb.sz[k]}); tpc[pb.sz[k] + 4].push_back(k); }
        for (int pc = 0; pc <= 8; ++pc) {
            int m = (int)pt8.states_by_pc[pc].size(); Vd& Bm = prod.B[pc]; for (int k : tpc[pc]) for (int s : pt8.states_by_pc[pc]) Bm.push_back(pb.V[k * 256 + s]);
            for (int q = 0; q < 3; ++q) { Vd Q = pb.Q_pc[q][pc], w; eigh(m, Q, w); for (int a = 0; a < m; ++a) if (w[a] > 0.5) { tpc[pc].push_back((int)loc.size()); loc.push_back({-1, q, pc - 4}); Bm.insert(Bm.end(), &Q[a * m], &Q[a * m] + m); } }
            assert((int)tpc[pc].size() == m);
        }
        assert(loc.size() == 256); sys2.s[0] = sys2.s[1] = loc; sys2.init(); assert(sys2.n == n);
        for (int pc = 0; pc <= 8; ++pc) {
            int nA = prod.nA[pc] = (int)tpc[pc].size(), nB = prod.nB[pc] = (int)tpc[8 - pc].size(); prod.in[pc].resize(nA * nB); prod.out[pc].resize(nA * nB);
            for (int a = 0; a < nA; ++a) for (int b = 0; b < nB; ++b) {
                prod.in[pc][a * nB + b] = z.state_to_idx[pt8.states_by_pc[pc][a] | (pt8.states_by_pc[8 - pc][b] << 8)];
                prod.out[pc][a * nB + b] = sys2.idx[tpc[pc][a] * 256 + tpc[8 - pc][b]];
            }
        }
        flip16.assign(8, Vi(n)); for (int d = 0; d < 8; ++d) for (int i = 0; i < n; ++i) { uint32_t s = z.states[i]; int t = (s >> (2 * d)) & 3; flip16[d][i] = (t == 0 || t == 3) ? -1 : z.state_to_idx[s ^ (3u << (2 * d))]; }
        auto bond = [&](const std::vector<std::pair<int, int>>& dd) {
            auto C = std::make_shared<Csr>(); std::map<int, double> row;
            for (int i = 0; i < n; ++i) { uint32_t s = z.states[i]; for (auto [u, v] : dd) for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
                int x = 2 * u + a, y = 2 * v + b; if (((s >> x) & 1) == ((s >> y) & 1)) row[i] += 0.25; else { row[i] -= 0.25; row[z.state_to_idx[s ^ (1u << x) ^ (1u << y)]] += 0.5; } } coalesce(row, *C); }
            return C;
        };
        Sector v; v.name = "L2V"; v.cl = 1; v.n = n; v.phi = z.phi_d; v.pb = &prod; v.pt = &flip16;
        v.terms.push_back({op(&sp8, 0, {{WC, 0.5}}), 0, A}); v.terms.push_back({op(&sp8, 0, {{WC, 0.5}}), 0, B});
        const int bt[4] = {4, 7, 6, 5}, tb[4] = {0, 3, 2, 1};
        for (int r = 0; r < 4; ++r) { v.terms.push_back({op(&sp8, r, {{WV, -1}}), 2 + bt[r], A}); v.terms.push_back({op(&sp8, r, {{WV, -1}}), 2 + tb[r], B}); }
        add_pair(v, sys2, 0, 1, MV, -0.5, 0, 1); add_pair(v, sys2, 0, 1, UV3D, -0.5, 0, 1);
        v.st.push_back({{{alpha, 0.25 * h}}, 0, bond({{0,4},{1,7},{2,6},{3,5}})}); v.st.push_back({{{ct1, -1}}, 0, bond({{0,7},{1,4},{1,6},{2,7},{2,5},{3,6},{3,4},{0,5}})}); v.st.push_back({{{ct2, -2}}, 0, bond({{0,6},{2,4},{1,5},{3,7}})});
        E.sec.push_back(std::move(v));
        Sector s; s.name = "L2H"; s.cl = 2; s.n = n; s.phi = z.phi_d; s.pb = &prod;
        s.terms.push_back({op(&sp8, 0, {{WP, 0.25}}), 0, A}); s.terms.push_back({op(&sp8, 0, {{WP, 0.25}}), 0, B}); s.terms.push_back({op(&sp8, 0, {{O4R, 1}}), 0, A}); s.terms.push_back({op(&sp8, 2, {{O4R, 1}}), 0, B}); s.terms.push_back({op(&sp8, 0, {{WB, 1}}), 0, Mid});
        s.terms.push_back({op(&sp12, 0, {{W6, 1}}), 0, spin_slices(grp, bits({{1,0},{4,0},{5,0},{2,0},{7,0},{6,0}}), sp12.st, 6, index)}); s.terms.push_back({op(&sp12, 0, {{W6, 1}}), 0, spin_slices(grp, bits({{7,1},{2,1},{3,1},{4,1},{1,1},{0,1}}), sp12.st, 6, index)});
        add_pair(s, sys2, 0, 1, MH2D, -1, 0, 1); add_pair(s, sys2, 0, 1, MH3D, -1, 0, 1); add_pair(s, sys2, 0, 1, UH3D, -1, 0, 1);
        const double u = 1.0 / 7;
        if (!het) add_pair(s, sys2, 0, 1, U2D, -1, 0, 1);
        else { add_pair(s, sys2, 0, 1, Uoc, -2 * u, 0, 1); add_pair(s, sys2, 1, 0, Uoc, -2 * u, 2, 1); add_pair(s, sys2, 0, 1, Uoo, -u, 0, 1); add_pair(s, sys2, 1, 0, Uoo, -u, 2, 1); add_pair(s, sys2, 0, 1, Ucc, -u, 0, 1); }
        E.sec.push_back(std::move(s));
    }
};
