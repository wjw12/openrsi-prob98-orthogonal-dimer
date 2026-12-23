// Clusters, operator families and sectors: p4/phase50_clusters.hpp (6-state L4_2D only) with switches for L4_2D and L4_3D.
// The couplings enter through two frozen parameters, H8 (g) and "one" (h / H_J), so that they can change at run time.
#pragma once
#include "engine.hpp"
static constexpr double G_J = 0.63, H_J = 0.09;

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
    Space sp8, sp12, spT, spE[3], sp5, spX; std::array<Vd, 4> Rk; // spT: four dimers and the triplet of a fifth; spE[Se]: four dimers and a spin Se
    Engine E; bool l42 = false, l43 = false, c9 = false;
    int WVT, WS;                             // vector part of WV; operator on the side walls of L2V
    // Cluster C9: the cube of L2V and a dimer 8 below dimer 0. It takes over all terms of L2V.
    // G5: plaquette and the dimer above or below its slot 0, eight positions in the cube; G58: the same with dimer 8, on its triplet; PA, PB, W4: plaquettes and side walls; M9: two plaquettes.
    // X1, X20, X21, X22: plaquette and the dimers above and below slot 0, with one triplet or with two triplets of combined spin 0, 1, 2 (in L1 and C9); Y: changes the combined spin by one, odd under the exchange of the two dimers.
    int G5[8], G58, PA, PB, W4[4], X1, X20, X21, X22, Y; F2 M9; std::vector<Rep> c4rep, c4one; Rep wallR, wallM;
    int H8, O4, WP, WB, O4R, WC, WV, O6, W6, W42D = -1, W4H3D, W4V3D, one, cv0, alpha, ct1, ct2;
    F2 MH2D, MH3D, MV, U2D, UH3D, UV3D;
    ProdBasis prod, prod3; std::vector<Vi> flip16; Sys sys2, sys3;
    std::vector<std::unique_ptr<Sz0Space>> sp16; std::vector<EnvSpace18> env;
    const Vi K23 = [] { Vi v(23); std::iota(v.begin(), v.end(), 0); return v; }();
    const Vi K6 = {0, 1, 2, 6, 7, 8}, K5 = {0, 1, 6, 7, 8};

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
    int vector_op(const Space* sp, int Se, double c) { EffOp o{uvar(sp, 0), {}, {}}; o.vec = WVT; o.Se = Se; o.vc = c; E.ops.push_back(std::move(o)); return (int)E.ops.size() - 1; }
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
    using Pairs = std::vector<std::pair<const F2*, double>>;                    // families with the same kept states
    void add_pair(Sector& s, const Sys& y, int u, int v, const F2& f, double c, int k, int prep) { add_pair(s, y, u, v, Pairs{{&f, c}}, k, prep); }
    void add_pair(Sector& s, const Sys& y, int u, int v, const Pairs& fs, int k, int prep) {
        const F2& f = *fs[0].first; auto list = [&](auto&& id) { FamList l; for (auto [g, c] : fs) l.push_back({id(*g), c}); return l; };
        auto has = [&](int site, const Vi& K, bool kept, int q) { for (const Loc& l : y.s[site]) { bool in = l.rdm >= 0 && std::count(K.begin(), K.end(), l.rdm); if (kept ? in : (!in && l.q == q)) return true; } return false; };
        bool ku = has(u, f.Ku, true, 0), kv = has(v, f.Kv, true, 0);
        if (ku && kv) add_term(s, op(f.spPP, k, list([](const F2& g) { return g.PP; })), prep, slices(y, {u, v}, {&f.Ku, &f.Kv}, *f.spPP));
        for (int q = 0; q < 3; ++q) {
            if (ku && has(v, f.Kv, false, q)) add_term(s, op(f.spU, k, list([q](const F2& g) { return g.PQ[q]; })), prep, slices(y, {u}, {&f.Ku}, *f.spU, v, &f.Kv, q));
            if (kv && has(u, f.Ku, false, q)) add_term(s, op(f.spV, k + f.kQP, list([q](const F2& g) { return g.QP[q]; })), prep, slices(y, {v}, {&f.Kv}, *f.spV, u, &f.Ku, q));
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
            if (cnt) s.st.push_back({list([qa, qb](const F2& g) { return g.QQ[qa][qb]; }), prep, cnt == y.n ? nullptr : A});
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
    // the same for four dimers and the spin Se of the outer dimers
    static Slices env_slices(const EnvSpace18& e, const std::vector<int>& act, const Space& sp) {
        auto out = std::make_shared<std::vector<Slice>>(); uint32_t mask = 0; for (int b : act) mask |= 1u << b; uint32_t scat[256] = {}; for (int p = 0; p < 256; ++p) for (int b = 0; b < 8; ++b) if ((p >> b) & 1) scat[p] |= 1u << act[b];
        for (int M = -sp.Smax; M <= sp.Smax; ++M) {
            const Vi& rows = sp.st[M + sp.Smax]; std::vector<uint32_t> ev; for (uint32_t s = 0; s < (1u << 18); ++s) if (!(s & mask) && __builtin_popcount(s) == 5 - M) ev.push_back(s);
            if (ev.empty()) continue; Slice sl{M, (int)ev.size(), Vi(rows.size() * ev.size())};
            for (size_t a = 0; a < rows.size(); ++a) for (size_t j = 0; j < ev.size(); ++j) sl.tab[a * ev.size() + j] = e.m_offset[rows[a] >> 8] + e.state_to_idx_18[ev[j] | scat[rows[a] & 255]];
            out->push_back(std::move(sl));
        }
        return out;
    }
    static std::vector<int> bits(const std::vector<std::pair<int, int>>& dimers) { std::vector<int> b; for (auto [d, f] : dimers) { b.push_back(2 * d + (f ? 1 : 0)); b.push_back(2 * d + (f ? 0 : 1)); } return b; }
    static void coalesce(std::map<int, double>& row, Csr& A) { for (auto [c, v] : row) if (v != 0) { A.col.push_back(c); A.val.push_back(v); } A.ptr.push_back((int)A.col.size()); row.clear(); }

    using Frame = std::vector<std::pair<int, int>>;    // (dimer, spins exchanged) for every slot
    static Frame turn(Frame F, int k) { for (; k > 0; --k) F = {F[1], {F[2].first, F[2].second ^ 1}, F[3], {F[0].first, F[0].second ^ 1}}; return F; }
    // slot k of the new frame is slot g[k].first of the old one
    Rep frame_rep(const Frame& g) const {
        Vi pm(256, 0); for (int s = 0; s < 256; ++s) for (int k = 0; k < 4; ++k) for (int b = 0; b < 2; ++b) pm[s] |= ((s >> (2 * g[k].first + (b ^ g[k].second))) & 1) << (2 * k + b);
        return rep(sp8, [&pm](int i, int j) { return pm[i] == j ? 1.0 : 0.0; });
    }

    void build(bool l42_, bool l43_, bool wvt = true, bool ws = true, bool c9_ = true) {
        l42 = l42_; l43 = l43_; c9 = c9_;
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

        for (int pc = 0; pc <= 12; ++pc) { // order the states so that mirror pairs can be combined
            const auto& mx = proj12.mx_perm[pc]; int n = (int)mx.size(); Vi o, f, l; for (int i = 0; i < n; ++i) if (mx[i] == i) f.push_back(i); else if (i < mx[i]) { o.push_back(i); l.push_back(mx[i]); }
            sp12.npair.push_back((int)o.size()); o.insert(o.end(), f.begin(), f.end()); o.insert(o.end(), l.begin(), l.end()); Vi st = sp12.st[pc]; for (int i = 0; i < n; ++i) st[i] = sp12.st[pc][o[i]]; sp12.st[pc] = st;
            for (int S = std::abs(pc - 6); S <= 6; ++S) { Vd& u = sp12.U[S][pc - 6 + S]; Vd v(u.size()); int m = sp12.mult[S]; for (int a = 0; a < m; ++a) for (int i = 0; i < n; ++i) v[(size_t)a * n + i] = u[(size_t)a * n + o[i]]; u = std::move(v); }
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
        U2D = make_f2("U2D", K6, K6, 0.25, true, 0); P.F[U2D.PP].stages = {{swap(U2D, 0)}};
        const Space* q6 = space({K6, K6, K6, K6}); W42D = P.add("W42D", q6, 1.0 / 9, false);
        P.F[W42D].stages = {{rep_perm(*q6, {1, 3, 0, 2}, {1, 1, 1, 1}), rep_perm(*q6, {3, 2, 1, 0}, {2, 2, 2, 2}), rep_perm(*q6, {2, 0, 3, 1}, {3, 3, 3, 3})}, {rep_perm(*q6, {1, 0, 3, 2}, {0, 0, 0, 0})}};
        auto off = [&](std::initializer_list<int> fs, std::initializer_list<const F2*> us) { for (int f : fs) P.F[f].frozen = true; for (auto* u : us) { for (int f : {u->PP, u->PQ[0], u->PQ[1], u->PQ[2]}) P.F[f].frozen = true; for (auto& x : u->QQ) for (int q : x) P.C[q].frozen = true; } };
        if (!l42) off({W42D}, {&U2D}); if (!l43) off({W4H3D, W4V3D}, {&UH3D, &UV3D});
        one = P.add_scalar("one", 1, true); cv0 = P.add_scalar("cv0", 16); alpha = P.add_scalar("alpha", 4); ct1 = P.add_scalar("ct1", 16); ct2 = P.add_scalar("ct2", 16);
        WVT = P.add_vector("WVT", sp8.mult, 2.0 / 3, !wvt); WS = P.add("WS", &sp8, 1, true); P.F[WS].frozen = !ws;
        P.F[WS].stages = {{frame_rep({{2, 1}, {3, 0}, {0, 1}, {1, 0}})}}; P.F[WS].odd = {frame_rep({{0, 0}, {1, 1}, {2, 0}, {3, 1}})};
        spT = coupled_space(sp8, 1, true); for (int Se = 1; Se < 3; ++Se) spE[Se] = coupled_space(sp8, Se, false);
        add_new();
        P.finish();

        build_L1(); build_L2();
        const Vi all4[4] = {K23, K23, K23, K23}; std::vector<Vi> kept4(all4, all4 + 4);
        plaq_sectors("L32D", 3, kept4, {{1, 3, 0, 2}, {3, 2, 1, 0}, {2, 0, 3, 1}}, [=, this](Sector& s, const Sys& y) {
            add_pair(s, y, 0, 1, MH2D, 0.5, 0, 0); add_pair(s, y, 2, 3, MH2D, 0.5, 0, 0); add_pair(s, y, 0, 2, MH2D, 0.5, 1, 0); add_pair(s, y, 1, 3, MH2D, 0.5, 1, 0);
            if (l43) add_quad(s, y, {0, 1, 2, 3}, W4H3D, -1.0, 0);
            if (l42) add_quad(s, y, {0, 1, 2, 3}, W42D, -1.0, 0);
        });
        plaq_sectors("L33D", 4, kept4, {{1, 0, 3, 2}, {2, 3, 0, 1}, {3, 2, 1, 0}}, [=, this](Sector& s, const Sys& y) {
            add_pair(s, y, 0, 1, MH3D, 0.5, 0, 0); add_pair(s, y, 2, 3, MH3D, 0.5, 3, 0); add_pair(s, y, 0, 2, MV, 0.5, 0, 0); add_pair(s, y, 1, 3, MV, 0.5, 0, 0);
            if (l43) add_quad(s, y, {0, 1, 2, 3}, W4V3D, -1.0, 0);
        });
        const double u = 1.0 / 7;
        if (l42) plaq_sectors("L42D", 5, std::vector<Vi>(6, K6), {{2, 1, 0, 5, 4, 3}, {3, 4, 5, 0, 1, 2}, {5, 4, 3, 2, 1, 0}}, [=, this](Sector& s, const Sys& y) {
            for (int e = 0; e < 7; ++e) add_pair(s, y, L4_EUv[e], L4_EVv[e], U2D, u, e < 4 ? 0 : 1, 0);
            add_quad(s, y, {0, 1, 3, 4}, W42D, 0.25, 0); add_quad(s, y, {1, 2, 4, 5}, W42D, 0.25, 0);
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
        if (l43) plaq_sectors("L43D", 6, std::vector<Vi>(8, K5), G16, [=, this](Sector& s, const Sys& y) {
            for (int e = 0; e < 12; ++e) add_pair(s, y, U_[e], V_[e], T_[e] == 2 ? UV3D : UH3D, T_[e] == 2 ? 0.5 : 0.25, T_[e] == 1 ? 1 : 0, 0);
            for (int f = 0; f < 6; ++f) add_quad(s, y, Vi(Fc[f], Fc[f] + 4), f < 2 ? W4H3D : W4V3D, 0.5, f == 1 || f >= 4 ? 1 : 0);
        });
    }
    static Frame join(Frame F, std::pair<int, int> e) { F.push_back(e); return F; }
    void add_new() {
        ParamSet& P = E.P; const double r = std::sqrt(0.5);
        const Multiplet one{0, {{{1, r}, {2, -r}}}}, three{1, {{{0, 1.0}}, {{1, r}, {2, r}}, {{3, 1.0}}}};
        sp5 = extended_space(sp8, {one, three}, {-1, 0, 0, 1});
        std::vector<Multiplet> xs(4); xs[0] = {1, {}}; for (int m = 0; m < 3; ++m) xs[0].v.push_back({{1 + 4 * m, r}, {2 + 4 * m, -r}});   // dimer 4 a singlet, dimer 8 a triplet
        for (int Se = 0; Se < 3; ++Se) { Multiplet& x = xs[Se + 1]; x.j = Se; for (int M = -Se; M <= Se; ++M) { x.v.push_back({}); for (int m = -1; m < 2; ++m) if (std::abs(M - m) < 2) for (auto [c, w] : three.v[m + 1]) x.v.back().push_back({c + 4 * (M - m + 1), w * clebsch(1, m, 1, M - m, Se, M)}); } }
        Vi Mc; for (int m = -1; m < 2; ++m) for (int b : {-1, 0, 0, 1}) Mc.push_back(m + b); spX = extended_space(sp8, xs, Mc);
        size_t f0 = P.F.size(), c0 = P.C.size();
        for (int i = 0; i < 8; ++i) G5[i] = P.add("G5." + std::to_string(i), &sp5, 1.0 / 16, true);
        G58 = P.add("G5.8", &spE[1], 1.0 / 16, true); PA = P.add("P9.A", &sp8, 0.25, true); PB = P.add("P9.B", &sp8, 0.25, true); for (int i = 0; i < 4; ++i) W4[i] = P.add("W9." + std::to_string(i), &sp8, 0.25, true);
        X1 = P.add("X1", &spE[1], 1, true); X20 = P.add("X20", &sp8, 1, true); X21 = P.add("X21", &spE[1], 1, true); X22 = P.add("X22", &spE[2], 1, true); Y = P.add("Y", &spX, 1, true);
        for (int f : {G58, X1, X20, X21, X22, Y}) P.F[f].zero_vac = false;
        M9 = make_f2("M9", K23, K23, 1, false, 0); P.F[M9.PP].traceless = true; P.F[M9.PP].stages = P.F[MV.PP].stages;
        for (size_t f = f0; f < P.F.size(); ++f) P.F[f].frozen = !c9; for (size_t f = c0; f < P.C.size(); ++f) P.C[f].frozen = !c9; if (!c9) return;
        for (int k = 1; k < 4; ++k) { c4rep.push_back(frame_rep(turn({{0,0},{1,0},{2,0},{3,0}}, k))); c4one.push_back(rep_perm(*M9.spU, {0}, {k})); }
        wallR = P.F[WS].stages[0][0]; wallM = P.F[WS].odd[0];
        P.link = [this](Vd& g) { link(g); };
    }
    static void add_mean(const std::vector<Rep>& R, int S, int m, Vd& X) { // average over the identity and R
        Vd A = X, T(X.size()); for (const auto& r : R) { gemm(false, false, m, m, m, 1.0, r[S].data(), m, X.data(), m, 0.0, T.data(), m); gemm(false, true, m, m, m, 1.0, T.data(), m, r[S].data(), m, 1.0, A.data(), m); } for (size_t i = 0; i < X.size(); ++i) X[i] = A[i] / double(R.size() + 1);
    }
    // The sum over the positions in the lattice vanishes for G5 with G58, for PA with PB, for the walls and for M9; Y connects combined spin 1 with 0 and 2 only.
    void link(Vd& g) const {
        const ParamSet& P = E.P; auto at = [&](int f, int S) { return &g[P.F[f].off[S]]; };
        for (int J = 0; J <= sp5.Smax; ++J) { const int m = sp5.mult[J], o = J < 5 ? sp8.mult[J] : 0; for (int a = 0; a < m; ++a) for (int b = 0; b < m; ++b) { double* t = a >= o && b >= o ? at(G58, J) + (size_t)(a - o) * (m - o) + b - o : nullptr; double z = t ? *t : 0; for (int f : G5) z += at(f, J)[(size_t)a * m + b]; z /= t ? 9 : 8; for (int f : G5) at(f, J)[(size_t)a * m + b] -= z; if (t) *t -= z; } }
        auto opposite = [&](int f, int h, const Space& sp, const std::vector<Rep>& R) { for (int S = 0; S <= sp.Smax; ++S) { const int m = sp.mult[S]; double *a = at(f, S), *b = at(h, S); Vd X((size_t)m * m); for (size_t i = 0; i < X.size(); ++i) X[i] = 0.5 * (a[i] + b[i]); add_mean(R, S, m, X); for (size_t i = 0; i < X.size(); ++i) a[i] -= X[i], b[i] -= X[i]; } };
        opposite(PA, PB, sp8, c4rep); for (int q = 0; q < 3; ++q) opposite(M9.PQ[q], M9.QP[q], *M9.spU, c4one);
        for (int a = 0; a < 3; ++a) for (int b = a; b < 3; ++b) { double &x = g[P.C[M9.QQ[a][b]].off], &y = g[P.C[M9.QQ[b][a]].off], z = 0.5 * (x + y); if (a == b) x = 0; else x -= z, y -= z; }
        for (int S = 0; S <= sp8.Smax; ++S) { const int m = sp8.mult[S]; Vd X((size_t)m * m, 0.0); for (int f : W4) for (size_t i = 0; i < X.size(); ++i) X[i] += 0.25 * at(f, S)[i]; add_mean({wallR}, S, m, X); add_mean({wallM}, S, m, X); for (int f : W4) for (size_t i = 0; i < X.size(); ++i) at(f, S)[i] -= X[i]; }
        for (int J = 0; J <= spX.Smax; ++J) { Vi c; auto put = [&](int x, int j) { for (int S = std::abs(J - j); S <= std::min(J + j, 4); ++S) c.insert(c.end(), sp8.mult[S], x); }; put(-1, 1); for (int j = 0; j < 3; ++j) put(j, j); const int m = spX.mult[J]; double* y = at(Y, J); for (int a = 0; a < m; ++a) for (int b = 0; b < m; ++b) if (c[a] < 0 || c[b] < 0 || std::abs(c[a] - c[b]) != 1) y[(size_t)a * m + b] = 0; }
    }
    int sub_op(const Space* sp, FamList f, std::vector<Sub> subs, double vc = 0, Vi v0 = {}) { EffOp o{uvar(sp, 0), std::move(f), {}}; o.subs = std::move(subs); if (vc != 0) o.vec = WVT, o.Se = 1, o.vc = vc, o.v0 = std::move(v0); E.ops.push_back(std::move(o)); return (int)E.ops.size() - 1; }
    static constexpr int L4_EUv[7] = {0, 1, 3, 4, 0, 1, 2}, L4_EVv[7] = {1, 2, 4, 5, 3, 4, 5};

    void build_L1() {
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
            FamList f = {{H8, 1}, {O4, 1}, {WP, -0.0625}, {WB, -0.125}, {WC, -0.25}}; if (nud) f.push_back({WV, nud}); if (c == 3) f.push_back({X20, 1});
            for (auto& sl : sqs[Se]) s.terms.push_back({op(&sp8, 0, f), 0, sl});
            for (int r = 0; r < 4; ++r) s.terms.push_back({op(&sp12, 0, {{O6, r < 2 ? 1.0 : -1.0}, {W6, -0.25}}), 0, rcs[Se][r]});
            if (Se) { const int v = vector_op(&spE[Se], Se, 1); E.ops[v].fams = {{Se == 2 ? X22 : nud == 1 ? X1 : X21, 1}}; for (auto& x : sq) s.terms.push_back({v, 0, env_slices(env[Se], bits(x), spE[Se])}); }
            s.st.push_back({{{cv0, nud}}, 0, nullptr}); s.st.push_back({{{cv0, -2.0}}, 0, csr[Se][0]});
            if (Se) { s.st.push_back({{{one, 0.5 * H_J}, {alpha, -0.5 * H_J}}, 0, csr[Se][1]}); s.st.push_back({{{ct1, 1}}, 0, csr[Se][2]}); s.st.push_back({{{ct2, 1}}, 0, csr[Se][3]}); }
            E.sec.push_back(std::move(s));
        }
        // Physical part per plaquette: h8P = P_T/4 and h8G = 1/4 of the triangular bonds
        h8P.resize(65536); h8G.assign(65536, 0.0); Mat256 H = mat256_sdot(0, 1); for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) h8P[i * 256 + j] = 0.25 * (H[i][j] + (i == j ? 0.75 : 0.0));
        const int bu[8] = {1, 1, 3, 3, 4, 4, 6, 6}, bv[8] = {2, 3, 4, 5, 6, 7, 0, 1};
        for (int b = 0; b < 8; ++b) { Mat256 m = mat256_sdot(bu[b], bv[b]); for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) h8G[i * 256 + j] += 0.125 * m[i][j]; }
    }
    Vd h8P, h8G;

    // Tables for a space with codes (states of the spins act) + 2^act.size() (S_z of dimer 8, plus 1)
    template <class Index> static Slices slices8(const std::vector<int>& act, const Space& sp, Index&& index) {
        auto out = std::make_shared<std::vector<Slice>>(); const int nb = (int)act.size(); uint32_t mask = 0; for (int b : act) mask |= 1u << b; std::vector<uint32_t> scat(1 << nb, 0); for (int p = 0; p < (1 << nb); ++p) for (int b = 0; b < nb; ++b) if ((p >> b) & 1) scat[p] |= 1u << act[b];
        for (int M = -sp.Smax; M <= sp.Smax; ++M) {
            const Vi& rows = sp.st[M + sp.Smax]; if (rows.empty()) continue; std::vector<uint32_t> ev; const int up = 9 - (rows[0] >> nb) - __builtin_popcount(rows[0] & ((1 << nb) - 1)); for (uint32_t s = 0; s < 65536; ++s) if (!(s & mask) && __builtin_popcount(s) == up) ev.push_back(s);
            if (ev.empty()) continue; Slice sl{M, (int)ev.size(), Vi(rows.size() * ev.size())};
            for (size_t a = 0; a < rows.size(); ++a) for (size_t j = 0; j < ev.size(); ++j) sl.tab[a * ev.size() + j] = index(rows[a] >> nb, ev[j] | scat[rows[a] & ((1 << nb) - 1)]);
            out->push_back(std::move(sl));
        }
        return out;
    }
    // Terms of C9 with dimer 8 a singlet or a triplet; groups: states of the 16 spins of the cube for every S_z of dimer 8.
    template <class Index> Sector C9(bool triplet, const std::vector<std::vector<uint32_t>>& grp, const Sys& y, const ProdBasis& pb, Index&& index) {
        Sector v; v.name = triplet ? "C9:1" : "C9:0"; v.cl = 1; v.pb = &pb; const Frame A = {{0,0},{1,0},{2,0},{3,0}}, B = {{4,0},{5,0},{6,0},{7,0}};
        v.terms.push_back({op(&sp8, 0, {{WC, 0.5}, {PA, 1}}), 0, spin_slices(grp, bits(A), sp8.st, 4, index)}); v.terms.push_back({op(&sp8, 0, {{WC, 0.5}, {PB, 1}}), 0, spin_slices(grp, bits(B), sp8.st, 4, index)});
        Vi v0(6, 0); std::vector<std::vector<std::pair<int, int>>> wv(6), three(6); for (int J = 0; J < 6; ++J) { int r = v0[J] = J < 5 ? sp8.mult[J] : 0; if (spE[1].mult[J]) three[J] = {{J, r}}; for (int S = std::abs(J - 1); S <= std::min(J + 1, 4); r += sp8.mult[S++]) wv[J].push_back({S, r}); }
        for (int i = 0; i < 8; ++i) { const int r = i % 4; const Frame F = join(turn(i < 4 ? A : B, r), turn(i < 4 ? B : A, (4 - r) % 4)[0]); std::vector<Sub> subs = {{WV, -1, wv}}; if (i == 0 && !triplet) subs.push_back({X1, -4, three}); v.terms.push_back({sub_op(&sp5, {{G5[i], 1}}, subs, -1, v0), 0, spin_slices(grp, bits(F), sp5.st, 5, index)}); }
        const Frame walls[4] = {{{0,0},{1,0},{7,0},{4,0}}, {{1,0},{2,1},{6,0},{7,1}}, {{2,1},{3,1},{5,1},{6,1}}, {{3,1},{0,0},{4,1},{5,0}}}; for (int i = 0; i < 4; ++i) v.terms.push_back({op(&sp8, 0, {{WS, 1}, {W4[i], 1}}), 0, spin_slices(grp, bits(walls[i]), sp8.st, 4, index)});
        add_pair(v, y, 0, 1, Pairs{{&MV, -0.5}, {&M9, 1}}, 0, 1);
        if (triplet) {
            std::array<std::vector<std::vector<std::pair<int, int>>>, 4> at; for (auto& x : at) x.resize(spX.Smax + 1); for (int J = 0; J <= spX.Smax; ++J) { int r = 0; for (int x = 0; x < 4; ++x) { const Space& q = x == 1 ? sp8 : spE[x == 3 ? 2 : 1]; if (J <= q.Smax) { at[x][J] = {{J, r}}; r += q.mult[J]; } } }
            v.terms.push_back({sub_op(&spX, {{Y, 4}}, {{X1, -4, at[0]}, {X20, -4, at[1]}, {X21, -4, at[2]}, {X22, -4, at[3]}}), 0, slices8(bits(join(A, {4, 0})), spX, index)});
            v.terms.push_back({op(&spE[1], 0, {{G58, 1}}), 0, slices8(bits(A), spE[1], index)});
        }
        auto bond = [&](const std::vector<std::pair<int, int>>& dd) {
            auto C = std::make_shared<Csr>(); std::map<int, double> row;
            for (int g = 0; g < (int)grp.size(); ++g) for (uint32_t s : grp[g]) { for (auto [u, w] : dd) for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) { int i = 2 * u + a, j = 2 * w + b; if (((s >> i) & 1) == ((s >> j) & 1)) row[index(g, s)] += 0.25; else { row[index(g, s)] -= 0.25; row[index(g, s ^ (1u << i) ^ (1u << j))] += 0.5; } } coalesce(row, *C); }
            return C;
        };
        v.st.push_back({{{alpha, 0.25 * H_J}}, 0, bond({{0,4},{1,7},{2,6},{3,5}})}); v.st.push_back({{{ct1, -1}}, 0, bond({{0,7},{1,4},{1,6},{2,7},{2,5},{3,6},{3,4},{0,5}})}); v.st.push_back({{{ct2, -2}}, 0, bond({{0,6},{2,4},{1,5},{3,7}})});
        return v;
    }

    void build_L2() {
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
        for (int pc = 0; pc <= 8; ++pc) prod.Bf[pc].assign(prod.B[pc].begin(), prod.B[pc].end()), prod.dim[pc] = (int)tpc[pc].size();
        auto part = [&](int pa, int pb, auto&& in, auto&& out) { ProdBasis::Part p{pa, pb, {}, {}}; for (int a = 0; a < prod.dim[pa]; ++a) for (int b = 0; b < prod.dim[pb]; ++b) { p.in.push_back(in(pt8.states_by_pc[pa][a] | (pt8.states_by_pc[pb][b] << 8))); p.out.push_back(out(tpc[pa][a] * 256 + tpc[pb][b])); } return p; };
        for (int pc = 0; pc <= 8; ++pc) prod.part.push_back(part(pc, 8 - pc, [&](int s) { return z.state_to_idx[s]; }, [&](int c) { return sys2.idx[c]; }));
        flip16.assign(8, Vi(n)); for (int d = 0; d < 8; ++d) for (int i = 0; i < n; ++i) { uint32_t s = z.states[i]; int t = (s >> (2 * d)) & 3; flip16[d][i] = (t == 0 || t == 3) ? -1 : z.state_to_idx[s ^ (3u << (2 * d))]; }
        auto bond = [&](const std::vector<std::pair<int, int>>& dd) {
            auto C = std::make_shared<Csr>(); std::map<int, double> row;
            for (int i = 0; i < n; ++i) { uint32_t s = z.states[i]; for (auto [u, v] : dd) for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
                int x = 2 * u + a, y = 2 * v + b; if (((s >> x) & 1) == ((s >> y) & 1)) row[i] += 0.25; else { row[i] -= 0.25; row[z.state_to_idx[s ^ (1u << x) ^ (1u << y)]] += 0.5; } } coalesce(row, *C); }
            return C;
        };
        if (c9) {
            sys3.s = {loc, loc, {{-1, 1, -1}, {-1, 1, 0}, {-1, 1, 1}}}; sys3.init(); prod3 = prod; prod3.part.clear(); Vi off(3, 0), pos(65536, 0); std::vector<std::vector<uint32_t>> g3(3); int n3 = 0;
            for (int m = 0; m < 3; ++m) { off[m] = n3; for (uint32_t s = 0; s < 65536; ++s) if (__builtin_popcount(s) == 9 - m) { pos[s] = (int)g3[m].size(); g3[m].push_back(s); } n3 += (int)g3[m].size(); }
            auto index3 = [&](int m, uint32_t s) { return off[m] + pos[s]; }; assert(n3 == sys3.n);
            for (int m = 0; m < 3; ++m) for (int pa = 0; pa <= 8; ++pa) if (9 - m - pa >= 0 && 9 - m - pa <= 8) prod3.part.push_back(part(pa, 9 - m - pa, [&](int s) { return index3(m, s); }, [&](int c) { return sys3.idx[c * 3 + m]; }));
            Sector a = C9(false, grp, sys2, prod, index), b = C9(true, g3, sys3, prod3, index3); a.n = n; a.phi = z.phi_d; b.n = n3; E.sec.push_back(std::move(a)); E.sec.push_back(std::move(b));
        } else {
        Sector v; v.name = "L2V"; v.cl = 1; v.n = n; v.phi = z.phi_d; v.pb = &prod; v.pt = &flip16;
        v.terms.push_back({op(&sp8, 0, {{WC, 0.5}}), 0, A}); v.terms.push_back({op(&sp8, 0, {{WC, 0.5}}), 0, B});
        const int bt[4] = {4, 7, 6, 5}, tb[4] = {0, 3, 2, 1};
        for (int r = 0; r < 4; ++r) { v.terms.push_back({op(&sp8, r, {{WV, -1}}), 2 + bt[r], A}); v.terms.push_back({op(&sp8, r, {{WV, -1}}), 2 + tb[r], B}); }
        const int o = vector_op(&spT, 1, -1); const Frame up = {{0,0},{1,0},{2,0},{3,0}}, down = {{4,0},{5,0},{6,0},{7,0}};
        for (int r = 0; r < 4; ++r) for (auto [F, e] : {std::pair{turn(up, r), bt[r]}, {turn(down, r), tb[r]}}) { F.push_back({e, 0}); v.terms.push_back({o, 0, spin_slices(grp, bits(F), spT.st, 5, index)}); }
        for (const Frame& F : {Frame{{0,0},{1,0},{7,0},{4,0}}, Frame{{1,0},{2,1},{6,0},{7,1}}, Frame{{2,1},{3,1},{5,1},{6,1}}, Frame{{3,1},{0,0},{4,1},{5,0}}}) v.terms.push_back({op(&sp8, 0, {{WS, 1}}), 0, spin_slices(grp, bits(F), sp8.st, 4, index)});
        add_pair(v, sys2, 0, 1, MV, -0.5, 0, 1); if (l43) add_pair(v, sys2, 0, 1, UV3D, -0.5, 0, 1);
        v.st.push_back({{{alpha, 0.25 * H_J}}, 0, bond({{0,4},{1,7},{2,6},{3,5}})}); v.st.push_back({{{ct1, -1}}, 0, bond({{0,7},{1,4},{1,6},{2,7},{2,5},{3,6},{3,4},{0,5}})}); v.st.push_back({{{ct2, -2}}, 0, bond({{0,6},{2,4},{1,5},{3,7}})});
        E.sec.push_back(std::move(v)); }
        Sector s; s.name = "L2H"; s.cl = 2; s.n = n; s.phi = z.phi_d; s.pb = &prod;
        s.terms.push_back({op(&sp8, 0, {{WP, 0.25}}), 0, A}); s.terms.push_back({op(&sp8, 0, {{WP, 0.25}}), 0, B}); s.terms.push_back({op(&sp8, 0, {{O4R, 1}}), 0, A}); s.terms.push_back({op(&sp8, 2, {{O4R, 1}}), 0, B}); s.terms.push_back({op(&sp8, 0, {{WB, 1}}), 0, Mid});
        s.terms.push_back({op(&sp12, 0, {{W6, 1}}), 0, spin_slices(grp, bits({{1,0},{4,0},{5,0},{2,0},{7,0},{6,0}}), sp12.st, 6, index)}); s.terms.push_back({op(&sp12, 0, {{W6, 1}}), 0, spin_slices(grp, bits({{7,1},{2,1},{3,1},{4,1},{1,1},{0,1}}), sp12.st, 6, index)});
        add_pair(s, sys2, 0, 1, MH2D, -1, 0, 1); add_pair(s, sys2, 0, 1, MH3D, -1, 0, 1); if (l43) add_pair(s, sys2, 0, 1, UH3D, -1, 0, 1);
        if (l42) add_pair(s, sys2, 0, 1, U2D, -1, 0, 1);
        E.sec.push_back(std::move(s));
    }
};
