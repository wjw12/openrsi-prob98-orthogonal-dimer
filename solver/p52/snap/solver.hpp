// 2D solver (g = 0.6551): L1 (9 dimers), L2_H (8 dimers), L3_2D (4 plaquettes), L4_2D (3 stacked pairs of plaquettes).
//   L2_H  : ... - M - U                      U = U_P on P, scalar 2 u_end + u_mid on the complement of P
//   L3_2D : 0.5 sum_4 M - W(01,23) - rot(W)  W acts on P x P, zero elsewhere
//   L4_2D : 0.5 (W(AB) + W(BC)) + sum_X U_P(X)/3 + complement scalars u_end (A, C), u_mid (B)
#include "space.hpp"
#include <atomic>
static constexpr int d = 23, d2 = 529, NQ = 3;
static constexpr size_t d4 = (size_t)d2 * d2;
static constexpr double SW = 3.0, SU = 2.0;
static double G2D = 0.6551;
static int qq(int a, int b) { if (a > b) std::swap(a, b); return a == 0 ? b : (a == 1 ? 2 + b : 5); }

struct GM { vd PP; std::array<vd, 3> PQ; std::array<double, 6> QQ{}; GM() : PP(d4, 0.0) { for (auto& v : PQ) v.assign(d2, 0.0); QQ.fill(0.0); } };
struct Embed { struct E { int a, a2, p, p2; }; std::array<std::vector<E>, 13> e; };
struct Ritz { int cl, sec; double ev; vd v; };
struct Cut { int cl; double c; vd g; };
struct Slice { int M, na, ne; std::vector<int> tab; };

struct Solver {
    PopTable pt12{12}, pt8{8}, pt6{6}, pt4{4};
    Red8 r8; Red12 r12; Sz0Space sp16{16}, sp18{18};
    Plaq4Basis23 pb; SU2Proj1Body p1; SU2Proj2Body p2; RedD<SU2Proj1Body, 3> r1; RedD<SU2Proj2Body, 5> r2;
    PairSpace ps;
    size_t oEv, oOd, oWP, oWB, oOR, oO6, oW6, oPP, oPQ, oQQ, oW, oU, oEnd, oMid, N;
    std::array<Rect6Map18, 4> rc18; std::array<Rect6Map16, 2> rc16;
    std::array<Embed, 4> e18; Embed eB, eMid, eA;
    std::array<double, 4> sgn{1, 1, -1, -1};
    Mat256 H0;
    std::array<std::vector<int>, 9> tab2; std::array<int, 9> nA2{}, nB2{};
    std::vector<int> map4, map3; int dim4 = 0, dim3 = 0, zero4 = 0;
    struct EMap { std::vector<std::vector<int>> tab, act, env; }; // per Sz sector
    std::array<EMap, 4> em4; std::array<EMap, 2> em3, sm3;
    vd RR, BR; // R90 x R90 and its product with B
    std::vector<std::pair<int, int>> pp0; int npp0 = 0; std::array<std::vector<int>, 9> slot;
    std::map<std::array<int, 3>, int> dummy;
    int dim6 = 0, zero6 = 0; std::vector<Slice> slAB, slBC;

    static std::array<int, 12> actbits(const std::array<std::pair<int, int>, 6>& r) { std::array<int, 12> b; for (int k = 0; k < 6; ++k) { b[2 * k] = 2 * r[k].first + (r[k].second ? 1 : 0); b[2 * k + 1] = 2 * r[k].first + (r[k].second ? 0 : 1); } return b; }
    Embed embed(const std::array<std::pair<int, int>, 6>& rect, const std::array<std::pair<int, int>, 4>& sq) {
        auto ab = actbits(rect); SquareEmbed s; s.init(sq); Embed E;
        std::vector<int> ix(4096); for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < pt12.states_by_pc[pc].size(); ++i) ix[pt12.states_by_pc[pc][i]] = (int)i;
        for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < pt12.states_by_pc[pc].size(); ++i) {
            uint32_t g = 0; int a = pt12.states_by_pc[pc][i]; for (int b = 0; b < 12; ++b) if ((a >> b) & 1) g |= 1u << ab[b];
            int p = s.extract(g); uint32_t base = g & s.mask_clear;
            for (int q : pt8.states_by_pc[__builtin_popcount(p)]) { uint32_t h = base | s.scatter[q]; int c = 0; for (int b = 0; b < 12; ++b) if ((h >> ab[b]) & 1) c |= 1 << b; E.e[pc].push_back({(int)i, ix[c], p, q}); }
        }
        return E;
    }
    void init(const std::string& Pfile) {
        r8.init(); r12.init(pt12); pb.init(ROOT + "rdm23_basis.bin", pt8, r8.p); p1.init(pb); p2.init(pb); r1.init(p1, d); r2.init(p2, d2); ps.init(Pfile, pb);
        size_t o = 0; auto add = [&](size_t n) { size_t r = o; o += n; return r; };
        oEv = add(r8.n); oOd = add(r8.n); oWP = add(r8.n); oWB = add(r8.n); oOR = add(r8.n); oO6 = add(r12.n); oW6 = add(r12.n);
        oPP = add(r2.n); oPQ = add(3 * r1.n); oQQ = add(6); oW = add(ps.nW); oU = add(ps.nU); oEnd = add(1); oMid = add(1); N = o;
        const std::array<std::array<std::pair<int, int>, 6>, 4> R18 = {{{{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}}};
        const std::array<std::array<std::pair<int, int>, 4>, 4> S18 = {{{{{0,0},{1,0},{2,0},{3,0}}}, {{{0,1},{4,1},{5,1},{6,1}}}, {{{0,0},{1,1},{8,0},{6,1}}}, {{{0,1},{4,0},{7,1},{3,0}}}}};
        const std::array<std::array<std::pair<int, int>, 6>, 2> R16 = {{{{{1,0},{4,0},{5,0},{2,0},{7,0},{6,0}}}, {{{7,1},{2,1},{3,1},{4,1},{1,1},{0,1}}}}};
        for (int r = 0; r < 4; ++r) { rc18[r].init(sp18, pt12, pt6, R18[r], sgn[r]); e18[r] = embed(R18[r], S18[r]); }
        for (int r = 0; r < 2; ++r) rc16[r].init(sp16, pt12, pt4, R16[r]);
        eB = embed(R16[0], {{{4,0},{5,0},{6,0},{7,0}}}); eMid = embed(R16[0], {{{4,1},{1,0},{2,1},{7,0}}}); eA = embed(R16[1], {{{0,0},{1,0},{2,0},{3,0}}});
        H0 = mat256_sdot(0, 1); for (int i = 0; i < 256; ++i) H0[i][i] += 0.75;
        for (auto& r : H0) for (double& v : r) v *= 0.25;
        for (auto [u, v] : std::vector<std::pair<int, int>>{{1,2},{1,3},{3,4},{3,5},{4,6},{4,7},{6,0},{6,1}}) { auto m = mat256_sdot(u, v); for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H0[i][j] += 0.125 * G2D * m[i][j]; }
        for (int a = 0; a <= 8; ++a) { auto& sa = pt8.states_by_pc[a]; auto& sb = pt8.states_by_pc[8 - a]; nA2[a] = (int)sa.size(); nB2[a] = (int)sb.size(); for (int x : sa) for (int y : sb) tab2[a].push_back(sp16.state_to_idx[x | (y << 8)]); }
        map4.assign(d4, -1); map3.assign(d * d2, -1);
        for (int c = 0; c < (int)d4; ++c) if (pb.sz[c / (d * d2)] + pb.sz[c / d2 % d] + pb.sz[c / d % d] + pb.sz[c % d] == 0) map4[c] = dim4++;
        for (int c = 0; c < d * d2; ++c) if (pb.sz[c / d2] + pb.sz[c / d % d] + pb.sz[c % d] == 0) map3[c] = dim3++;
        zero4 = map4[0];
        const int eu[4] = {0, 2, 0, 1}, ev[4] = {1, 3, 2, 3};
        for (int e = 0; e < 4; ++e) for (int s = -4; s <= 4; ++s) {
            int o0 = -1, o1 = -1; for (int p = 0; p < 4; ++p) if (p != eu[e] && p != ev[e]) (o0 < 0 ? o0 : o1) = p;
            std::vector<int> A, E, T; for (int c = 0; c < d2; ++c) { int z = pb.sz[c / d] + pb.sz[c % d]; if (z == s) A.push_back(c); if (z == -s) E.push_back(c); }
            for (int a : A) for (int b : E) { int c[4]; c[eu[e]] = a / d; c[ev[e]] = a % d; c[o0] = b / d; c[o1] = b % d; T.push_back(map4[((c[0] * d + c[1]) * d + c[2]) * d + c[3]]); }
            em4[e].tab.push_back(T); em4[e].act.push_back(A); em4[e].env.push_back(E);
        }
        for (int e = 0; e < 2; ++e) for (int s = -2; s <= 2; ++s) {
            std::vector<int> A, E, T, A1, E1, T1;
            for (int c = 0; c < d2; ++c) { int z = pb.sz[c / d] + pb.sz[c % d]; if (z == s) A.push_back(c); if (z == -s) E1.push_back(c); }
            for (int c = 0; c < d; ++c) { if (pb.sz[c] == -s) E.push_back(c); if (pb.sz[c] == s) A1.push_back(c); }
            for (int a : A) for (int b : E) T.push_back(map3[e == 0 ? (a / d * d + a % d) * d + b : (a / d * d + b) * d + a % d]);
            for (int a : A1) for (int b : E1) T1.push_back(map3[e == 0 ? (b / d * d + b % d) * d + a : (b / d * d + a) * d + b % d]);
            em3[e].tab.push_back(T); em3[e].act.push_back(A); em3[e].env.push_back(E); sm3[e].tab.push_back(T1); sm3[e].act.push_back(A1); sm3[e].env.push_back(E1);
        }
        RR.assign(d4, 0.0); for (int i = 0; i < d2; ++i) for (int j = 0; j < d2; ++j) RR[(size_t)i * d2 + j] = pb.R90[i / d * d + j / d] * pb.R90[i % d * d + j % d];
        BR.assign(d2 * ps.np, 0.0); gemm(0, 0, d2, ps.np, d2, 1.0, RR.data(), d2, ps.B.data(), ps.np, 0.0, BR.data(), ps.np);
        for (int c = 0; c < d2; ++c) if (pb.sz[c / d] + pb.sz[c % d] == 0) pp0.push_back({c / d, c % d});
        npp0 = (int)pp0.size();
        for (int a = 0; a <= 8; ++a) for (int x : pb.st_idx_pc[a]) for (int y : pb.st_idx_pc[8 - a]) slot[a].push_back((int)(std::find(pp0.begin(), pp0.end(), std::make_pair(x, y)) - pp0.begin()));
        int n = ps.np; std::vector<int> m6((size_t)n * n * n, -1);
        for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) for (int c = 0; c < n; ++c) if (ps.M[a] + ps.M[b] + ps.M[c] == 0) m6[((size_t)a * n + b) * n + c] = dim6++;
        zero6 = m6[0];
        for (int t = -ps.Smax; t <= ps.Smax; ++t) {
            std::vector<int> E; for (int c = 0; c < n; ++c) if (ps.M[c] == -t) E.push_back(c);
            Slice s1{t, (int)ps.codes[t].size(), (int)E.size(), {}}, s2 = s1;
            for (auto [a, b] : ps.codes[t]) for (int c : E) { s1.tab.push_back(m6[((size_t)a * n + b) * n + c]); s2.tab.push_back(m6[((size_t)c * n + a) * n + b]); }
            slAB.push_back(s1); slBC.push_back(s2);
        }
    }
    vd conj1(const vd& R, const vd& M, bool t) const { vd T(d2), O(d2); gemm(t, 0, d, d, d, 1.0, R.data(), d, M.data(), d, 0.0, T.data(), d); gemm(0, !t, d, d, d, 1.0, T.data(), d, R.data(), d, 0.0, O.data(), d); return O; }
    vd conjRR(const vd& M, bool t) const { vd T(d4), O(d4); gemm(t, 0, d2, d2, d2, 1.0, RR.data(), d2, M.data(), d2, 0.0, T.data(), d2); gemm(0, !t, d2, d2, d2, 1.0, T.data(), d2, RR.data(), d2, 0.0, O.data(), d2); return O; }
    void M_to_x(const GM& G, vd& x) const {
        vd T(d4), S(d4), A(d4);
        gemm(0, 0, d2, d2, d2, 1.0, p2.SwapR180.data(), d2, G.PP.data(), d2, 0.0, T.data(), d2);
        gemm(0, 1, d2, d2, d2, 1.0, T.data(), d2, p2.SwapR180.data(), d2, 0.0, S.data(), d2);
        for (size_t i = 0; i < d4; ++i) A[i] = 0.5 * (G.PP[i] + S[i]);
        r2.to_x(A, &x[oPP], true);
        for (int q = 0; q < NQ; ++q) r1.to_x(G.PQ[q], &x[oPQ + q * r1.n], false);
        for (int i = 0; i < 6; ++i) x[oQQ + i] = G.QQ[i];
    }

    struct Ops {
        std::array<Op12, 4> R; std::array<Op12, 2> R2; // rectangles of L1 and L2
        GM M, E; vd PPV; std::array<vd, 3> PQV, QPH, QPV, EQP;
        std::map<int, vd> W; vd UP; double uend, umid; vd xw; // xw: W blocks
    };
    static void add_embed(Op12& A, const Embed& E, const Mat256& M) { for (int pc = 0; pc <= 12; ++pc) { int n = A.dim[pc]; for (auto& e : E.e[pc]) A.blk[pc][e.a * n + e.a2] += M[e.p][e.p2]; } }
    static void pull_embed(const std::array<vd, 13>& G, const Op12& like, const Embed& E, Mat256& M, double c) { for (int pc = 0; pc <= 12; ++pc) if (!G[pc].empty()) { int n = like.dim[pc]; for (auto& e : E.e[pc]) M[e.p][e.p2] += c * G[pc][e.a * n + e.a2]; } }
    Ops build(const vd& x) const {
        Ops o; auto ev = r8.from_x(&x[oEv]), od = r8.from_x(&x[oOd]), wp = r8.from_x(&x[oWP]), wb = r8.from_x(&x[oWB]), orr = r8.from_x(&x[oOR]);
        Op12 O6 = r12.from_x(&x[oO6], pt12), W6 = r12.from_x(&x[oW6], pt12);
        Mat256 a, b, ra, rb;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            a[i][j] = H0[i][j] + ev[i][j] - 0.125 * wp[i][j]; b[i][j] = H0[i][j] + od[i][j] - 0.25 * wb[i][j];
            ra[i][j] = 0.25 * wp[i][j] + orr[i][j]; rb[i][j] = 0.25 * wp[i][j] + orr[r8.p.r180[i]][r8.p.r180[j]];
        }
        for (int r = 0; r < 4; ++r) { o.R[r] = O6; for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < O6.blk[pc].size(); ++i) o.R[r].blk[pc][i] = sgn[r] * O6.blk[pc][i] - 0.25 * W6.blk[pc][i]; add_embed(o.R[r], e18[r], r < 2 ? a : b); }
        o.R2[0] = W6; o.R2[1] = W6; add_embed(o.R2[0], eB, rb); add_embed(o.R2[0], eMid, wb); add_embed(o.R2[1], eA, ra);
        o.M.PP = r2.from_x(&x[oPP]); for (int q = 0; q < NQ; ++q) o.M.PQ[q] = r1.from_x(&x[oPQ + q * r1.n]); for (int i = 0; i < 6; ++i) o.M.QQ[i] = x[oQQ + i];
        o.PPV = conjRR(o.M.PP, false);
        for (int q = 0; q < NQ; ++q) { o.PQV[q] = conj1(pb.R90, o.M.PQ[q], false); o.QPH[q] = conj1(pb.R180, o.M.PQ[q], false); o.QPV[q] = conj1(pb.R90, o.QPH[q], false); }
        o.UP = ps.U_from_x(&x[oU], SU); o.uend = SU * x[oEnd]; o.umid = SU * x[oMid];
        int n = ps.np; double ut = 2 * o.uend + o.umid;
        o.E = o.M; vd K = o.UP, T(d2 * n); for (int i = 0; i < n; ++i) K[i * n + i] -= ut;
        gemm(0, 0, d2, n, n, 1.0, ps.B.data(), n, K.data(), n, 0.0, T.data(), n); gemm(0, 1, d2, d2, n, 1.0, T.data(), n, ps.B.data(), n, 1.0, o.E.PP.data(), d2);
        for (int i = 0; i < d2; ++i) o.E.PP[(size_t)i * d2 + i] += ut;
        for (int q = 0; q < NQ; ++q) { for (int i = 0; i < d; ++i) o.E.PQ[q][i * d + i] += ut; o.EQP[q] = conj1(pb.R180, o.E.PQ[q], false); }
        for (double& v : o.E.QQ) v += ut;
        for (int t = -ps.Smax; t <= ps.Smax; ++t) o.W[t] = ps.W_from_x(&x[oW], t, SW);
        o.xw.assign(x.begin() + oW, x.begin() + oW + ps.nW);
        return o;
    }
    template <class Sl> static void rect_mv(const Sl& slices, const Op12& A, const vd& x, vd& y) {
        vd X, Y; for (auto& s : slices) { X.resize(s.na * s.ne); Y.resize(X.size()); for (size_t i = 0; i < X.size(); ++i) X[i] = x[s.tab[i]];
            gemm(0, 0, s.na, s.ne, s.na, 1.0, A.blk[s.pc].data(), s.na, X.data(), s.ne, 0.0, Y.data(), s.ne); for (size_t i = 0; i < X.size(); ++i) y[s.tab[i]] += Y[i]; }
    }
    template <class Sl> static std::array<vd, 13> rect_rdm(const Sl& slices, const vd& v) {
        std::array<vd, 13> G; vd X; for (auto& s : slices) { X.resize(s.na * s.ne); for (size_t i = 0; i < X.size(); ++i) X[i] = v[s.tab[i]]; G[s.pc].assign(s.na * s.na, 0.0); gemm(0, 1, s.na, s.na, s.ne, 1.0, X.data(), s.ne, X.data(), s.ne, 0.0, G[s.pc].data(), s.na); }
        return G;
    }
    void mvL1(const Ops& o, const vd& x, vd& y) const { // two threads
        y.assign(x.size(), 0.0); vd z(x.size(), 0.0); std::thread t([&] { for (int r = 2; r < 4; ++r) rect_mv(rc18[r].slices, o.R[r], x, z); }); for (int r = 0; r < 2; ++r) rect_mv(rc18[r].slices, o.R[r], x, y); t.join(); cblas_daxpy((int)x.size(), 1.0, z.data(), 1, y.data(), 1); }
    void gL1(const vd& v, vd& g) const {
        Op12 G6, GW; G6.init(pt12); GW.init(pt12); Mat256 A = mat256_zero(), B = mat256_zero();
        for (int r = 0; r < 4; ++r) { auto G = rect_rdm(rc18[r].slices, v); for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < G[pc].size(); ++i) { G6.blk[pc][i] += sgn[r] * G[pc][i]; GW.blk[pc][i] -= 0.25 * G[pc][i]; } pull_embed(G, G6, e18[r], r < 2 ? A : B, 1.0); }
        r12.to_x(G6, &g[oO6]); r12.to_x(GW, &g[oW6]);
        r8.to_x(r8.c4avg(A, true), &g[oEv]); r8.to_x(r8.c4avg(B, true), &g[oOd]);
        r8.to_x(r8.c4avg(A, false), &g[oWP]); r8.to_x(r8.c2avg(B), &g[oWB]);
        cblas_dscal((int)r8.n, -0.125, &g[oWP], 1); cblas_dscal((int)r8.n, -0.25, &g[oWB], 1);
    }
    void mvL2(const Ops& o, const vd& x, vd& y) const {
        y.assign(x.size(), 0.0); for (int r = 0; r < 2; ++r) rect_mv(rc16[r].slices, o.R2[r], x, y);
        vd xp(npp0, 0.0), yp(npp0, 0.0); std::array<vd, 9> X, VX, XV;
        for (int a = 0; a <= 8; ++a) {
            int b = 8 - a, nA = nA2[a], nB = nB2[a], dA = (int)pb.st_idx_pc[a].size(), dB = (int)pb.st_idx_pc[b].size();
            X[a].resize(nA * nB); for (int i = 0; i < nA * nB; ++i) X[a][i] = x[tab2[a][i]];
            VX[a].assign(dA * nB, 0.0); gemm(0, 0, dA, nB, nA, 1.0, pb.V_pc[a].data(), nA, X[a].data(), nB, 0.0, VX[a].data(), nB);
            XV[a].assign(nA * dB, 0.0); gemm(0, 1, nA, dB, nB, 1.0, X[a].data(), nB, pb.V_pc[b].data(), nB, 0.0, XV[a].data(), dB);
            vd Z(dA * dB); gemm(0, 1, dA, dB, nB, 1.0, VX[a].data(), nB, pb.V_pc[b].data(), nB, 0.0, Z.data(), dB);
            for (int i = 0; i < dA * dB; ++i) xp[slot[a][i]] = Z[i];
        }
        for (int i = 0; i < npp0; ++i) { double s = 0; const double* r = &o.E.PP[(size_t)(pp0[i].first * d + pp0[i].second) * d2]; for (int j = 0; j < npp0; ++j) s += r[pp0[j].first * d + pp0[j].second] * xp[j]; yp[i] = s; }
        for (int a = 0; a <= 8; ++a) {
            int b = 8 - a, nA = nA2[a], nB = nB2[a], dA = (int)pb.st_idx_pc[a].size(), dB = (int)pb.st_idx_pc[b].size();
            vd Y(nA * nB, 0.0), Z(dA * dB), T(dA * nB, 0.0), Yq(nA * dB, 0.0);
            for (int i = 0; i < dA * dB; ++i) Z[i] = yp[slot[a][i]];
            gemm(0, 0, dA, nB, dB, 1.0, Z.data(), dB, pb.V_pc[b].data(), nB, 0.0, T.data(), nB);
            for (int q = 0; q < NQ; ++q) {
                if (dA && pb.Q_nonzero[q][b]) { vd m(dA * dA), t(dA * nB); for (int i = 0; i < dA; ++i) for (int j = 0; j < dA; ++j) m[i * dA + j] = o.E.PQ[q][pb.st_idx_pc[a][i] * d + pb.st_idx_pc[a][j]];
                    gemm(0, 0, dA, nB, dA, 1.0, m.data(), dA, VX[a].data(), nB, 0.0, t.data(), nB); gemm(0, 0, dA, nB, nB, 1.0, t.data(), nB, pb.Q_pc[q][b].data(), nB, 1.0, T.data(), nB); }
                if (dB && pb.Q_nonzero[q][a]) { vd m(dB * dB), t(nA * dB); for (int i = 0; i < dB; ++i) for (int j = 0; j < dB; ++j) m[i * dB + j] = o.EQP[q][pb.st_idx_pc[b][i] * d + pb.st_idx_pc[b][j]];
                    gemm(0, 1, nA, dB, dB, 1.0, XV[a].data(), dB, m.data(), dB, 0.0, t.data(), dB); gemm(0, 0, nA, dB, nA, 1.0, pb.Q_pc[q][a].data(), nA, t.data(), dB, 1.0, Yq.data(), dB); }
            }
            gemm(1, 0, nA, nB, dA, 1.0, pb.V_pc[a].data(), nA, T.data(), nB, 1.0, Y.data(), nB);
            gemm(0, 0, nA, nB, dB, 1.0, Yq.data(), dB, pb.V_pc[b].data(), nB, 1.0, Y.data(), nB);
            for (int qa = 0; qa < NQ; ++qa) if (pb.Q_nonzero[qa][a]) { vd QX(nA * nB); gemm(0, 0, nA, nB, nA, 1.0, pb.Q_pc[qa][a].data(), nA, X[a].data(), nB, 0.0, QX.data(), nB);
                for (int qb = 0; qb < NQ; ++qb) if (pb.Q_nonzero[qb][b]) gemm(0, 0, nA, nB, nB, o.E.QQ[qq(qa, qb)], QX.data(), nB, pb.Q_pc[qb][b].data(), nB, 1.0, Y.data(), nB); }
            for (int i = 0; i < nA * nB; ++i) y[tab2[a][i]] -= Y[i];
        }
    }
    void gL2(const vd& v, vd& g) const {
        Op12 GW; GW.init(pt12); Mat256 A = mat256_zero(), Bq = A, C = A;
        auto G0 = rect_rdm(rc16[0].slices, v), G1 = rect_rdm(rc16[1].slices, v);
        for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < G0[pc].size(); ++i) GW.blk[pc][i] = G0[pc][i] + G1[pc][i];
        pull_embed(G0, GW, eB, Bq, 1.0); pull_embed(G0, GW, eMid, C, 1.0); pull_embed(G1, GW, eA, A, 1.0);
        Mat256 P, O; for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) { P[i][j] = 0.25 * (A[i][j] + Bq[i][j]); O[i][j] = A[i][j] + Bq[r8.p.r180[i]][r8.p.r180[j]]; }
        r12.to_x(GW, &g[oW6]); r8.to_x(r8.c4avg(P, false), &g[oWP]); r8.to_x(r8.c4avg(O, true), &g[oOR]); r8.to_x(r8.c2avg(C), &g[oWB]);
        GM G; std::array<vd, 3> QP; for (auto& q : QP) q.assign(d2, 0.0); vd xp(npp0, 0.0);
        for (int a = 0; a <= 8; ++a) {
            int b = 8 - a, nA = nA2[a], nB = nB2[a], dA = (int)pb.st_idx_pc[a].size(), dB = (int)pb.st_idx_pc[b].size();
            vd X(nA * nB), VX(dA * nB), XV(nA * dB), Z(dA * dB); for (int i = 0; i < nA * nB; ++i) X[i] = v[tab2[a][i]];
            gemm(0, 0, dA, nB, nA, 1.0, pb.V_pc[a].data(), nA, X.data(), nB, 0.0, VX.data(), nB); gemm(0, 1, nA, dB, nB, 1.0, X.data(), nB, pb.V_pc[b].data(), nB, 0.0, XV.data(), dB);
            gemm(0, 1, dA, dB, nB, 1.0, VX.data(), nB, pb.V_pc[b].data(), nB, 0.0, Z.data(), dB); for (int i = 0; i < dA * dB; ++i) xp[slot[a][i]] = Z[i];
            for (int q = 0; q < NQ; ++q) {
                if (dA && pb.Q_nonzero[q][b]) { vd t(dA * nB), m(dA * dA); gemm(0, 0, dA, nB, nB, 1.0, VX.data(), nB, pb.Q_pc[q][b].data(), nB, 0.0, t.data(), nB); gemm(0, 1, dA, dA, nB, -1.0, t.data(), nB, VX.data(), nB, 0.0, m.data(), dA);
                    for (int i = 0; i < dA; ++i) for (int j = 0; j < dA; ++j) G.PQ[q][pb.st_idx_pc[a][i] * d + pb.st_idx_pc[a][j]] += m[i * dA + j]; }
                if (dB && pb.Q_nonzero[q][a]) { vd t(nA * dB), m(dB * dB); gemm(0, 0, nA, dB, nA, 1.0, pb.Q_pc[q][a].data(), nA, XV.data(), dB, 0.0, t.data(), dB); gemm(1, 0, dB, dB, nA, -1.0, t.data(), dB, XV.data(), dB, 0.0, m.data(), dB);
                    for (int i = 0; i < dB; ++i) for (int j = 0; j < dB; ++j) QP[q][pb.st_idx_pc[b][i] * d + pb.st_idx_pc[b][j]] += m[i * dB + j]; }
            }
            for (int qa = 0; qa < NQ; ++qa) if (pb.Q_nonzero[qa][a]) { vd QX(nA * nB), QY(nA * nB); gemm(0, 0, nA, nB, nA, 1.0, pb.Q_pc[qa][a].data(), nA, X.data(), nB, 0.0, QX.data(), nB);
                for (int qb = 0; qb < NQ; ++qb) if (pb.Q_nonzero[qb][b]) { gemm(0, 0, nA, nB, nB, 1.0, QX.data(), nB, pb.Q_pc[qb][b].data(), nB, 0.0, QY.data(), nB); G.QQ[qq(qa, qb)] -= dot(QX, QY); } }
        }
        for (int i = 0; i < npp0; ++i) for (int j = 0; j < npp0; ++j) G.PP[(size_t)(pp0[i].first * d + pp0[i].second) * d2 + pp0[j].first * d + pp0[j].second] = -xp[i] * xp[j];
        for (int q = 0; q < NQ; ++q) { auto t = conj1(pb.R180, QP[q], true); for (int i = 0; i < d2; ++i) G.PQ[q][i] += t[i]; }
        int n = ps.np; vd T(d2 * n), K(n * n); gemm(0, 0, d2, n, d2, 1.0, G.PP.data(), d2, ps.B.data(), n, 0.0, T.data(), n); gemm(1, 0, n, n, d2, 1.0, ps.B.data(), n, T.data(), n, 0.0, K.data(), n);
        double gu = 0; for (int i = 0; i < d2; ++i) gu += G.PP[(size_t)i * d2 + i]; for (int i = 0; i < n; ++i) gu -= K[i * n + i];
        for (int q = 0; q < NQ; ++q) for (int i = 0; i < d; ++i) gu += G.PQ[q][i * d + i];
        for (double w : G.QQ) gu += w;
        ps.U_to_x(K, &g[oU], SU); g[oEnd] = 2 * SU * gu; g[oMid] = SU * gu;
        M_to_x(G, g);
    }
    static void map_mv(const EMap& m, const vd& M, int D, const vd& x, vd& y) {
        vd A, X, Y; for (size_t s = 0; s < m.tab.size(); ++s) { int na = (int)m.act[s].size(), ne = (int)m.env[s].size(); if (!na || !ne) continue;
            A.resize(na * na); X.resize(na * ne); Y.resize(na * ne); for (int i = 0; i < na; ++i) for (int j = 0; j < na; ++j) A[i * na + j] = 0.5 * M[(size_t)m.act[s][i] * D + m.act[s][j]];
            for (int i = 0; i < na * ne; ++i) X[i] = x[m.tab[s][i]]; gemm(0, 0, na, ne, na, 1.0, A.data(), na, X.data(), ne, 0.0, Y.data(), ne); for (int i = 0; i < na * ne; ++i) y[m.tab[s][i]] += Y[i]; }
    }
    static void map_rdm(const EMap& m, int D, const vd& v, vd& G) {
        vd X, Y; for (size_t s = 0; s < m.tab.size(); ++s) { int na = (int)m.act[s].size(), ne = (int)m.env[s].size(); if (!na || !ne) continue;
            X.resize(na * ne); Y.resize(na * na); for (int i = 0; i < na * ne; ++i) X[i] = v[m.tab[s][i]]; gemm(0, 1, na, na, ne, 0.5, X.data(), ne, X.data(), ne, 0.0, Y.data(), na);
            for (int i = 0; i < na; ++i) for (int j = 0; j < na; ++j) G[(size_t)m.act[s][i] * D + m.act[s][j]] += Y[i * na + j]; }
    }
    // Amplitudes of a four-plaquette vector on P x P (Sz = 0), pairs (0,1),(2,3) or their rotated images (1,3),(0,2).
    void toPP(const EMap& m, const vd& Bm, const vd& x, vd& c) const {
        int n = ps.np; c.assign(ps.codes.at(0).size(), 0.0); vd X, T, C;
        for (int s = 0; s < 9; ++s) { std::vector<int> a, b; for (int i = 0; i < n; ++i) { if (ps.M[i] == s - 4) a.push_back(i); if (ps.M[i] == 4 - s) b.push_back(i); } if (a.empty()) continue;
            int na = (int)m.act[s].size(), ne = (int)m.env[s].size(), pa = (int)a.size(), pp = (int)b.size(); X.resize(na * ne); for (int i = 0; i < na * ne; ++i) X[i] = x[m.tab[s][i]];
            vd BA(na * pa), BE(ne * pp); for (int i = 0; i < na; ++i) for (int j = 0; j < pa; ++j) BA[i * pa + j] = Bm[m.act[s][i] * n + a[j]]; for (int i = 0; i < ne; ++i) for (int j = 0; j < pp; ++j) BE[i * pp + j] = Bm[m.env[s][i] * n + b[j]];
            T.resize(pa * ne); C.resize(pa * pp); gemm(1, 0, pa, ne, na, 1.0, BA.data(), pa, X.data(), ne, 0.0, T.data(), ne); gemm(0, 0, pa, pp, ne, 1.0, T.data(), ne, BE.data(), pp, 0.0, C.data(), pp);
            for (int i = 0; i < pa; ++i) for (int j = 0; j < pp; ++j) c[ps.pos.at(0)[a[i] * n + b[j]]] = C[i * pp + j]; }
    }
    void fromPP(const EMap& m, const vd& Bm, const vd& c, vd& y, double f) const {
        int n = ps.np; vd X, T, C;
        for (int s = 0; s < 9; ++s) { std::vector<int> a, b; for (int i = 0; i < n; ++i) { if (ps.M[i] == s - 4) a.push_back(i); if (ps.M[i] == 4 - s) b.push_back(i); } if (a.empty()) continue;
            int na = (int)m.act[s].size(), ne = (int)m.env[s].size(), pa = (int)a.size(), pp = (int)b.size();
            vd BA(na * pa), BE(ne * pp); for (int i = 0; i < na; ++i) for (int j = 0; j < pa; ++j) BA[i * pa + j] = Bm[m.act[s][i] * n + a[j]]; for (int i = 0; i < ne; ++i) for (int j = 0; j < pp; ++j) BE[i * pp + j] = Bm[m.env[s][i] * n + b[j]];
            C.resize(pa * pp); for (int i = 0; i < pa; ++i) for (int j = 0; j < pp; ++j) C[i * pp + j] = c[ps.pos.at(0)[a[i] * n + b[j]]];
            T.resize(pa * ne); X.resize(na * ne); gemm(0, 1, pa, ne, pp, f, C.data(), pp, BE.data(), pp, 0.0, T.data(), ne); gemm(0, 0, na, ne, pa, 1.0, BA.data(), pa, T.data(), ne, 0.0, X.data(), ne);
            for (int i = 0; i < na * ne; ++i) y[m.tab[s][i]] += X[i]; }
    }
    void mvL3(const Ops& o, const vd& x, vd& y) const {
        y.assign(dim4, 0.0); for (int e = 0; e < 4; ++e) map_mv(em4[e], e < 2 ? o.M.PP : o.PPV, d2, x, y);
        vd c, w; int n0 = (int)ps.codes.at(0).size();
        for (int k = 0; k < 2; ++k) { auto& m = em4[k ? 3 : 0]; auto& b = k ? BR : ps.B; toPP(m, b, x, c); w.assign(n0, 0.0); cblas_dgemv(CblasRowMajor, CblasNoTrans, n0, n0, 1.0, o.W.at(0).data(), n0, c.data(), 1, 0.0, w.data(), 1); fromPP(m, b, w, y, -1.0); }
    }
    void gL3(const vd& v, vd& g) const {
        GM G; vd V(d4, 0.0); for (int e = 0; e < 4; ++e) map_rdm(em4[e], d2, v, e < 2 ? G.PP : V); auto t = conjRR(V, true); for (size_t i = 0; i < d4; ++i) G.PP[i] += t[i];
        M_to_x(G, g); std::map<int, vd> W; vd c; int n0 = (int)ps.codes.at(0).size(); W[0].assign((size_t)n0 * n0, 0.0);
        for (int k = 0; k < 2; ++k) { toPP(em4[k ? 3 : 0], k ? BR : ps.B, v, c); cblas_dger(CblasRowMajor, n0, n0, -1.0, c.data(), 1, c.data(), 1, W[0].data(), n0); }
        ps.W_to_x(W, &g[oW], SW);
    }
    void mvL3q(const Ops& o, int q, const vd& x, vd& y) const { y.assign(dim3, 0.0); map_mv(em3[0], o.M.PP, d2, x, y); map_mv(em3[1], o.PPV, d2, x, y); map_mv(sm3[0], o.M.PQ[q], d, x, y); map_mv(sm3[1], o.PQV[q], d, x, y); }
    void gL3q(int q, const vd& v, vd& g) const {
        GM G; vd V(d4, 0.0), V1(d2, 0.0); map_rdm(em3[0], d2, v, G.PP); map_rdm(em3[1], d2, v, V); map_rdm(sm3[0], d, v, G.PQ[q]); map_rdm(sm3[1], d, v, V1);
        auto t = conjRR(V, true); for (size_t i = 0; i < d4; ++i) G.PP[i] += t[i]; auto t1 = conj1(pb.R90, V1, true); for (int i = 0; i < d2; ++i) G.PQ[q][i] += t1[i]; M_to_x(G, g);
    }
    // L3 sectors with two or more plaquettes outside the 23-state space. Sector codes: 100+ adjacent pair, 200+ diagonal, 300+ three, 400+ four.
    void smallL3(const Ops& o, std::vector<Ritz>& out) const {
        for (int a = 0; a < 3; ++a) for (int b = a; b < 3; ++b) {
            vd H(npp0 * npp0); double sh = 0.5 * o.M.QQ[qq(a, b)];
            for (int i = 0; i < npp0; ++i) for (int j = 0; j < npp0; ++j) { auto [a1, b1] = pp0[i]; auto [a2, b2] = pp0[j]; double v = 0.5 * o.M.PP[(size_t)(a1 * d + b1) * d2 + a2 * d + b2]; if (b1 == b2) v += 0.5 * o.PQV[a][a1 * d + a2]; if (a1 == a2) v += 0.5 * o.PQV[b][b1 * d + b2]; if (i == j) v += sh; H[i * npp0 + j] = v; }
            vd w = syev(npp0, H); for (int k = 0; k < 2; ++k) out.push_back({2, 100 + 3 * a + b, w[k], vd(&H[k * npp0], &H[k * npp0] + npp0)});
        }
        for (int a = 0; a < 3; ++a) for (int b = a; b < 3; ++b) {
            vd A(d2), B(d2); for (int i = 0; i < d2; ++i) { A[i] = 0.5 * (o.M.PQ[a][i] + o.PQV[b][i]); B[i] = 0.5 * (o.QPH[b][i] + o.QPV[a][i]); }
            vd w = syev(d, A), u = syev(d, B), v(A.begin(), A.begin() + d); v.insert(v.end(), B.begin(), B.begin() + d); out.push_back({2, 200 + 3 * a + b, w[0] + u[0], v});
        }
        for (int s = 0; s < 27; ++s) { int a = s / 9, b = s / 3 % 3, c = s % 3; vd A(d2); for (int i = 0; i < d2; ++i) A[i] = 0.5 * (o.M.PQ[a][i] + o.PQV[b][i]) + (i % (d + 1) == 0 ? 0.5 * (o.M.QQ[qq(b, c)] + o.M.QQ[qq(a, c)]) : 0.0); vd w = syev(d, A); out.push_back({2, 300 + s, w[0], vd(A.begin(), A.begin() + d)}); }
        for (int s = 0; s < 81; ++s) { int a = s / 27, b = s / 9 % 3, c = s / 3 % 3, e = s % 3; out.push_back({2, 400 + s, 0.5 * (o.M.QQ[qq(a, b)] + o.M.QQ[qq(c, e)] + o.M.QQ[qq(a, c)] + o.M.QQ[qq(b, e)]), {}}); }
    }
    void gsmallL3(int sec, const vd& v, vd& g) const {
        GM G; std::array<vd, 3> V; for (auto& q : V) q.assign(d2, 0.0); int s = sec % 100;
        if (sec < 200) { int a = s / 3, b = s % 3; for (int i = 0; i < npp0; ++i) for (int j = 0; j < npp0; ++j) { auto [a1, b1] = pp0[i]; auto [a2, b2] = pp0[j]; double w = 0.5 * v[i] * v[j]; G.PP[(size_t)(a1 * d + b1) * d2 + a2 * d + b2] += w; if (b1 == b2) V[a][a1 * d + a2] += w; if (a1 == a2) V[b][b1 * d + b2] += w; } G.QQ[qq(a, b)] += 0.5; }
        else if (sec < 300) { int a = s / 3, b = s % 3; std::array<vd, 3> H = V, U = V; for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) { double w = 0.5 * v[i] * v[j], u = 0.5 * v[d + i] * v[d + j]; G.PQ[a][i * d + j] += w; V[b][i * d + j] += w; H[b][i * d + j] += u; U[a][i * d + j] += u; }
            for (int q = 0; q < 3; ++q) { auto t = conj1(pb.R180, H[q], true), t2 = conj1(pb.R180, conj1(pb.R90, U[q], true), true); for (int i = 0; i < d2; ++i) G.PQ[q][i] += t[i] + t2[i]; } }
        else if (sec < 400) { int a = s / 9, b = s / 3 % 3, c = s % 3; for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) { double w = 0.5 * v[i] * v[j]; G.PQ[a][i * d + j] += w; V[b][i * d + j] += w; } G.QQ[qq(b, c)] += 0.5; G.QQ[qq(a, c)] += 0.5; }
        else { int a = s / 27, b = s / 9 % 3, c = s / 3 % 3, e = s % 3; G.QQ[qq(a, b)] += 0.5; G.QQ[qq(c, e)] += 0.5; G.QQ[qq(a, c)] += 0.5; G.QQ[qq(b, e)] += 0.5; }
        for (int q = 0; q < 3; ++q) { auto t = conj1(pb.R90, V[q], true); for (int i = 0; i < d2; ++i) G.PQ[q][i] += t[i]; }
        M_to_x(G, g);
    }
    // L4, all pairs in P: weights of U_P are 1/3 on A, B, C; the B term is split evenly between the two W patches.
    std::pair<std::map<int, vd>, std::map<int, vd>> patches(const Ops& o) const {
        std::map<int, vd> P, Q; int n = ps.np;
        for (auto& [t, W] : o.W) { int m = (int)ps.codes.at(t).size(); vd A(W), B; for (double& v : A) v *= 0.5; B = A;
            for (int i = 0; i < m; ++i) { auto [a, b] = ps.codes.at(t)[i]; for (int k = 0; k < n; ++k) { if (ps.M[k] == ps.M[a]) { int j = ps.pos.at(t)[k * n + b]; double u = o.UP[a * n + k] / 3; A[(size_t)i * m + j] += u; B[(size_t)i * m + j] += 0.5 * u; } if (ps.M[k] == ps.M[b]) { int j = ps.pos.at(t)[a * n + k]; double u = o.UP[b * n + k] / 3; A[(size_t)i * m + j] += 0.5 * u; B[(size_t)i * m + j] += u; } } }
            P[t] = std::move(A); Q[t] = std::move(B); }
        return {P, Q};
    }
    void mvL4(const std::pair<std::map<int, vd>, std::map<int, vd>>& PQ, const vd& x, vd& y) const {
        y.assign(dim6, 0.0); vd X, Y;
        for (int k = 0; k < 2; ++k) for (auto& s : k ? slBC : slAB) { X.resize((size_t)s.na * s.ne); Y.resize(X.size()); for (size_t i = 0; i < X.size(); ++i) X[i] = x[s.tab[i]]; gemm(0, 0, s.na, s.ne, s.na, 1.0, (k ? PQ.second : PQ.first).at(s.M).data(), s.na, X.data(), s.ne, 0.0, Y.data(), s.ne); for (size_t i = 0; i < X.size(); ++i) y[s.tab[i]] += Y[i]; }
    }
    void gW(const std::map<int, vd>& G, double ca, double cb, vd& GU) const { // partial traces onto the first (ca) and second (cb) pair
        int n = ps.np; for (auto& [t, A] : G) { int m = (int)ps.codes.at(t).size(); for (int i = 0; i < m; ++i) { auto [a, b] = ps.codes.at(t)[i]; for (int k = 0; k < n; ++k) { if (ps.M[k] == ps.M[a]) GU[a * n + k] += ca * A[(size_t)i * m + ps.pos.at(t)[k * n + b]]; if (ps.M[k] == ps.M[b]) GU[b * n + k] += cb * A[(size_t)i * m + ps.pos.at(t)[a * n + k]]; } } }
    }
    void gL4(const vd& v, vd& g) const {
        std::map<int, vd> A, B, S; vd X, GU(ps.np * ps.np, 0.0);
        for (int k = 0; k < 2; ++k) for (auto& s : k ? slBC : slAB) { X.resize((size_t)s.na * s.ne); for (size_t i = 0; i < X.size(); ++i) X[i] = v[s.tab[i]]; auto& G = (k ? B : A)[s.M]; G.assign((size_t)s.na * s.na, 0.0); gemm(0, 1, s.na, s.na, s.ne, 1.0, X.data(), s.ne, X.data(), s.ne, 0.0, G.data(), s.na); }
        gW(A, 1.0 / 3, 0.5 / 3, GU); gW(B, 0.5 / 3, 1.0 / 3, GU);
        for (auto& [t, G] : A) { S[t] = G; for (size_t i = 0; i < G.size(); ++i) S[t][i] = 0.5 * (G[i] + B[t][i]); }
        ps.W_to_x(S, &g[oW], SW); ps.U_to_x(GU, &g[oU], SU);
    }
    // L4 with at least one pair outside P. Codes: 1 = A,B in P (C out); 2 = A,C in P; 3 = only A in P; 4 = only B in P; 5 = none.
    void smallL4(const Ops& o, std::vector<Ritz>& out) const {
        for (size_t k = 0; k < ps.wb.size(); ++k) { auto& b = ps.wb[k]; int n = (int)ps.codes.at(b.S).size(), np = ps.np; const double* U = b.U[2 * b.S].data();
            vd H((size_t)n * n, 0.0), T((size_t)b.m * n), K((size_t)b.m * b.m);
            for (int i = 0; i < n; ++i) { auto [a, c] = ps.codes.at(b.S)[i]; for (int l = 0; l < np; ++l) { if (ps.M[l] == ps.M[a]) H[(size_t)i * n + ps.pos.at(b.S)[l * np + c]] += o.UP[a * np + l] / 3; if (ps.M[l] == ps.M[c]) H[(size_t)i * n + ps.pos.at(b.S)[a * np + l]] += o.UP[c * np + l] / 3; } }
            gemm(0, 0, b.m, n, n, 1.0, U, n, H.data(), n, 0.0, T.data(), n); gemm(0, 1, b.m, b.m, n, 1.0, T.data(), n, U, n, 0.0, K.data(), b.m);
            for (size_t i = 0; i < K.size(); ++i) K[i] += 0.5 * SW / std::sqrt(2 * b.S + 1) * o.xw[b.off + i];
            vd w = syev(b.m, K); for (int r = 0; r < std::min(2, b.m); ++r) { vd f(n, 0.0); for (int i = 0; i < b.m; ++i) cblas_daxpy(n, K[(size_t)r * b.m + i], U + (size_t)i * n, 1, f.data(), 1); f.push_back(b.S); out.push_back({3, 1, w[r] + o.uend, f}); } }
        vd K = o.UP; vd w = syev(ps.np, K); vd v(K.begin(), K.begin() + ps.np);
        out.push_back({3, 2, 2 * w[0] / 3 + o.umid, v}); out.push_back({3, 3, w[0] / 3 + o.umid + o.uend, v}); out.push_back({3, 4, w[0] / 3 + 2 * o.uend, v}); out.push_back({3, 5, 2 * o.uend + o.umid, {}});
    }
    void gsmallL4(int sec, const vd& v, vd& g) const {
        static const double ce[6] = {0, 1, 0, 1, 2, 2}, cm[6] = {0, 0, 1, 1, 0, 1}, cu[6] = {0, 0, 2, 1, 1, 0};
        g[oEnd] = SU * ce[sec]; g[oMid] = SU * cm[sec]; int n = ps.np; vd GU(n * n, 0.0);
        if (sec == 1) { int t = (int)v.back(), m = (int)v.size() - 1; std::map<int, vd> G; G[t].assign((size_t)m * m, 0.0); cblas_dger(CblasRowMajor, m, m, 1.0, v.data(), 1, v.data(), 1, G[t].data(), m); gW(G, 1.0 / 3, 1.0 / 3, GU); for (double& a : G[t]) a *= 0.5; ps.W_to_x(G, &g[oW], SW); }
        else if (sec < 5) cblas_dger(CblasRowMajor, n, n, cu[sec] / 3, v.data(), 1, v.data(), 1, GU.data(), n);
        ps.U_to_x(GU, &g[oU], SU);
    }
    vd grad(const Ritz& r) const {
        vd g(N, 0.0);
        if (r.cl == 0) gL1(r.v, g); else if (r.cl == 1) gL2(r.v, g);
        else if (r.cl == 2) { if (r.sec == 0) gL3(r.v, g); else if (r.sec < 4) gL3q(r.sec - 1, r.v, g); else gsmallL3(r.sec, r.v, g); }
        else { if (r.sec == 0) gL4(r.v, g); else gsmallL4(r.sec, r.v, g); }
        return g;
    }
    // All sectors of all clusters. warm holds the previous lowest vectors.
    int lanL1 = 0; // Lanczos steps for L1, whose lowest levels converge slowest
    std::vector<Ritz> eval(const vd& x, std::map<int, vd>& warm, int it, int keep) const {
        Ops o = build(x); std::array<std::vector<Ritz>, 3> part;
        auto run = [&](int th, int cl, int sec, int dim, const vd* phi, int zero, auto&& mv) { auto w = warm.find(10 * cl + sec); auto r = lanczos_vec(dim, phi, zero, mv, cl == 0 ? std::max(it, lanL1) : it, keep, w == warm.end() ? nullptr : &w->second, 1234567 + 10 * cl + sec); for (size_t k = 0; k < r.evals.size(); ++k) part[th].push_back({cl, sec, r.evals[k], std::move(r.vecs[k])}); };
        std::thread t0([&] { run(0, 0, 0, (int)sp18.states.size(), &sp18.phi_d, -1, [&](const vd& a, vd& b) { mvL1(o, a, b); }); });
        { run(1, 1, 0, (int)sp16.states.size(), &sp16.phi_d, -1, [&](const vd& a, vd& b) { mvL2(o, a, b); }); auto PQ = patches(o); run(1, 3, 0, dim6, nullptr, zero6, [&](const vd& a, vd& b) { mvL4(PQ, a, b); }); smallL4(o, part[1]); }
        run(2, 2, 0, dim4, nullptr, zero4, [&](const vd& a, vd& b) { mvL3(o, a, b); });
        for (int q = 0; q < 3; ++q) run(2, 2, q + 1, dim3, nullptr, -1, [&](const vd& a, vd& b) { mvL3q(o, q, a, b); });
        smallL3(o, part[2]); t0.join();
        std::vector<Ritz> all; for (auto& p : part) for (auto& r : p) all.push_back(std::move(r)); return all;
    }
    vd load_old(const std::string& path) const { // checkpoint of phase 37b (operators of phases 43 and 48 are the same objects)
        std::ifstream f(path, std::ios::binary); assert(f.good()); f.seekg(16 + d * 256 * 8);
        auto rd = [&](Mat256& M) { f.read((char*)&M[0][0], 65536 * 8); }; Mat256 O, P, B, C; rd(O); rd(P); rd(B); rd(C);
        GM M; f.read((char*)M.PP.data(), d4 * 8); for (auto& q : M.PQ) f.read((char*)q.data(), d2 * 8); f.read((char*)M.QQ.data(), 48);
        Op12 O6, W6; O6.init(pt12); W6.init(pt12); for (auto& b : O6.blk) f.read((char*)b.data(), b.size() * 8); for (auto& b : W6.blk) f.read((char*)b.data(), b.size() * 8); assert(f.good());
        vd x(N, 0.0); r8.to_x(r8.c4avg(O, true), &x[oEv]); std::copy(&x[oEv], &x[oEv] + r8.n, &x[oOd]); r8.to_x(r8.c4avg(P, false), &x[oWP]); r8.to_x(r8.c2avg(B), &x[oWB]); r12.to_x(O6, &x[oO6]); r12.to_x(W6, &x[oW6]); M_to_x(M, x);
        return x;
    }
};
