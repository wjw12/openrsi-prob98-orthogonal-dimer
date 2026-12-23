// Block versions (k vectors at once, stored n x k) of the matrix-vector products and gradients of snap/solver.hpp.
#pragma once
#include "snap/solver.hpp"
#include <functional>
using vf = std::vector<float>;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void gm(bool ta, bool tb, int m, int n, int k, double al, const double* A, int lda, const double* B, int ldb, double be, double* C, int ldc) { if (m && n && k) cblas_dgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, m, n, k, al, A, lda, B, ldb, be, C, ldc); }
static void gm(bool ta, bool tb, int m, int n, int k, double al, const float* A, int lda, const float* B, int ldb, double be, float* C, int ldc) { if (m && n && k) cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, m, n, k, (float)al, A, lda, B, ldb, (float)be, C, ldc); }
template <class T> static void gather(const std::vector<int>& tab, const T* x, T* X, int k) { for (size_t i = 0; i < tab.size(); ++i) std::copy_n(x + (size_t)tab[i] * k, k, X + i * k); }
template <class T> static void scatter(const std::vector<int>& tab, const T* X, T* y, int k) { for (size_t i = 0; i < tab.size(); ++i) { T* yy = y + (size_t)tab[i] * k; const T* xx = X + i * k; for (int j = 0; j < k; ++j) yy[j] += xx[j]; } }

struct Sec { int cl, sec, n, zero; const vd* phi; }; // iterative sectors

template <class T> struct OpsT {
    using V = std::vector<T>;
    std::array<std::array<V, 13>, 4> R; std::array<std::array<V, 13>, 2> R2;
    V EPP; std::array<std::array<V, 9>, 3> EPQ, EQP, Q; std::array<V, 9> Vp; std::array<std::array<V, 9>, 3> Qmix;
    struct MapOp { std::vector<V> A; }; std::array<MapOp, 4> m4; std::array<MapOp, 2> m3; std::array<std::array<MapOp, 2>, 3> s3;
    V W0; std::array<std::array<V, 9>, 2> BA, BE; std::map<int, V> P, Qm;
    template <class A> static V c(const A& a) { return V(a.begin(), a.end()); }
    static MapOp mk(const Solver::EMap& m, const vd& M, int D) { MapOp o; for (auto& a : m.act) { int na = (int)a.size(); V A(na * na); for (int i = 0; i < na; ++i) for (int j = 0; j < na; ++j) A[i * na + j] = (T)(0.5 * M[(size_t)a[i] * D + a[j]]); o.A.push_back(A); } return o; }
    OpsT(const Solver& s, const Solver::Ops& o, bool l4) {
        for (int r = 0; r < 4; ++r) for (int p = 0; p < 13; ++p) R[r][p] = c(o.R[r].blk[p]);
        for (int r = 0; r < 2; ++r) for (int p = 0; p < 13; ++p) R2[r][p] = c(o.R2[r].blk[p]);
        int n0 = s.npp0; EPP.resize(n0 * n0); for (int i = 0; i < n0; ++i) for (int j = 0; j < n0; ++j) EPP[i * n0 + j] = (T)o.E.PP[(size_t)(s.pp0[i].first * d + s.pp0[i].second) * d2 + s.pp0[j].first * d + s.pp0[j].second];
        for (int a = 0; a < 9; ++a) { Vp[a] = c(s.pb.V_pc[a]); auto& st = s.pb.st_idx_pc[a]; int dA = (int)st.size();
            for (int q = 0; q < 3; ++q) { Q[q][a] = c(s.pb.Q_pc[q][a]); EPQ[q][a].resize(dA * dA); EQP[q][a].resize(dA * dA); for (int i = 0; i < dA; ++i) for (int j = 0; j < dA; ++j) { EPQ[q][a][i * dA + j] = (T)o.E.PQ[q][st[i] * d + st[j]]; EQP[q][a][i * dA + j] = (T)o.EQP[q][st[i] * d + st[j]]; } } }
        for (int qa = 0; qa < 3; ++qa) for (int b = 0; b < 9; ++b) { Qmix[qa][b].assign(s.pb.Q_pc[0][b].size(), 0); for (int qb = 0; qb < 3; ++qb) for (size_t i = 0; i < Qmix[qa][b].size(); ++i) Qmix[qa][b][i] += (T)(o.E.QQ[qq(qa, qb)] * s.pb.Q_pc[qb][b][i]); }
        for (int e = 0; e < 4; ++e) m4[e] = mk(s.em4[e], e < 2 ? o.M.PP : o.PPV, d2);
        for (int e = 0; e < 2; ++e) { m3[e] = mk(s.em3[e], e ? o.PPV : o.M.PP, d2); for (int q = 0; q < 3; ++q) s3[q][e] = mk(s.sm3[e], e ? o.PQV[q] : o.M.PQ[q], d); }
        if (l4) { W0 = c(o.W.at(0)); auto pq = s.patches(o); for (auto& [t, m] : pq.first) P[t] = c(m); for (auto& [t, m] : pq.second) Qm[t] = c(m); }
    }
};

struct Batch {
    const Solver& s; bool l4; std::vector<Sec> secs;
    std::array<std::array<std::vector<int>, 9>, 2> ppa; // unused states per Sz of the pair basis: [0] M = s-4, [1] M = 4-s
    std::array<std::array<vd, 9>, 2> bA, bE;            // pair basis restricted to Sz, for the two orientations
    Batch(const Solver& S, bool with_l4) : s(S), l4(with_l4) {
        secs = {{0, 0, (int)s.sp18.states.size(), -1, &s.sp18.phi_d}, {1, 0, (int)s.sp16.states.size(), -1, &s.sp16.phi_d}, {2, 0, s.dim4, s.zero4, nullptr}, {2, 1, s.dim3, -1, nullptr}, {2, 2, s.dim3, -1, nullptr}, {2, 3, s.dim3, -1, nullptr}};
        if (l4) secs.push_back({3, 0, s.dim6, s.zero6, nullptr});
        int n = s.ps.np; for (int q = 0; q < 9; ++q) for (int i = 0; i < n; ++i) { if (s.ps.M[i] == q - 4) ppa[0][q].push_back(i); if (s.ps.M[i] == 4 - q) ppa[1][q].push_back(i); }
        for (int k = 0; k < 2; ++k) { auto& m = s.em4[k ? 3 : 0]; auto& B = k ? s.BR : s.ps.B; for (int q = 0; q < 9; ++q) { for (int i : m.act[q]) for (int j : ppa[0][q]) bA[k][q].push_back(B[i * n + j]); for (int i : m.env[q]) for (int j : ppa[1][q]) bE[k][q].push_back(B[i * n + j]); } }
    }
    // Y_i = A X_i for every i (contraction of the middle index of rows x nB x k)
    template <class T> static void mid(bool tr, int rows, int out, int in, int k, const T* A, int lda, const T* X, T* Y, double be) { for (int i = 0; i < rows; ++i) gm(tr, false, out, k, in, 1.0, A, lda, X + (size_t)i * in * k, k, be, Y + (size_t)i * out * k, k); }
    template <class T, class Sl> static void rects(const Sl& slices, const std::array<std::vector<T>, 13>& A, const T* x, T* y, int k) {
        std::vector<T> X, Y; for (auto& l : slices) { size_t z = l.tab.size() * k; X.resize(z); Y.resize(z); gather(l.tab, x, X.data(), k); gm(false, false, l.na, l.ne * k, l.na, 1.0, A[l.pc].data(), l.na, X.data(), l.ne * k, 0.0, Y.data(), l.ne * k); scatter(l.tab, Y.data(), y, k); } }
    template <class T> static void maps(const Solver::EMap& m, const typename OpsT<T>::MapOp& o, const T* x, T* y, int k) {
        std::vector<T> X, Y; for (size_t q = 0; q < m.tab.size(); ++q) { int na = (int)m.act[q].size(), ne = (int)m.env[q].size() * k; if (!na || !ne) continue; X.resize((size_t)na * ne); Y.resize(X.size()); gather(m.tab[q], x, X.data(), k); gm(false, false, na, ne, na, 1.0, o.A[q].data(), na, X.data(), ne, 0.0, Y.data(), ne); scatter(m.tab[q], Y.data(), y, k); } }
    template <class T> void toPP(int o, const T* x, std::vector<T>& c, int k) const {
        auto& m = s.em4[o ? 3 : 0]; int n = s.ps.np; c.assign(s.ps.codes.at(0).size() * k, 0); std::vector<T> X, Y, C;
        for (int q = 0; q < 9; ++q) { int pa = (int)ppa[0][q].size(), pp = (int)ppa[1][q].size(), na = (int)m.act[q].size(), ne = (int)m.env[q].size(); if (!pa) continue; std::vector<T> A(bA[o][q].begin(), bA[o][q].end()), E(bE[o][q].begin(), bE[o][q].end());
            X.resize((size_t)na * ne * k); gather(m.tab[q], x, X.data(), k); Y.resize((size_t)pa * ne * k); C.resize((size_t)pa * pp * k); gm(true, false, pa, ne * k, na, 1.0, A.data(), pa, X.data(), ne * k, 0.0, Y.data(), ne * k); mid(true, pa, pp, ne, k, E.data(), pp, Y.data(), C.data(), 0.0);
            for (int i = 0; i < pa; ++i) for (int j = 0; j < pp; ++j) std::copy_n(&C[(size_t)(i * pp + j) * k], k, &c[(size_t)s.ps.pos.at(0)[ppa[0][q][i] * n + ppa[1][q][j]] * k]); } }
    template <class T> void fromPP(int o, const std::vector<T>& c, T* y, int k) const {
        auto& m = s.em4[o ? 3 : 0]; int n = s.ps.np; std::vector<T> X, Y, C;
        for (int q = 0; q < 9; ++q) { int pa = (int)ppa[0][q].size(), pp = (int)ppa[1][q].size(), na = (int)m.act[q].size(), ne = (int)m.env[q].size(); if (!pa) continue; std::vector<T> A(bA[o][q].begin(), bA[o][q].end()), E(bE[o][q].begin(), bE[o][q].end());
            C.resize((size_t)pa * pp * k); for (int i = 0; i < pa; ++i) for (int j = 0; j < pp; ++j) std::copy_n(&c[(size_t)s.ps.pos.at(0)[ppa[0][q][i] * n + ppa[1][q][j]] * k], k, &C[(size_t)(i * pp + j) * k]);
            Y.resize((size_t)pa * ne * k); X.resize((size_t)na * ne * k); mid(false, pa, ne, pp, k, E.data(), pp, C.data(), Y.data(), 0.0); gm(false, false, na, ne * k, pa, -1.0, A.data(), pa, Y.data(), ne * k, 0.0, X.data(), ne * k); scatter(m.tab[q], X.data(), y, k); } }
    template <class T> void mvL2(const OpsT<T>& o, const T* x, T* y, int k) const {
        for (int r = 0; r < 2; ++r) rects(s.rc16[r].slices, o.R2[r], x, y, k);
        using V = std::vector<T>; int n0 = s.npp0; V xp((size_t)n0 * k), yp((size_t)n0 * k); std::array<V, 9> X, VX, XV;
        for (int a = 0; a < 9; ++a) { int b = 8 - a, nA = s.nA2[a], nB = s.nB2[a], dA = (int)s.pb.st_idx_pc[a].size(), dB = (int)s.pb.st_idx_pc[b].size();
            X[a].resize((size_t)nA * nB * k); gather(s.tab2[a], x, X[a].data(), k); VX[a].resize((size_t)dA * nB * k); gm(false, false, dA, nB * k, nA, 1.0, o.Vp[a].data(), nA, X[a].data(), nB * k, 0.0, VX[a].data(), nB * k);
            XV[a].resize((size_t)nA * dB * k); mid(false, nA, dB, nB, k, o.Vp[b].data(), nB, X[a].data(), XV[a].data(), 0.0);
            V Z((size_t)dA * dB * k); mid(false, dA, dB, nB, k, o.Vp[b].data(), nB, VX[a].data(), Z.data(), 0.0); for (int i = 0; i < dA * dB; ++i) std::copy_n(&Z[(size_t)i * k], k, &xp[(size_t)s.slot[a][i] * k]); }
        gm(false, false, n0, k, n0, 1.0, o.EPP.data(), n0, xp.data(), k, 0.0, yp.data(), k);
        for (int a = 0; a < 9; ++a) { int b = 8 - a, nA = s.nA2[a], nB = s.nB2[a], dA = (int)s.pb.st_idx_pc[a].size(), dB = (int)s.pb.st_idx_pc[b].size();
            V Y((size_t)nA * nB * k, 0), Z((size_t)dA * dB * k), Tm((size_t)dA * nB * k, 0), Yq((size_t)nA * dB * k, 0), t;
            for (int i = 0; i < dA * dB; ++i) std::copy_n(&yp[(size_t)s.slot[a][i] * k], k, &Z[(size_t)i * k]);
            mid(true, dA, nB, dB, k, o.Vp[b].data(), nB, Z.data(), Tm.data(), 0.0);
            for (int q = 0; q < 3; ++q) {
                if (dA && s.pb.Q_nonzero[q][b]) { t.resize(Tm.size()); gm(false, false, dA, nB * k, dA, 1.0, o.EPQ[q][a].data(), dA, VX[a].data(), nB * k, 0.0, t.data(), nB * k); mid(false, dA, nB, nB, k, o.Q[q][b].data(), nB, t.data(), Tm.data(), 1.0); }
                if (dB && s.pb.Q_nonzero[q][a]) { t.resize(Yq.size()); mid(false, nA, dB, dB, k, o.EQP[q][b].data(), dB, XV[a].data(), t.data(), 0.0); gm(false, false, nA, dB * k, nA, 1.0, o.Q[q][a].data(), nA, t.data(), dB * k, 1.0, Yq.data(), dB * k); }
            }
            gm(true, false, nA, nB * k, dA, 1.0, o.Vp[a].data(), nA, Tm.data(), nB * k, 1.0, Y.data(), nB * k); if (dB) mid(true, nA, nB, dB, k, o.Vp[b].data(), nB, Yq.data(), Y.data(), 1.0);
            for (int qa = 0; qa < 3; ++qa) if (s.pb.Q_nonzero[qa][a]) { t.resize(Y.size()); gm(false, false, nA, nB * k, nA, 1.0, o.Q[qa][a].data(), nA, X[a].data(), nB * k, 0.0, t.data(), nB * k); mid(false, nA, nB, nB, k, o.Qmix[qa][b].data(), nB, t.data(), Y.data(), 1.0); }
            for (T& v : Y) v = -v; scatter(s.tab2[a], Y.data(), y, k); }
    }
    template <class T> void mv(int i, const OpsT<T>& o, const T* x, T* y, int k) const {
        const Sec& q = secs[i]; std::fill_n(y, (size_t)q.n * k, (T)0);
        if (q.cl == 0) for (int r = 0; r < 4; ++r) rects(s.rc18[r].slices, o.R[r], x, y, k);
        else if (q.cl == 1) mvL2(o, x, y, k);
        else if (q.cl == 2 && q.sec == 0) { for (int e = 0; e < 4; ++e) maps<T>(s.em4[e], o.m4[e], x, y, k); if (l4) for (int e = 0; e < 2; ++e) { std::vector<T> c, w; toPP(e, x, c, k); w.resize(c.size()); int n0 = (int)(c.size() / k); gm(false, false, n0, k, n0, 1.0, o.W0.data(), n0, c.data(), k, 0.0, w.data(), k); fromPP(e, w, y, k); } }
        else if (q.cl == 2) for (int e = 0; e < 2; ++e) { maps<T>(s.em3[e], o.m3[e], x, y, k); maps<T>(s.sm3[e], o.s3[q.sec - 1][e], x, y, k); }
        else { std::vector<T> X, Y; for (int e = 0; e < 2; ++e) for (auto& l : e ? s.slBC : s.slAB) { size_t z = l.tab.size() * k; X.resize(z); Y.resize(z); gather(l.tab, x, X.data(), k); gm(false, false, l.na, l.ne * k, l.na, 1.0, (e ? o.Qm : o.P).at(l.M).data(), l.na, X.data(), l.ne * k, 0.0, Y.data(), l.ne * k); scatter(l.tab, Y.data(), y, k); } }
    }
    // ---- gradients: g += c * d/dx tr(Z^T H(x) Z), Z stored n x k; gt += c * tr(Z^T T Z) with T the coupling part of L1
    static void gram(const std::vector<int>& tab, int na, const double* z, int k, double c, vd& G, double be = 0.0) { vd X(tab.size() * k); int ne = (int)(tab.size() / na) * k; gather(tab, z, X.data(), k); if (be == 0.0) G.assign((size_t)na * na, 0.0); gm(false, true, na, na, ne, c, X.data(), ne, X.data(), ne, 1.0, G.data(), na); }
    template <class Sl> static std::array<vd, 13> rdm(const Sl& slices, const double* z, int k) { std::array<vd, 13> G; for (auto& l : slices) gram(l.tab, l.na, z, k, 1.0, G[l.pc]); return G; }
    static void maprdm(const Solver::EMap& m, int D, const double* z, int k, vd& G) { vd Y; for (size_t q = 0; q < m.tab.size(); ++q) { int na = (int)m.act[q].size(); if (!na || m.env[q].empty()) continue; gram(m.tab[q], na, z, k, 0.5, Y); for (int i = 0; i < na; ++i) for (int j = 0; j < na; ++j) G[(size_t)m.act[q][i] * D + m.act[q][j]] += Y[i * na + j]; } }
    static void addv(vd& g, size_t off, const vd& h, double c) { cblas_daxpy((int)h.size(), c, h.data(), 1, &g[off], 1); }
    void add8(vd& g, size_t off, const Mat256& M, double c) const { vd h(s.r8.n); s.r8.to_x(M, h.data()); addv(g, off, h, c); }
    void add12(vd& g, size_t off, const Op12& M, double c) const { vd h(s.r12.n); s.r12.to_x(M, h.data()); addv(g, off, h, c); }
    void addM(vd& g, const GM& G, double c) const { vd h(s.N, 0.0); s.M_to_x(G, h); size_t n = s.oW - s.oPP; cblas_daxpy((int)n, c, &h[s.oPP], 1, &g[s.oPP], 1); }
    void grad(int i, const double* z, int k, double c, vd& g, const Mat256& Tg, double& gt) const {
        const Sec& q = secs[i];
        if (q.cl == 0) {
            Op12 G6, GW; G6.init(s.pt12); GW.init(s.pt12); Mat256 A = mat256_zero(), B = mat256_zero();
            for (int r = 0; r < 4; ++r) { auto G = rdm(s.rc18[r].slices, z, k); for (int pc = 0; pc <= 12; ++pc) for (size_t j = 0; j < G[pc].size(); ++j) { G6.blk[pc][j] += s.sgn[r] * G[pc][j]; GW.blk[pc][j] -= 0.25 * G[pc][j]; } Solver::pull_embed(G, G6, s.e18[r], r < 2 ? A : B, 1.0); }
            add12(g, s.oO6, G6, c); add12(g, s.oW6, GW, c); add8(g, s.oEv, s.r8.c4avg(A, true), c); add8(g, s.oOd, s.r8.c4avg(B, true), c); add8(g, s.oWP, s.r8.c4avg(A, false), -0.125 * c); add8(g, s.oWB, s.r8.c2avg(B), -0.25 * c);
            double t = 0; for (int a = 0; a < 256; ++a) for (int b = 0; b < 256; ++b) t += (A[a][b] + B[a][b]) * Tg[a][b]; gt += c * t;
        } else if (q.cl == 1) gradL2(z, k, c, g);
        else if (q.cl == 2 && q.sec == 0) {
            GM G; vd V(d4, 0.0); for (int e = 0; e < 4; ++e) maprdm(s.em4[e], d2, z, k, e < 2 ? G.PP : V); auto t = s.conjRR(V, true); for (size_t j = 0; j < d4; ++j) G.PP[j] += t[j]; addM(g, G, c);
            if (l4) { std::map<int, vd> W; int n0 = (int)s.ps.codes.at(0).size(); W[0].assign((size_t)n0 * n0, 0.0); vd cc; for (int e = 0; e < 2; ++e) { toPP(e, z, cc, k); gm(false, true, n0, n0, k, -1.0, cc.data(), k, cc.data(), k, 1.0, W[0].data(), n0); } vd h(s.ps.nW); s.ps.W_to_x(W, h.data(), SW); addv(g, s.oW, h, c); }
        } else if (q.cl == 2) {
            int u = q.sec - 1; GM G; vd V(d4, 0.0), V1(d2, 0.0); maprdm(s.em3[0], d2, z, k, G.PP); maprdm(s.em3[1], d2, z, k, V); maprdm(s.sm3[0], d, z, k, G.PQ[u]); maprdm(s.sm3[1], d, z, k, V1);
            auto t = s.conjRR(V, true); for (size_t j = 0; j < d4; ++j) G.PP[j] += t[j]; auto t1 = s.conj1(s.pb.R90, V1, true); for (int j = 0; j < d2; ++j) G.PQ[u][j] += t1[j]; addM(g, G, c);
        } else {
            std::map<int, vd> A, B, S; vd GU(s.ps.np * s.ps.np, 0.0); for (int e = 0; e < 2; ++e) for (auto& l : e ? s.slBC : s.slAB) gram(l.tab, l.na, z, k, 1.0, (e ? B : A)[l.M]);
            s.gW(A, 1.0 / 3, 0.5 / 3, GU); s.gW(B, 0.5 / 3, 1.0 / 3, GU); for (auto& [t, G] : A) { S[t] = G; for (size_t j = 0; j < G.size(); ++j) S[t][j] = 0.5 * (G[j] + B[t][j]); }
            vd h(s.ps.nW), u(s.ps.nU); s.ps.W_to_x(S, h.data(), SW); s.ps.U_to_x(GU, u.data(), SU); addv(g, s.oW, h, c); addv(g, s.oU, u, c);
        }
    }
    void gradL2(const double* z, int k, double c, vd& g) const {
        Op12 GW; GW.init(s.pt12); Mat256 A = mat256_zero(), Bq = A, C = A; auto G0 = rdm(s.rc16[0].slices, z, k), G1 = rdm(s.rc16[1].slices, z, k);
        for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < G0[pc].size(); ++i) GW.blk[pc][i] = G0[pc][i] + G1[pc][i];
        Solver::pull_embed(G0, GW, s.eB, Bq, 1.0); Solver::pull_embed(G0, GW, s.eMid, C, 1.0); Solver::pull_embed(G1, GW, s.eA, A, 1.0);
        Mat256 P, O; for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) { P[i][j] = 0.25 * (A[i][j] + Bq[i][j]); O[i][j] = A[i][j] + Bq[s.r8.p.r180[i]][s.r8.p.r180[j]]; }
        add12(g, s.oW6, GW, c); add8(g, s.oWP, s.r8.c4avg(P, false), c); add8(g, s.oOR, s.r8.c4avg(O, true), c); add8(g, s.oWB, s.r8.c2avg(C), c);
        GM G; std::array<vd, 3> QP; for (auto& q : QP) q.assign(d2, 0.0); int n0 = s.npp0; vd xp((size_t)n0 * k), t;
        for (int a = 0; a < 9; ++a) { int b = 8 - a, nA = s.nA2[a], nB = s.nB2[a], dA = (int)s.pb.st_idx_pc[a].size(), dB = (int)s.pb.st_idx_pc[b].size(); auto &Va = s.pb.V_pc[a], &Vb = s.pb.V_pc[b];
            vd X((size_t)nA * nB * k), VX((size_t)dA * nB * k), XV((size_t)nA * dB * k), Z((size_t)dA * dB * k); gather(s.tab2[a], z, X.data(), k);
            gm(false, false, dA, nB * k, nA, 1.0, Va.data(), nA, X.data(), nB * k, 0.0, VX.data(), nB * k); mid(false, nA, dB, nB, k, Vb.data(), nB, X.data(), XV.data(), 0.0); mid(false, dA, dB, nB, k, Vb.data(), nB, VX.data(), Z.data(), 0.0);
            for (int i = 0; i < dA * dB; ++i) std::copy_n(&Z[(size_t)i * k], k, &xp[(size_t)s.slot[a][i] * k]);
            for (int q = 0; q < 3; ++q) {
                if (dA && s.pb.Q_nonzero[q][b]) { t.resize(VX.size()); mid(false, dA, nB, nB, k, s.pb.Q_pc[q][b].data(), nB, VX.data(), t.data(), 0.0); vd m(dA * dA); gm(false, true, dA, dA, nB * k, -1.0, t.data(), nB * k, VX.data(), nB * k, 0.0, m.data(), dA); for (int i = 0; i < dA; ++i) for (int j = 0; j < dA; ++j) G.PQ[q][s.pb.st_idx_pc[a][i] * d + s.pb.st_idx_pc[a][j]] += m[i * dA + j]; }
                if (dB && s.pb.Q_nonzero[q][a]) { t.resize(XV.size()); gm(false, false, nA, dB * k, nA, 1.0, s.pb.Q_pc[q][a].data(), nA, XV.data(), dB * k, 0.0, t.data(), dB * k); vd m(dB * dB, 0.0); for (int i = 0; i < nA; ++i) gm(false, true, dB, dB, k, -1.0, &t[(size_t)i * dB * k], k, &XV[(size_t)i * dB * k], k, 1.0, m.data(), dB); for (int i = 0; i < dB; ++i) for (int j = 0; j < dB; ++j) QP[q][s.pb.st_idx_pc[b][i] * d + s.pb.st_idx_pc[b][j]] += m[i * dB + j]; }
            }
            vd QX(X.size()), QY(X.size()); for (int qa = 0; qa < 3; ++qa) if (s.pb.Q_nonzero[qa][a]) { gm(false, false, nA, nB * k, nA, 1.0, s.pb.Q_pc[qa][a].data(), nA, X.data(), nB * k, 0.0, QX.data(), nB * k); for (int qb = 0; qb < 3; ++qb) if (s.pb.Q_nonzero[qb][b]) { mid(false, nA, nB, nB, k, s.pb.Q_pc[qb][b].data(), nB, QX.data(), QY.data(), 0.0); G.QQ[qq(qa, qb)] -= dot(QX, QY); } } }
        vd PP((size_t)n0 * n0); gm(false, true, n0, n0, k, -1.0, xp.data(), k, xp.data(), k, 0.0, PP.data(), n0);
        for (int i = 0; i < n0; ++i) for (int j = 0; j < n0; ++j) G.PP[(size_t)(s.pp0[i].first * d + s.pp0[i].second) * d2 + s.pp0[j].first * d + s.pp0[j].second] = PP[(size_t)i * n0 + j];
        for (int q = 0; q < 3; ++q) { auto r = s.conj1(s.pb.R180, QP[q], true); for (int i = 0; i < d2; ++i) G.PQ[q][i] += r[i]; }
        if (l4) { int n = s.ps.np; vd T(d2 * n), K(n * n); gm(false, false, d2, n, d2, 1.0, G.PP.data(), d2, s.ps.B.data(), n, 0.0, T.data(), n); gm(true, false, n, n, d2, 1.0, s.ps.B.data(), n, T.data(), n, 0.0, K.data(), n);
            double gu = 0; for (int i = 0; i < d2; ++i) gu += G.PP[(size_t)i * d2 + i]; for (int i = 0; i < n; ++i) gu -= K[i * n + i]; for (int q = 0; q < 3; ++q) for (int i = 0; i < d; ++i) gu += G.PQ[q][i * d + i]; for (double w : G.QQ) gu += w;
            vd u(s.ps.nU); s.ps.U_to_x(K, u.data(), SU); addv(g, s.oU, u, c); g[s.oEnd] += c * 2 * SU * gu; g[s.oMid] += c * SU * gu; }
        addM(g, G, c);
    }
    // ---- small sectors, diagonalised completely. Returns 1/2 sum over negative eigenvalues squared; adds the gradient with weight c.
    struct Low { int cl, code; double lam, phi; int nneg; };
    static vd negpart(int n, vd H, double& ph, double& lo, int& nn) { // on return sum_k lambda_k v v^T over negative lambda
        vd w = syev(n, H); lo = w[0]; vd R((size_t)n * n, 0.0); for (int k = 0; k < n && w[k] < 0; ++k) { ph += 0.5 * w[k] * w[k]; ++nn; cblas_dger(CblasRowMajor, n, n, w[k], &H[(size_t)k * n], 1, &H[(size_t)k * n], 1, R.data(), n); } return R; }
    double small(const Solver::Ops& o, double cL3, double cL4, double shift, vd& g, std::vector<Low>& low) const {
        double tot = 0; GM G; std::array<vd, 3> V, H, U; for (auto* a : {&V, &H, &U}) for (auto& q : *a) q.assign(d2, 0.0); int n0 = s.npp0;
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { // two adjacent plaquettes outside: all ordered label pairs
            vd M((size_t)n0 * n0); double sh = 0.5 * o.M.QQ[qq(a, b)] - shift;
            for (int i = 0; i < n0; ++i) for (int j = 0; j < n0; ++j) { auto [a1, b1] = s.pp0[i]; auto [a2, b2] = s.pp0[j]; double v = 0.5 * o.M.PP[(size_t)(a1 * d + b1) * d2 + a2 * d + b2]; if (b1 == b2) v += 0.5 * o.PQV[a][a1 * d + a2]; if (a1 == a2) v += 0.5 * o.PQV[b][b1 * d + b2]; if (i == j) v += sh; M[(size_t)i * n0 + j] = v; }
            Low L{2, 100 + 3 * a + b, 0, 0, 0}; vd R = negpart(n0, M, L.phi, L.lam, L.nneg); low.push_back(L); tot += cL3 * L.phi; if (!L.nneg) continue;
            for (int i = 0; i < n0; ++i) { G.QQ[qq(a, b)] += 0.5 * R[(size_t)i * n0 + i]; for (int j = 0; j < n0; ++j) { auto [a1, b1] = s.pp0[i]; auto [a2, b2] = s.pp0[j]; double w = 0.5 * R[(size_t)i * n0 + j]; G.PP[(size_t)(a1 * d + b1) * d2 + a2 * d + b2] += w; if (b1 == b2) V[a][a1 * d + a2] += w; if (a1 == a2) V[b][b1 * d + b2] += w; } } }
        auto product = [&](vd A, vd B, double e0, Low& L, vd& RA, vd& RB, int n) { // A x 1 + 1 x B + e0
            vd w = syev(n, A), u = syev(n, B); RA.assign((size_t)n * n, 0.0); RB = RA; double tr = 0; L.lam = w[0] + u[0] + e0; vd ca(n, 0.0), cb(n, 0.0); for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { double l = w[i] + u[j] + e0; if (l < 0) { L.phi += 0.5 * l * l; ++L.nneg; ca[i] += l; cb[j] += l; tr += l; } }
            for (int i = 0; i < n; ++i) { if (ca[i]) cblas_dger(CblasRowMajor, n, n, ca[i], &A[(size_t)i * n], 1, &A[(size_t)i * n], 1, RA.data(), n); if (cb[i]) cblas_dger(CblasRowMajor, n, n, cb[i], &B[(size_t)i * n], 1, &B[(size_t)i * n], 1, RB.data(), n); } return tr; };
        for (int a = 0; a < 3; ++a) for (int b = a; b < 3; ++b) { // two diagonal plaquettes outside
            vd A(d2), B(d2), RA, RB; for (int i = 0; i < d2; ++i) { A[i] = 0.5 * (o.M.PQ[a][i] + o.PQV[b][i]); B[i] = 0.5 * (o.QPH[b][i] + o.QPV[a][i]); }
            Low L{2, 200 + 3 * a + b, 0, 0, 0}; product(A, B, -shift, L, RA, RB, d); low.push_back(L); tot += cL3 * L.phi; if (L.nneg) for (int i = 0; i < d2; ++i) { G.PQ[a][i] += 0.5 * RA[i]; V[b][i] += 0.5 * RA[i]; H[b][i] += 0.5 * RB[i]; U[a][i] += 0.5 * RB[i]; } }
        for (int q = 0; q < 27; ++q) { int a = q / 9, b = q / 3 % 3, c = q % 3; vd A(d2); for (int i = 0; i < d2; ++i) A[i] = 0.5 * (o.M.PQ[a][i] + o.PQV[b][i]) + (i % (d + 1) == 0 ? 0.5 * (o.M.QQ[qq(b, c)] + o.M.QQ[qq(a, c)]) - shift : 0.0);
            Low L{2, 300 + q, 0, 0, 0}; vd R = negpart(d, A, L.phi, L.lam, L.nneg); low.push_back(L); tot += cL3 * L.phi; if (!L.nneg) continue; double tr = 0; for (int i = 0; i < d2; ++i) { G.PQ[a][i] += 0.5 * R[i]; V[b][i] += 0.5 * R[i]; if (i % (d + 1) == 0) tr += R[i]; } G.QQ[qq(b, c)] += 0.5 * tr; G.QQ[qq(a, c)] += 0.5 * tr; }
        for (int q = 0; q < 81; ++q) { int a = q / 27, b = q / 9 % 3, c = q / 3 % 3, e = q % 3; double l = 0.5 * (o.M.QQ[qq(a, b)] + o.M.QQ[qq(c, e)] + o.M.QQ[qq(a, c)] + o.M.QQ[qq(b, e)]) - shift; low.push_back({2, 400 + q, l, l < 0 ? 0.5 * l * l : 0, l < 0}); if (l < 0) { tot += cL3 * 0.5 * l * l; for (int z : {qq(a, b), qq(c, e), qq(a, c), qq(b, e)}) G.QQ[z] += 0.5 * l; } }
        for (int q = 0; q < 3; ++q) { auto t1 = s.conj1(s.pb.R180, H[q], true), t2 = s.conj1(s.pb.R180, s.conj1(s.pb.R90, U[q], true), true), t3 = s.conj1(s.pb.R90, V[q], true); for (int i = 0; i < d2; ++i) G.PQ[q][i] += t1[i] + t2[i] + t3[i]; }
        addM(g, G, cL3); if (!l4) return tot;
        const PairSpace& ps = s.ps; int np = ps.np; vd GU((size_t)np * np, 0.0); vd gw(ps.nW, 0.0);
        for (auto& b : ps.wb) { // A, B in P and C out; one copy of each multiplet
            int n = (int)ps.codes.at(b.S).size(); const double* Ub = b.U[2 * b.S].data(); vd M((size_t)n * n, 0.0), T((size_t)b.m * n), K((size_t)b.m * b.m);
            for (int i = 0; i < n; ++i) { auto [a, c] = ps.codes.at(b.S)[i]; for (int l = 0; l < np; ++l) { if (ps.M[l] == ps.M[a]) M[(size_t)i * n + ps.pos.at(b.S)[l * np + c]] += o.UP[a * np + l] / 3; if (ps.M[l] == ps.M[c]) M[(size_t)i * n + ps.pos.at(b.S)[a * np + l]] += o.UP[c * np + l] / 3; } }
            gm(false, false, b.m, n, n, 1.0, Ub, n, M.data(), n, 0.0, T.data(), n); gm(false, true, b.m, b.m, n, 1.0, T.data(), n, Ub, n, 0.0, K.data(), b.m);
            for (int i = 0; i < b.m; ++i) for (int j = 0; j < b.m; ++j) K[(size_t)i * b.m + j] += 0.5 * SW / std::sqrt(2 * b.S + 1) * o.xw[b.off + (size_t)i * b.m + j] + (i == j ? o.uend - shift : 0.0);
            Low L{3, 1000 + 10 * b.S + (b.par > 0), 0, 0, 0}; vd R = negpart(b.m, K, L.phi, L.lam, L.nneg); low.push_back(L); tot += cL4 * L.phi; if (!L.nneg) continue;
            for (int i = 0; i < b.m; ++i) { g[s.oEnd] += cL4 * SU * R[(size_t)i * b.m + i]; for (int j = 0; j < b.m; ++j) if (!(b.S == 0 && b.par == 1 && (i == 0 || j == 0))) gw[b.off + (size_t)i * b.m + j] += 0.5 * SW / std::sqrt(2 * b.S + 1) * R[(size_t)i * b.m + j]; }
            vd T2((size_t)b.m * n); std::map<int, vd> D; D[b.S].assign((size_t)n * n, 0.0); gm(false, false, b.m, n, b.m, 1.0, R.data(), b.m, Ub, n, 0.0, T2.data(), n); gm(true, false, n, n, b.m, 1.0, Ub, n, T2.data(), n, 0.0, D[b.S].data(), n); s.gW(D, 1.0 / 3, 1.0 / 3, GU);
        }
        addv(g, s.oW, gw, cL4);
        vd A(o.UP), RA, RB; for (double& v : A) v /= 3; Low L{3, 2, 0, 0, 0}; double tr = product(A, A, o.umid - shift, L, RA, RB, np); low.push_back(L); tot += cL4 * L.phi; g[s.oMid] += cL4 * SU * tr; for (size_t i = 0; i < GU.size(); ++i) GU[i] += (RA[i] + RB[i]) / 3;
        for (int k = 3; k < 5; ++k) { vd B(A); double e0 = (k == 3 ? o.umid + o.uend : 2 * o.uend) - shift; for (int i = 0; i < np; ++i) B[i * np + i] += e0; Low L{3, k, 0, 0, 0}; vd R = negpart(np, B, L.phi, L.lam, L.nneg); low.push_back(L); tot += cL4 * L.phi; double t = 0; for (int i = 0; i < np; ++i) t += R[i * np + i]; for (size_t i = 0; i < GU.size(); ++i) GU[i] += R[i] / 3; g[s.oEnd] += cL4 * SU * t * (k == 3 ? 1 : 2); if (k == 3) g[s.oMid] += cL4 * SU * t; }
        { double l = 2 * o.uend + o.umid - shift; low.push_back({3, 5, l, l < 0 ? 0.5 * l * l : 0, l < 0}); if (l < 0) { tot += cL4 * 0.5 * l * l; g[s.oEnd] += cL4 * 2 * SU * l; g[s.oMid] += cL4 * SU * l; } }
        vd u(ps.nU); ps.U_to_x(GU, u.data(), SU); addv(g, s.oU, u, cL4);
        return tot;
    }
};
