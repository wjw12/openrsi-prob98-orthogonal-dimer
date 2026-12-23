// Fast gradients of <u| H_c(x) |v>: every operator block enters as Y_u Y_v^T with Y = (spin-adapted basis) x (vector reshaped to block x rest).
#pragma once
#include "solver.hpp"
using vf = std::vector<float>;
struct Ent { int seg; size_t off; int m, n; double c; vf Y; };           // contributes c Y_u Y_v^T to raw segment seg at offset off
struct Feat { std::vector<Ent> e; vd dense; };                           // dense: vector itself, used by the small sectors
enum { RP, RQ, RA, RB, RM, RPP, RPQ, RQQ, RW, RU, Rout, NSEG };          // rect sums (two), three 8-spin operators, pair, one-plaquette, scalars, W, U_P, 1 - Pi

struct Feats {
    const Solver& s; size_t NP = 0; std::array<size_t, NSEG> sz{};
    struct Tri { size_t full, pk; int m; }; std::vector<Tri> tri; size_t pQQ, pEnd;
    std::array<vd, 5> R8, C2; vd h0; // 90-degree rotation of a plaquette and 180-degree rotation of a pair in the spin-adapted bases
    std::array<std::vector<vd>, 5> U2, U2V; std::array<std::vector<vd>, 3> U1, U1V, U1H;
    struct SqTab { std::array<int, 9> n{}, ne{}; std::array<std::vector<int>, 9> tab; }; std::array<SqTab, 4> sq18; std::array<SqTab, 3> sq16;
    std::array<std::array<int, 9>, 5> pc8{}; // popcount of row (S,k)
    struct UT { int blk, cols; std::vector<std::array<int, 3>> t; }; std::vector<UT> ut; // L4: (row, column, index) for U_P blocks
    explicit Feats(const Solver& S) : s(S) {
        auto T = [&](size_t off, int m) { tri.push_back({off, NP, m}); NP += (size_t)m * (m + 1) / 2; };
        for (size_t o : {s.oEv, s.oOd, s.oWP, s.oWB, s.oOR}) for (int q = 0; q < 5; ++q) T(o + s.r8.off[q], s.r8.p.mults[q]);
        for (size_t o : {s.oO6, s.oW6}) for (int q = 0; q < 7; ++q) T(o + s.r12.off[q], s.r12.p.mults[q]);
        for (int q = 0; q < 5; ++q) if (s.p2.mults[q]) T(s.oPP + s.r2.off[q], s.p2.mults[q]);
        for (int k = 0; k < 3; ++k) for (int q = 0; q < 3; ++q) T(s.oPQ + k * s.r1.n + s.r1.off[q], s.p1.mults[q]);
        for (auto& b : s.ps.wb) T(s.oW + b.off, b.m);
        for (auto& b : s.ps.ub) T(s.oU + b.off, (int)b.idx.size());
        pQQ = NP; NP += 6; pEnd = NP; NP += 2;
        sz = {s.r12.n, s.r12.n, s.r8.n, s.r8.n, s.r8.n, s.r2.n, 3 * s.r1.n, 6, s.ps.nW, s.ps.nU, 1};
        for (int S0 = 0; S0 < 5; ++S0) { int m = s.r8.p.mults[S0]; R8[S0].assign(m * m, 0.0); const double* U = &s.r8.p.U[s.r8.p.offsets[S0] * 256]; for (int a = 0; a < m; ++a) for (int b = 0; b < m; ++b) for (int x = 0; x < 256; ++x) R8[S0][a * m + b] += U[a * 256 + s.r8.p.r90[x]] * U[b * 256 + x];
            for (int k = 0; k <= 2 * S0; ++k) { const double* r = U + (size_t)k * m * 256; int p = 0; double w = 0; for (int x = 0; x < 256; ++x) if (std::abs(r[x]) > w) { w = std::abs(r[x]); p = __builtin_popcount(x); } pc8[S0][k] = p; } }
        h0.resize(s.r8.n); s.r8.to_x(s.H0, h0.data());
        auto mul = [&](const vd& U, int m, int D, const vd& R, bool t) { vd o(m * D); gemm(0, t, m, D, D, 1.0, U.data(), D, R.data(), D, 0.0, o.data(), D); return o; };
        for (int S0 = 0; S0 < 5; ++S0) { int m = s.p2.mults[S0]; for (auto& u : s.p2.U[S0]) { U2[S0].push_back(u); U2V[S0].push_back(mul(u, m, d2, s.RR, true)); } if (!m) continue;
            vd t = mul(s.p2.U[S0][0], m, d2, s.p2.SwapR180, false); C2[S0].resize(m * m); gemm(0, 1, m, m, d2, 1.0, t.data(), d2, s.p2.U[S0][0].data(), d2, 0.0, C2[S0].data(), m); }
        for (int S0 = 0; S0 < 3; ++S0) for (auto& u : s.p1.U[S0]) { U1[S0].push_back(u); U1V[S0].push_back(mul(u, s.p1.mults[S0], d, s.pb.R90, true)); U1H[S0].push_back(mul(u, s.p1.mults[S0], d, s.pb.R180, true)); }
        auto tab = [&](const std::array<std::pair<int, int>, 4>& q, const Sz0Space& sp) { SquareEmbed E; E.init(q); SqTab t; int nb = sp.n_spins; std::map<uint32_t, int> env; std::vector<int> en; for (int k = 0; k <= 8; ++k) t.n[k] = (int)s.pt8.states_by_pc[k].size();
            std::array<std::vector<uint32_t>, 9> ev; for (uint32_t b = 0; b < (1u << nb); ++b) if ((b & ~E.mask_clear) == 0) { int k = nb / 2 - __builtin_popcount(b); if (k >= 0 && k <= 8) ev[k].push_back(b); }
            for (int k = 0; k <= 8; ++k) { t.ne[k] = (int)ev[k].size(); for (int p : s.pt8.states_by_pc[k]) for (uint32_t b : ev[k]) t.tab[k].push_back(sp.state_to_idx[b | E.scatter[p]]); } return t; };
        sq18 = {tab({{{0,0},{1,0},{2,0},{3,0}}}, s.sp18), tab({{{0,1},{4,1},{5,1},{6,1}}}, s.sp18), tab({{{0,0},{1,1},{8,0},{6,1}}}, s.sp18), tab({{{0,1},{4,0},{7,1},{3,0}}}, s.sp18)};
        sq16 = {tab({{{0,0},{1,0},{2,0},{3,0}}}, s.sp16), tab({{{4,0},{5,0},{6,0},{7,0}}}, s.sp16), tab({{{4,1},{1,0},{2,1},{7,0}}}, s.sp16)};
        int n = s.ps.np; std::vector<std::array<int, 3>> cf; for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) for (int c = 0; c < n; ++c) if (s.ps.M[a] + s.ps.M[b] + s.ps.M[c] == 0) cf.push_back({a, b, c});
        std::vector<int> ub(n), row(n); for (size_t k = 0; k < s.ps.ub.size(); ++k) for (size_t i = 0; i < s.ps.ub[k].idx.size(); ++i) for (int q : s.ps.ub[k].idx[i]) { ub[q] = (int)k; row[q] = (int)i; }
        for (size_t k = 0; k < s.ps.ub.size(); ++k) { UT u; u.blk = (int)k; std::map<std::array<int, 4>, int> col; for (size_t t = 0; t < cf.size(); ++t) for (int X = 0; X < 3; ++X) { int q = cf[t][X]; if (ub[q] != (int)k) continue; std::array<int, 4> key{X, s.ps.M[q], cf[t][(X + 1) % 3], cf[t][(X + 2) % 3]}; auto it = col.emplace(key, (int)col.size()).first; u.t.push_back({row[q], it->second, (int)t}); } u.cols = (int)col.size(); ut.push_back(std::move(u)); }
    }
    static void push(Feat& f, int seg, size_t off, int m, int n, double c, const vd& Y) { f.e.push_back({seg, off, m, n, c, vf(Y.begin(), Y.end())}); }
    template <class Rc> void rects(Feat& f, int seg, const std::vector<const Rc*>& rc, const vd& v) const { // concatenated over the listed rectangles
        for (int S = 0; S < 7; ++S) { int m = s.r12.p.mults[S], cols = 0; for (auto* r : rc) for (auto& l : r->slices) if (std::abs(l.pc - 6) <= S) cols += l.ne; if (!cols) continue; vd Y((size_t)m * cols), X; int c0 = 0;
            for (auto* r : rc) for (auto& l : r->slices) { int M = l.pc - 6; if (std::abs(M) > S) continue; X.resize(l.na * l.ne); for (size_t i = 0; i < X.size(); ++i) X[i] = v[l.tab[i]]; gemm(0, 0, m, l.ne, l.na, 1.0, s.r12.p.U[S][M + S].data(), l.na, X.data(), l.ne, 0.0, &Y[c0], cols); c0 += l.ne; }
            push(f, seg, s.r12.off[S], m, cols, 1.0 / std::sqrt(2 * S + 1), Y); }
    }
    void squares(Feat& f, int seg, const std::vector<const SqTab*>& tb, const vd& v) const {
        for (int S = 0; S < 5; ++S) { int m = s.r8.p.mults[S], cols = 0; for (auto* t : tb) for (int k = 0; k <= 2 * S; ++k) cols += t->ne[pc8[S][k]]; vd Y((size_t)m * cols), X, U; int c0 = 0;
            for (auto* t : tb) for (int k = 0; k <= 2 * S; ++k) { int p = pc8[S][k], na = t->n[p], ne = t->ne[p]; if (!ne) continue; auto& st = s.pt8.states_by_pc[p]; U.resize(m * na); for (int a = 0; a < m; ++a) for (int j = 0; j < na; ++j) U[a * na + j] = s.r8.p.U[(size_t)(s.r8.p.offsets[S] + k * m + a) * 256 + st[j]]; X.resize(na * ne); for (size_t i = 0; i < X.size(); ++i) X[i] = v[t->tab[p][i]]; gemm(0, 0, m, ne, na, 1.0, U.data(), na, X.data(), ne, 0.0, &Y[c0], cols); c0 += ne; }
            push(f, seg, s.r8.off[S], m, cols, 1.0 / std::sqrt(2 * S + 1), Y); }
    }
    template <int NS> void maps(Feat& f, int seg, size_t off0, const std::array<size_t, NS>& off, const std::array<int, NS>& mu, const std::vector<std::pair<const Solver::EMap*, const std::array<std::vector<vd>, NS>*>>& L, int D, double c, const vd& v) const {
        for (int S = 0; S < NS; ++S) { int m = mu[S]; if (!m) continue; int cols = 0; auto sec = [&](const Solver::EMap* e, int M) { return M + ((int)e->act.size() - 1) / 2; };
            for (auto& [e, U] : L) for (int M = -S; M <= S; ++M) { int q = sec(e, M); if (q >= 0 && q < (int)e->act.size() && e->act[q].size()) cols += (int)e->env[q].size(); } if (!cols) continue; vd Y((size_t)m * cols), X, Z; int c0 = 0;
            for (auto& [e, U] : L) for (int M = -S; M <= S; ++M) { int q = sec(e, M); if (q < 0 || q >= (int)e->act.size() || e->act[q].empty() || e->env[q].empty()) continue; int na = (int)e->act[q].size(), ne = (int)e->env[q].size(); Z.resize(m * na); for (int a = 0; a < m; ++a) for (int j = 0; j < na; ++j) Z[a * na + j] = (*U)[S][M + S][a * D + e->act[q][j]]; X.resize(na * ne); for (size_t i = 0; i < X.size(); ++i) X[i] = v[e->tab[q][i]]; gemm(0, 0, m, ne, na, 1.0, Z.data(), na, X.data(), ne, 0.0, &Y[c0], cols); c0 += ne; }
            push(f, seg, off0 + off[S], m, cols, c / std::sqrt(2 * S + 1), Y); }
    }
    Feat make(int cl, int sec, const vd& v) const {
        Feat f; f.dense = v; auto& ps = s.ps;
        if (cl == 0) { rects<Rect6Map18>(f, RP, {&s.rc18[0], &s.rc18[1]}, v); rects<Rect6Map18>(f, RQ, {&s.rc18[2], &s.rc18[3]}, v); squares(f, RA, {&sq18[0], &sq18[1]}, v); squares(f, RB, {&sq18[2], &sq18[3]}, v); }
        else if (cl == 1) {
            rects<Rect6Map16>(f, RP, {&s.rc16[0], &s.rc16[1]}, v); squares(f, RA, {&sq16[0]}, v); squares(f, RB, {&sq16[1]}, v); squares(f, RM, {&sq16[2]}, v);
            vd xp(s.npp0); std::array<std::array<vd, 3>, 3> Yq; auto& pb = s.pb; std::array<std::array<int, 3>, 3> cols{};
            for (int S = 0; S < 3; ++S) for (int q = 0; q < 3; ++q) for (int M = -S; M <= S; ++M) if (pb.Q_nonzero[q][4 - M]) cols[S][q] += 2 * s.nB2[4 + M];
            std::array<std::array<int, 3>, 3> c0{}; for (int S = 0; S < 3; ++S) for (int q = 0; q < 3; ++q) Yq[S][q].assign((size_t)s.p1.mults[S] * cols[S][q], 0.0);
            for (int a = 0; a <= 8; ++a) { int b = 8 - a, nA = s.nA2[a], nB = s.nB2[a], dA = (int)pb.st_idx_pc[a].size(), dB = (int)pb.st_idx_pc[b].size(), M = a - 4; vd X(nA * nB), Xt(nA * nB), VX(dA * nB), XV(nA * dB), Z(dA * dB); for (int i = 0; i < nA * nB; ++i) X[i] = v[s.tab2[a][i]];
                gemm(0, 0, dA, nB, nA, 1.0, pb.V_pc[a].data(), nA, X.data(), nB, 0.0, VX.data(), nB); gemm(0, 1, nA, dB, nB, 1.0, X.data(), nB, pb.V_pc[b].data(), nB, 0.0, XV.data(), dB); gemm(0, 1, dA, dB, nB, 1.0, VX.data(), nB, pb.V_pc[b].data(), nB, 0.0, Z.data(), dB); for (int i = 0; i < dA * dB; ++i) xp[s.slot[a][i]] = Z[i];
                for (int q = 0; q < 3; ++q) {
                    if (dA && pb.Q_nonzero[q][b]) { vd t(dA * nB); gemm(0, 0, dA, nB, nB, 1.0, VX.data(), nB, pb.Q_pc[q][b].data(), nB, 0.0, t.data(), nB); for (int S = std::abs(M); S < 3; ++S) { int m = s.p1.mults[S]; vd u(m * dA); for (int i = 0; i < m; ++i) for (int j = 0; j < dA; ++j) u[i * dA + j] = U1[S][M + S][i * d + pb.st_idx_pc[a][j]]; gemm(0, 0, m, nB, dA, 1.0, u.data(), dA, t.data(), nB, 0.0, &Yq[S][q][c0[S][q]], cols[S][q]); c0[S][q] += nB; } }
                    if (dB && pb.Q_nonzero[q][a]) { vd t(nA * dB); gemm(0, 0, nA, dB, nA, 1.0, pb.Q_pc[q][a].data(), nA, XV.data(), dB, 0.0, t.data(), dB); int Mb = -M; for (int S = std::abs(Mb); S < 3; ++S) { int m = s.p1.mults[S]; vd u(m * dB); for (int i = 0; i < m; ++i) for (int j = 0; j < dB; ++j) u[i * dB + j] = U1H[S][Mb + S][i * d + pb.st_idx_pc[b][j]]; gemm(0, 1, m, nA, dB, 1.0, u.data(), dB, t.data(), dB, 0.0, &Yq[S][q][c0[S][q]], cols[S][q]); c0[S][q] += nA; } }
                }
                for (int qa = 0; qa < 3; ++qa) if (pb.Q_nonzero[qa][a]) { vd QX(nA * nB); gemm(0, 0, nA, nB, nA, 1.0, pb.Q_pc[qa][a].data(), nA, X.data(), nB, 0.0, QX.data(), nB); for (int qb = 0; qb < 3; ++qb) if (pb.Q_nonzero[qb][b]) { vd t(nA * nB); gemm(0, 0, nA, nB, nB, 1.0, QX.data(), nB, pb.Q_pc[qb][b].data(), nB, 0.0, t.data(), nB); push(f, RQQ, qq(qa, qb), 1, nA * nB, -1.0, t); } }
            }
            for (int S = 0; S < 3; ++S) for (int q = 0; q < 3; ++q) { assert(c0[S][q] == cols[S][q]); if (cols[S][q]) push(f, RPQ, q * s.r1.n + s.r1.off[S], s.p1.mults[S], cols[S][q], -1.0 / std::sqrt(2 * S + 1), Yq[S][q]); }
            for (int S = 0; S < 5; ++S) { int m = s.p2.mults[S]; if (!m) continue; vd y(m, 0.0); for (int i = 0; i < m; ++i) for (int j = 0; j < s.npp0; ++j) y[i] += U2[S][S][i * d2 + s.pp0[j].first * d + s.pp0[j].second] * xp[j]; push(f, RPP, s.r2.off[S], m, 1, -1.0 / std::sqrt(2 * S + 1), y); }
            vd b(ps.np, 0.0); for (int i = 0; i < ps.np; ++i) for (int j = 0; j < s.npp0; ++j) b[i] += ps.B[(size_t)(s.pp0[j].first * d + s.pp0[j].second) * ps.np + i] * xp[j];
            for (auto& u : ps.ub) { vd y; for (auto& id : u.idx) y.push_back(b[id[u.S]]); push(f, RU, u.off, (int)y.size(), 1, -SU / std::sqrt(2 * u.S + 1), y); }
            push(f, Rout, 0, 1, (int)v.size(), -1.0, v); push(f, Rout, 0, 1, ps.np, 1.0, b);
        }
        else if (cl == 2 && sec == 0) {
            maps<5>(f, RPP, 0, s.r2.off, s.p2.mults, {{&s.em4[0], &U2}, {&s.em4[1], &U2}, {&s.em4[2], &U2V}, {&s.em4[3], &U2V}}, d2, 0.5, v);
            vd c0, c1; s.toPP(s.em4[0], ps.B, v, c0); s.toPP(s.em4[3], s.BR, v, c1); int n0 = (int)c0.size();
            for (auto& b : ps.wb) { vd y(2 * b.m); for (int i = 0; i < b.m; ++i) { y[2 * i] = cblas_ddot(n0, &b.U[b.S][(size_t)i * n0], 1, c0.data(), 1); y[2 * i + 1] = cblas_ddot(n0, &b.U[b.S][(size_t)i * n0], 1, c1.data(), 1); } push(f, RW, b.off, b.m, 2, -SW / std::sqrt(2 * b.S + 1), y); }
        }
        else if (cl == 2 && sec < 4) { maps<5>(f, RPP, 0, s.r2.off, s.p2.mults, {{&s.em3[0], &U2}, {&s.em3[1], &U2V}}, d2, 0.5, v); maps<3>(f, RPQ, (sec - 1) * s.r1.n, s.r1.off, s.p1.mults, {{&s.sm3[0], &U1}, {&s.sm3[1], &U1V}}, d, 0.5, v); }
        else if (cl == 3 && sec == 0) {
            for (auto& b : ps.wb) { int cols = 0; for (auto& l : s.slAB) if (std::abs(l.M) <= b.S) cols += 2 * l.ne; vd Y((size_t)b.m * cols), X; int c0 = 0; for (int k = 0; k < 2; ++k) for (auto& l : k ? s.slBC : s.slAB) if (std::abs(l.M) <= b.S) { X.resize((size_t)l.na * l.ne); for (size_t i = 0; i < X.size(); ++i) X[i] = v[l.tab[i]]; gemm(0, 0, b.m, l.ne, l.na, 1.0, b.U[l.M + b.S].data(), l.na, X.data(), l.ne, 0.0, &Y[c0], cols); c0 += l.ne; } push(f, RW, b.off, b.m, cols, 0.5 * SW / std::sqrt(2 * b.S + 1), Y); }
            for (auto& u : ut) { auto& b = ps.ub[u.blk]; vd Y(b.idx.size() * u.cols, 0.0); for (auto& t : u.t) Y[(size_t)t[0] * u.cols + t[1]] = v[t[2]]; push(f, RU, b.off, (int)b.idx.size(), u.cols, SU / 3 / std::sqrt(2 * b.S + 1), Y); }
        }
        return f;
    }
    // g (packed, single precision) = gradient of sym <u|H|v>; returns the x-independent part.
    double pair(int cl, int sec, const Feat& a, const Feat& b, float* g) const {
        std::fill(g, g + NP, 0.f); vd x(s.N, 0.0); double c = 0;
        if (a.e.empty()) { // small sectors: polarization
            auto G = [&](const vd& v) { return s.grad(Ritz{cl, sec, 0.0, v}); };
            if (&a == &b) x = G(a.dense); else { vd p(a.dense), m(a.dense); size_t n = p.size() - (cl == 3 && sec == 1 ? 1 : 0); for (size_t i = 0; i < n; ++i) { p[i] = 0.5 * (a.dense[i] + b.dense[i]); m[i] = 0.5 * (a.dense[i] - b.dense[i]); }
                vd y = G(p), z = G(m); for (size_t i = 0; i < x.size(); ++i) x[i] = y[i] - z[i]; if (cl == 3) x[s.oEnd] = x[s.oMid] = 0; }
        } else {
            std::array<vd, NSEG> R; vf T;
            for (size_t k = 0; k < a.e.size(); ++k) { auto &p = a.e[k], &q = b.e[k]; auto& r = R[p.seg]; if (r.empty()) r.assign(sz[p.seg], 0.0); T.resize((size_t)p.m * p.m); cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, p.m, p.m, p.n, (float)p.c, p.Y.data(), p.n, q.Y.data(), p.n, 0.f, T.data(), p.m); double* o = &r[p.off]; for (int i = 0; i < p.m; ++i) for (int j = 0; j < p.m; ++j) o[(size_t)i * p.m + j] += 0.5 * (T[(size_t)i * p.m + j] + T[(size_t)j * p.m + i]); }
            auto rot = [&](const double* M, int S, const vd& Rm, int m) { (void)S; vd t(m * m), o(m * m); gemm(0, 0, m, m, m, 1.0, Rm.data(), m, M, m, 0.0, t.data(), m); gemm(0, 1, m, m, m, 1.0, t.data(), m, Rm.data(), m, 0.0, o.data(), m); return o; };
            auto put8 = [&](const vd& G, size_t o, double f, int kind, bool r180first = false) { for (int S = 0; S < 5; ++S) { int m = s.r8.p.mults[S]; vd A(&G[s.r8.off[S]], &G[s.r8.off[S]] + m * m); if (r180first) A = rot(rot(A.data(), S, R8[S], m).data(), S, R8[S], m); vd r1 = rot(A.data(), S, R8[S], m), r2 = rot(r1.data(), S, R8[S], m), r3 = rot(r2.data(), S, R8[S], m); for (int i = 0; i < m * m; ++i) { double av = 0.25 * (A[i] + r1[i] + r2[i] + r3[i]); x[o + s.r8.off[S] + i] += f * (kind == 0 ? A[i] - av : kind == 1 ? av : 0.5 * (A[i] + r2[i])); } } };
            if (cl == 0) { for (size_t i = 0; i < s.r12.n; ++i) { x[s.oO6 + i] = R[RP][i] - R[RQ][i]; x[s.oW6 + i] = -0.25 * (R[RP][i] + R[RQ][i]); } put8(R[RA], s.oEv, 1, 0); put8(R[RB], s.oOd, 1, 0); put8(R[RA], s.oWP, -0.125, 1); put8(R[RB], s.oWB, -0.25, 2); c = dot(h0, R[RA]) + dot(h0, R[RB]); }
            if (cl == 1) { std::copy(R[RP].begin(), R[RP].end(), &x[s.oW6]); vd t(R[RA]); for (size_t i = 0; i < t.size(); ++i) t[i] += R[RB][i]; put8(t, s.oWP, 0.25, 1); put8(R[RA], s.oOR, 1, 0); put8(R[RB], s.oOR, 1, 0, true); put8(R[RM], s.oWB, 1, 2); }
            if (!R[RPP].empty()) for (int S = 0; S < 5; ++S) { int m = s.p2.mults[S]; if (!m) continue; const double* M = &R[RPP][s.r2.off[S]]; vd r = rot(M, S, C2[S], m); for (int i = 0; i < m * m; ++i) x[s.oPP + s.r2.off[S] + i] = 0.5 * (M[i] + r[i]); }
            if (!R[RPQ].empty()) std::copy(R[RPQ].begin(), R[RPQ].end(), &x[s.oPQ]);
            if (!R[RQQ].empty()) std::copy(R[RQQ].begin(), R[RQQ].end(), &x[s.oQQ]);
            if (!R[RW].empty()) std::copy(R[RW].begin(), R[RW].end(), &x[s.oW]);
            if (!R[RU].empty()) std::copy(R[RU].begin(), R[RU].end(), &x[s.oU]);
            if (!R[Rout].empty()) { x[s.oEnd] = 2 * SU * R[Rout][0]; x[s.oMid] = SU * R[Rout][0]; }
            for (size_t o : {s.oEv, s.oOd, s.oWP, s.oWB, s.oOR}) kill(x, o, s.r8.p.mults[0]);
            kill(x, s.oO6, s.r12.p.mults[0]); kill(x, s.oW6, s.r12.p.mults[0]); kill(x, s.oPP, s.p2.mults[0]); kill(x, s.oW, s.ps.wb[0].m); kill(x, s.oU, (int)s.ps.ub[0].idx.size());
        }
        pack(x, g); return c;
    }
    static void kill(vd& x, size_t o, int m) { for (int i = 0; i < m; ++i) x[o + i] = x[o + (size_t)i * m] = 0; }
    void pack(const vd& x, float* g) const { const double r2 = std::sqrt(2.0); for (auto& t : tri) { float* q = g + t.pk; for (int i = 0; i < t.m; ++i) { *q++ = (float)x[t.full + (size_t)i * t.m + i]; for (int j = i + 1; j < t.m; ++j) *q++ = (float)(r2 * 0.5 * (x[t.full + (size_t)i * t.m + j] + x[t.full + (size_t)j * t.m + i])); } } for (int i = 0; i < 6; ++i) g[pQQ + i] = (float)x[s.oQQ + i]; g[pEnd] = (float)x[s.oEnd]; g[pEnd + 1] = (float)x[s.oMid]; }
    vd packd(const vd& x) const { vd g(NP); const double r2 = std::sqrt(2.0); for (auto& t : tri) { double* q = &g[t.pk]; for (int i = 0; i < t.m; ++i) { *q++ = x[t.full + (size_t)i * t.m + i]; for (int j = i + 1; j < t.m; ++j) *q++ = r2 * 0.5 * (x[t.full + (size_t)i * t.m + j] + x[t.full + (size_t)j * t.m + i]); } } for (int i = 0; i < 6; ++i) g[pQQ + i] = x[s.oQQ + i]; g[pEnd] = x[s.oEnd]; g[pEnd + 1] = x[s.oMid]; return g; }
    vd unpack(const vd& g) const { vd x(s.N, 0.0); const double r2 = std::sqrt(0.5); for (auto& t : tri) { const double* q = &g[t.pk]; for (int i = 0; i < t.m; ++i) { x[t.full + (size_t)i * t.m + i] = *q++; for (int j = i + 1; j < t.m; ++j) { double v = r2 * *q++; x[t.full + (size_t)i * t.m + j] = x[t.full + (size_t)j * t.m + i] = v; } } } for (int i = 0; i < 6; ++i) x[s.oQQ + i] = g[pQQ + i]; x[s.oEnd] = g[pEnd]; x[s.oMid] = g[pEnd + 1]; return x; }
};
