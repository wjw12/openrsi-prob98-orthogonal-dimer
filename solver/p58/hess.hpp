// Products with the generalised Hessian of phi at the point of the last evaluation. The eigenvectors stay fixed; the operators of the engine are overwritten by those of the direction.
#pragma once
#include "problem.hpp"
struct Hess {
    Problem& p; double thmin = 0; std::vector<double> teff; double secs = 0, tset = 0, tapp = 0, tmid = 0, tgrad = 0, tcol = 0; int count = 0; // teff: energy that stands for all states without a computed vector
    struct Chunk { int sec, a, m; Vf X, Y, V; }; std::vector<Chunk> ch; std::vector<Vf> XA; std::vector<Vi> of;
    Hess(Problem& q) : p(q), teff(q.ns, 1.0) {}
    void prepare(int width = 12) {
        ch.clear(); of.assign(p.ns, {}); XA.assign(p.ns, {});
        for (int i = 0; i < p.ns; ++i) { const auto& e = p.st[i]; int m = e.nneg, n = p.E.sec[i].n; if (!m) continue; XA[i].assign(e.X.begin(), e.X.end()); int nc = (m + width - 1) / width; for (int c = 0; c < nc; ++c) { int a = m * c / nc, b = m * (c + 1) / nc; of[i].push_back((int)ch.size()); ch.push_back({i, a, b - a, Vf((size_t)n * (b - a)), {}, {}}); Vf& X = ch.back().X; for (int r = 0; r < n; ++r) std::copy_n(&XA[i][(size_t)r * e.k + a], b - a, &X[(size_t)r * (b - a)]); } }
        std::vector<Chunk> s; Vi o(ch.size()), inv(ch.size()); std::iota(o.begin(), o.end(), 0); std::sort(o.begin(), o.end(), [&](int a, int b) { return ch[a].X.size() > ch[b].X.size(); }); for (size_t j = 0; j < o.size(); ++j) inv[o[j]] = (int)j, s.push_back(std::move(ch[o[j]])); ch = std::move(s); for (auto& v : of) for (int& j : v) j = inv[j];
    }
    // out = phi'' v in the scaled parameters; rayleigh: also estimate teff from the part of dH X outside the computed vectors
    void product(const Vd& v, Vd& out) {
        double t0 = now(), t1 = t0; auto lap = [&](double& t) { double z = now(); t += z - t1; t1 = z; }; const size_t N = p.N; ++count; Vd q(N); for (size_t i = 0; i < N; ++i) q[i] = p.sm[i] * v[i]; p.E.set_params(q); lap(tset);
        pfor((int)ch.size(), [&](int j) { auto& c = ch[j]; c.Y.resize(c.X.size()); p.E.apply(p.E.sec[c.sec], c.X.data(), c.Y.data(), c.m); }); lap(tapp);
        pfor((int)ch.size(), [&](int j) { auto& c = ch[j]; const auto& e = p.st[c.sec]; const int n = p.E.sec[c.sec].n, k = e.k, m = c.m; const float s = (float)p.eo.shift; const Vf& X = XA[c.sec]; Vf C((size_t)k * m), B; c.V = c.Y;
            const Vd& phi = p.E.sec[c.sec].phi; if (!phi.empty()) for (int b = 0; b < m; ++b) { double z = 0; for (int r = 0; r < n; ++r) z += phi[r] * c.V[(size_t)r * m + b]; for (int r = 0; r < n; ++r) c.V[(size_t)r * m + b] -= (float)(z * phi[r]); } if (p.E.sec[c.sec].zero >= 0) std::fill_n(&c.V[(size_t)p.E.sec[c.sec].zero * m], m, 0.f);
            gemm(true, false, k, m, n, 1.f, X.data(), k, c.V.data(), m, 0.f, C.data(), m); B = C; gemm(false, false, n, m, k, -1.f, X.data(), k, C.data(), m, 1.f, c.V.data(), m);
            Vf w(m); for (int b = 0; b < m; ++b) { double ta = e.th[c.a + b]; w[b] = (float)((s - ta) / (teff[c.sec] - ta)); for (int j2 = 0; j2 < k; ++j2) B[(size_t)j2 * m + b] *= j2 < e.nneg ? 0.5f : (float)((s - ta) / (e.th[j2] - ta)); }
            for (int r = 0; r < n; ++r) for (int b = 0; b < m; ++b) c.V[(size_t)r * m + b] *= w[b]; gemm(false, false, n, m, k, 1.f, X.data(), k, B.data(), m, 1.f, c.V.data(), m); }); lap(tmid);
        Acc A; p.E.init(A); pfor((int)ch.size(), [&](int j) { auto& c = ch[j]; p.E.grad2(p.E.sec[c.sec], c.X.data(), c.V.data(), c.m, CW[p.E.sec[c.sec].cl], A); }); lap(tgrad);
        Vd g = p.E.collect(A); p.P.project(g); out.resize(N); for (size_t i = 0; i < N; ++i) out[i] = p.sm[i] * g[i]; lap(tcol); secs += now() - t0;
    }
};
