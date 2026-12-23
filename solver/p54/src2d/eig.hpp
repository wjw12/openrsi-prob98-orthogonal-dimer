// All eigenpairs below zero of a symmetric operator: Chebyshev-filtered subspace iteration with a warm start.
#pragma once
#include "batch2d.hpp"
#include <random>
struct EigState { vd X, th; int k = 0; double ub = 0; int nneg = 0, nmv = 0; double err = 0, sec = 0; };
struct EigOpt { int deg = 14, maxpass = 6, kstart = 40; double rtol = 1e-3, shift = 0; int verbose = 0; };

template <class MVF, class MVD> static void solve_neg(int n, const vd* phi, int zero, MVF&& mvf, MVD&& mvd, EigState& e, const EigOpt& o, std::mt19937_64& rng) {
    double t0 = now(); std::normal_distribution<double> nd; int nmv = 0;
    auto proj = [&](vd& Y, int k) { if (zero >= 0) std::fill_n(&Y[(size_t)zero * k], k, 0.0); if (phi) { vd c(k, 0.0); cblas_dgemv(CblasRowMajor, CblasTrans, n, k, 1.0, Y.data(), k, phi->data(), 1, 0.0, c.data(), 1); cblas_dger(CblasRowMajor, n, k, -1.0, phi->data(), 1, c.data(), 1, Y.data(), k); } };
    { // upper end of the spectrum from a short Lanczos run
        vd q(n), al, be; for (double& z : q) z = nd(rng); proj(q, 1); double nr = cblas_dnrm2(n, q.data(), 1); vf p(n, 0.f), v(n), w(n); for (int i = 0; i < n; ++i) v[i] = (float)(q[i] / nr); double b = 0;
        for (int it = 0; it < 12; ++it) { mvf(v.data(), w.data(), 1); ++nmv; double a = cblas_sdot(n, v.data(), 1, w.data(), 1); al.push_back(a); for (int i = 0; i < n; ++i) w[i] -= (float)a * v[i] + (float)b * p[i]; b = cblas_snrm2(n, w.data(), 1); be.push_back(b); if (b < 1e-6) break; p = v; for (int i = 0; i < n; ++i) v[i] = w[i] / (float)b; }
        int m = (int)al.size(); vd T(m * m, 0.0); for (int i = 0; i < m; ++i) { T[i * m + i] = al[i]; if (i + 1 < m) T[i * m + i + 1] = T[(i + 1) * m + i] = be[i]; } vd w2 = syev(m, T); e.ub = w2[m - 1] + be[m - 1]; }
    bool cold = e.k == 0; int k = cold ? std::min(o.kstart, n / 4) : e.k; vd X = std::move(e.X);
    if (cold) { X.resize((size_t)n * k); for (double& z : X) z = nd(rng); e.th.assign(k, 0.0); e.th[0] = -0.05; e.th[k - 1] = 0.15 * e.ub; }
    else for (int i = 0; i < n; ++i) for (int j = std::max(0, k - 2); j < k; ++j) X[(size_t)i * k + j] = nd(rng) / std::sqrt((double)n); // fresh random directions guard against missed states
    int maxpass = cold ? 5 * o.maxpass : o.maxpass;
    for (int pass = 0; pass < maxpass; ++pass) {
        double a = std::max(e.th.back(), o.shift + 1e-3), c = 0.5 * (e.ub + a), h = 0.5 * (e.ub - a), lo = std::min(e.th[0], a - 1e-3), sig = h / (lo - c), sig1 = sig; int deg = cold && pass < 3 ? 20 : o.deg;
        { vf P((size_t)n * k), Q((size_t)n * k), W((size_t)n * k); for (size_t i = 0; i < P.size(); ++i) P[i] = (float)X[i];
            mvf(P.data(), Q.data(), k); for (size_t i = 0; i < P.size(); ++i) Q[i] = (float)((Q[i] - c * P[i]) * sig1 / h);
            for (int m = 2; m <= deg; ++m) { double s2 = 1 / (2 / sig1 - sig); mvf(Q.data(), W.data(), k); float f1 = (float)(2 * s2 / h), f2 = (float)(sig * s2), cc = (float)c; for (size_t i = 0; i < P.size(); ++i) { float z = f1 * (W[i] - cc * Q[i]) - f2 * P[i]; P[i] = Q[i]; Q[i] = z; } sig = s2; }
            for (size_t i = 0; i < P.size(); ++i) X[i] = Q[i]; nmv += deg * k; }
        proj(X, k);
        for (int rep = 0; rep < 2; ++rep) { vd G((size_t)k * k); gm(true, false, k, k, n, 1.0, X.data(), k, X.data(), k, 0.0, G.data(), k); vd dg(k); for (int i = 0; i < k; ++i) dg[i] = 1 / std::sqrt(G[(size_t)i * k + i]); for (int i = 0; i < k; ++i) for (int j = 0; j < k; ++j) G[(size_t)i * k + j] *= dg[i] * dg[j]; vd w = syev(k, G); int j0 = 0; while (w[j0] < 1e-10) ++j0; int r = k - j0;
            vd C((size_t)k * r); for (int j = 0; j < r; ++j) for (int i = 0; i < k; ++i) C[(size_t)i * r + j] = G[(size_t)(j + j0) * k + i] * dg[i] / std::sqrt(w[j + j0]); vd Y((size_t)n * r); gm(false, false, n, r, k, 1.0, X.data(), k, C.data(), r, 0.0, Y.data(), r); X = std::move(Y); k = r; }
        vd HX((size_t)n * k), T((size_t)k * k); mvd(X.data(), HX.data(), k); nmv += k; proj(HX, k); if (o.shift) cblas_daxpy((int)HX.size(), -o.shift, X.data(), 1, HX.data(), 1);
        gm(true, false, k, k, n, 1.0, X.data(), k, HX.data(), k, 0.0, T.data(), k); for (int i = 0; i < k; ++i) for (int j = 0; j < i; ++j) T[(size_t)i * k + j] = T[(size_t)j * k + i] = 0.5 * (T[(size_t)i * k + j] + T[(size_t)j * k + i]);
        vd th = syev(k, T), Y((size_t)n * k), HY((size_t)n * k); gm(false, true, n, k, k, 1.0, X.data(), k, T.data(), k, 0.0, Y.data(), k); gm(false, true, n, k, k, 1.0, HX.data(), k, T.data(), k, 0.0, HY.data(), k); X = std::move(Y);
        int nn = 0; while (nn < k && th[nn] < 0) ++nn; vd r2(k, 0.0); for (int i = 0; i < n; ++i) for (int j = 0; j < k; ++j) { double z = HY[(size_t)i * k + j] - th[j] * X[(size_t)i * k + j]; r2[j] += z * z; }
        double num = 0, den = 0; for (int j = 0; j < nn; ++j) { double gap = std::max(th[k - 1] - th[j], 1e-3); num += th[j] * th[j] * r2[j] / (gap * gap); den += th[j] * th[j]; } e.err = nn ? std::sqrt(num / den) : std::sqrt(r2[0]) / std::max(th[k - 1] - th[0], 1e-3);
        if (o.verbose) fprintf(stderr, "  n %d pass %d k %d neg %d lowest %.3e top %.3e err %.1e t %.1f\n", n, pass, k, nn, th[0], th[k - 1], e.err, now() - t0);
        e.th = th; for (double& z : e.th) z += o.shift; e.nneg = nn; int buf = std::max(8, nn / 6);
        if (k - nn < buf / 2 + 1 && k < n / 3) { int add = nn + buf - k + (nn == k ? k / 2 : 0); vd Z((size_t)n * (k + add)); for (int i = 0; i < n; ++i) { std::copy_n(&X[(size_t)i * k], k, &Z[(size_t)i * (k + add)]); for (int j = k; j < k + add; ++j) Z[(size_t)i * (k + add) + j] = nd(rng) / std::sqrt((double)n); } X = std::move(Z); k += add; cold = nn == k - add; if (cold) e.th.back() += 0.05 * e.ub; continue; }
        if (nn + 2 * buf < k) { int r = nn + buf + buf / 2; vd Z((size_t)n * r); for (int i = 0; i < n; ++i) std::copy_n(&X[(size_t)i * k], r, &Z[(size_t)i * r]); X = std::move(Z); k = r; e.th.resize(r); }
        cold = false; if (e.err < o.rtol) break;
    }
    e.X = std::move(X); e.k = k; e.nmv = nmv; e.sec = now() - t0;
}
