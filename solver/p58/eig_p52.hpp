// All eigenpairs below o.shift of a symmetric operator: Chebyshev-filtered subspace iteration with a warm start.
// X (n x k) holds the Ritz vectors, th the ascending Ritz values, the first nneg lie below the shift; the rest are guard vectors.
// Snapshot of p52/eig.hpp with a cap kmax on the number of vectors.
#pragma once
#include "engine.hpp"
using vd = Vd; using vf = Vf;
template <class T> static void gm(bool ta, bool tb, int m, int n, int k, double al, const T* A, int lda, const T* B, int ldb, double be, T* C, int ldc) { gemm(ta, tb, m, n, k, (T)al, A, lda, B, ldb, (T)be, C, ldc); }
static vd syev(int n, vd& A) { vd w; eigh(n, A, w); return w; }
#include <atomic>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
struct EigState { bool over = false; vd X, th; int k = 0; double ub = 0; int nneg = 0, nmv = 0; double err = 0, sec = 0; };
struct EigOpt { int deg = 30, maxpass = 10, kstart = 40, kmax = 400, fresh = 8; bool two = true; double rtol = 2e-3, shift = 0; int verbose = 0; double pmax = 1e300, guard = 0.25; // guard vectors kept, relative to the number below the shift
    std::atomic<bool>* stop = nullptr; std::function<void(const float*, float*, int, int, double, double, double)> gpu; }; // give up, leaving the state unchanged, once the sum of squares exceeds pmax
static std::atomic<int> idle_threads{0};

// f(i0, i1) over 0..n in parallel on this thread and the idle ones
template <class F> static void split(int n, int unit, F f) {
    int extra = idle_threads.exchange(0), nt = std::max(1, std::min(extra + 1, n / unit)); std::vector<std::thread> ts; for (int i = 1; i < nt; ++i) ts.emplace_back([=] { f((int)((long)n * i / nt), (int)((long)n * (i + 1) / nt)); });
    f(0, (int)((long)n / nt)); for (auto& t : ts) t.join(); idle_threads += extra;
}
static void tmul(int n, int k, const vd& A, const vd& B, vd& C) { std::mutex mu; std::fill_n(C.begin(), (size_t)k * k, 0.0); split(n, 4096, [&](int a, int b) { vd P((size_t)k * k); gm(true, false, k, k, b - a, 1.0, &A[(size_t)a * k], k, &B[(size_t)a * k], k, 0.0, P.data(), k); std::lock_guard<std::mutex> l(mu); for (size_t i = 0; i < P.size(); ++i) C[i] += P[i]; }); } // A^T B
static void rmul(int n, int r, int k, const vd& X, const vd& C, bool tc, vd& Y) { split(n, 4096, [&](int a, int b) { gm(false, tc, b - a, r, k, 1.0, &X[(size_t)a * k], k, C.data(), tc ? k : r, 0.0, &Y[(size_t)a * r], r); }); } // X C or X C^T
// f(columns, their number, result) on groups of columns of the n x k array X
template <class F> static void by_columns(int n, int k, const double* X, double* Y, F f) { split(k, 8, [&](int a, int b) { int m = b - a; if (m == k) { f(X, m, Y); return; } vd U((size_t)n * m), V(Y ? (size_t)n * m : 0); for (int i = 0; i < n; ++i) std::copy_n(X + (size_t)i * k + a, m, &U[(size_t)i * m]); f(U.data(), m, Y ? V.data() : nullptr); if (Y) for (int i = 0; i < n; ++i) std::copy_n(&V[(size_t)i * m], m, Y + (size_t)i * k + a); }); }

static void eigd(int n, vd& A, vd& w) { // row k of A on return: eigenvector k
    w.resize(n); char jz = 'V', ul = 'U'; __LAPACK_int N = n, lw = -1, li = -1, info = 0, iq = 0; double q = 0; const vd A0 = A; dsyevd_(&jz, &ul, &N, A.data(), &N, w.data(), &q, &lw, &iq, &li, &info); lw = (__LAPACK_int)q; li = iq; vd wk(lw); std::vector<__LAPACK_int> iw(li);
    dsyevd_(&jz, &ul, &N, A.data(), &N, w.data(), wk.data(), &lw, iw.data(), &li, &info); if (info) { A = A0; w = syev(n, A); }
}
template <class MV> static void dense_neg(int n, const vd* phi, int zero, MV&& mv, EigState& e, const EigOpt& o, bool all = false) {
    double t0 = now(); vd I((size_t)n * n, 0.0), H((size_t)n * n), w; for (int i = 0; i < n; ++i) I[(size_t)i * (n + 1)] = 1; mv(I.data(), H.data(), n); for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j) H[(size_t)i * n + j] = H[(size_t)j * n + i] = 0.5 * (H[(size_t)i * n + j] + H[(size_t)j * n + i]);
    if (zero >= 0) H[(size_t)zero * (n + 1)] = 1e3; if (phi) cblas_dger(CblasRowMajor, n, n, 1e3, phi->data(), 1, phi->data(), 1, H.data(), n); eigd(n, H, w);
    int nn = 0; while (nn < n && w[nn] < o.shift) ++nn; int k = all ? n : std::min(n, nn + std::max(16, (int)(o.guard * nn))); e.X.resize((size_t)n * k); for (int j = 0; j < k; ++j) for (int i = 0; i < n; ++i) e.X[(size_t)i * k + j] = H[(size_t)j * n + i];
    e.th.assign(w.begin(), w.begin() + k); e.k = k; e.nneg = nn; e.nmv = n; e.err = 0; e.ub = w[n - 1]; e.sec = now() - t0;
}
template <class MVF, class MVD> static void solve_neg(int n, const vd* phi, int zero, MVF&& mvf, MVD&& mvd, EigState& e, const EigOpt& o, std::mt19937_64& rng) {
    if (n <= 500 || (n <= 4000 && e.nneg > n / 12)) { dense_neg(n, phi, zero, mvd, e, o); return; }
    double t0 = now(); std::normal_distribution<double> nd; int nmv = 0;
    auto proj = [&](vd& Y, int k) { if (zero >= 0) std::fill_n(&Y[(size_t)zero * k], k, 0.0); if (phi) { vd c(k, 0.0); cblas_dgemv(CblasRowMajor, CblasTrans, n, k, 1.0, Y.data(), k, phi->data(), 1, 0.0, c.data(), 1); cblas_dger(CblasRowMajor, n, k, -1.0, phi->data(), 1, c.data(), 1, Y.data(), k); } };
    { // upper end of the spectrum from a short Lanczos run
        vd q(n), al, be; for (double& z : q) z = nd(rng); proj(q, 1); double nr = cblas_dnrm2(n, q.data(), 1); vf p(n, 0.f), v(n), w(n); for (int i = 0; i < n; ++i) v[i] = (float)(q[i] / nr); double b = 0;
        for (int it = 0; it < 12; ++it) { mvf(v.data(), w.data(), 1); ++nmv; double a = cblas_sdot(n, v.data(), 1, w.data(), 1); al.push_back(a); for (int i = 0; i < n; ++i) w[i] -= (float)a * v[i] + (float)b * p[i]; b = cblas_snrm2(n, w.data(), 1); be.push_back(b); if (b < 1e-6) break; p = v; for (int i = 0; i < n; ++i) v[i] = w[i] / (float)b; }
        int m = (int)al.size(); vd T(m * m, 0.0); for (int i = 0; i < m; ++i) { T[i * m + i] = al[i]; if (i + 1 < m) T[i * m + i + 1] = T[(i + 1) * m + i] = be[i]; } vd w2 = syev(m, T); e.ub = w2[m - 1] + be[m - 1]; }
    auto grow = [&](vd& X, int k, int add) { vd Z((size_t)n * (k + add)); for (int i = 0; i < n; ++i) { std::copy_n(&X[(size_t)i * k], k, &Z[(size_t)i * (k + add)]); for (int j = k; j < k + add; ++j) Z[(size_t)i * (k + add) + j] = nd(rng) / std::sqrt((double)n); } X = std::move(Z); };
    auto shrink = [&](vd& X, int k, int r) { vd Z((size_t)n * r); for (int i = 0; i < n; ++i) std::copy_n(&X[(size_t)i * k], r, &Z[(size_t)i * r]); X = std::move(Z); };
    vd X = e.X, th; int k = e.k, nn = 0; const bool warm = k > 0; double top, bottom, p0 = -1; // top: lower end of the interval damped by the filter
    if (k == 0) { k = o.kstart; grow(X, 0, k); top = 0.1 * e.ub; bottom = -0.1 * e.ub; } else { int kp = std::min(k, e.nneg + std::max(8, (k - e.nneg) / 2)), add = std::max(o.fresh, e.nneg / 6); top = e.th[kp - 1]; bottom = e.th[0]; shrink(X, k, kp); grow(X, kp, add); k = kp + add; }
    for (int pass = 0; pass < o.maxpass; ++pass) {
        if (o.stop && *o.stop) return;
        const double a = std::max(top, o.shift + 1e-3), c = 0.5 * (e.ub + a), h = 0.5 * (e.ub - a), lo = std::min(bottom, a - 1e-3), s0 = h / (lo - c); const int deg = std::clamp((int)(12 / std::acosh((c - lo) / h)), 4, o.deg); // amplification limited to e^12, otherwise new vectors collapse onto the lowest states in single precision

        auto filter = [&](int j0, int j1) { int m = j1 - j0; size_t z = (size_t)n * m; vf P(z), Q(z), W(z); double sig = s0; for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) P[(size_t)i * m + j] = (float)X[(size_t)i * k + j0 + j]; mvf(P.data(), Q.data(), m); for (size_t i = 0; i < z; ++i) Q[i] = (float)((Q[i] - c * P[i]) * s0 / h);
            for (int d = 2; d <= deg; ++d) { double s2 = 1 / (2 / s0 - sig); mvf(Q.data(), W.data(), m); float f1 = (float)(2 * s2 / h), f2 = (float)(sig * s2), cc = (float)c; for (size_t i = 0; i < z; ++i) { float u = f1 * (W[i] - cc * Q[i]) - f2 * P[i]; P[i] = Q[i]; Q[i] = u; } sig = s2; }
            for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) X[(size_t)i * k + j0 + j] = Q[(size_t)i * m + j]; };
        if (o.gpu) { vf P(X.begin(), X.end()), Q(P.size()); o.gpu(P.data(), Q.data(), k, deg, c, h, s0); std::copy(Q.begin(), Q.end(), X.begin()); nmv += deg * k; }
        else { int extra = idle_threads.exchange(0), nc = std::max(1, (k + 31) / 32); nc = std::max(nc, std::min(extra + 1, k / 8)); std::atomic<int> q{0}; auto work = [&] { for (int j; (j = q++) < nc;) if (!(o.stop && *o.stop)) filter((int)((long)k * j / nc), (int)((long)k * (j + 1) / nc)); }; std::vector<std::thread> ts; for (int i = 0; i < std::min(extra, nc - 1); ++i) ts.emplace_back(work); work(); for (auto& x : ts) x.join(); idle_threads += extra; nmv += deg * k; }
        proj(X, k);
        for (int rep = 0; rep < 2; ++rep) { vd G((size_t)k * k); tmul(n, k, X, X, G); vd dg(k); for (int i = 0; i < k; ++i) dg[i] = 1 / std::sqrt(G[(size_t)i * k + i]); for (int i = 0; i < k; ++i) for (int j = 0; j < k; ++j) G[(size_t)i * k + j] *= dg[i] * dg[j]; vd w; eigd(k, G, w); int j0 = 0; while (w[j0] < 1e-10) ++j0; int r = k - j0;
            vd C((size_t)k * r); for (int j = 0; j < r; ++j) for (int i = 0; i < k; ++i) C[(size_t)i * r + j] = G[(size_t)(j + j0) * k + i] * dg[i] / std::sqrt(w[j + j0]); vd Y((size_t)n * r); rmul(n, r, k, X, C, false, Y); X = std::move(Y); k = r; }
        vd HX((size_t)n * k), T((size_t)k * k); by_columns(n, k, X.data(), HX.data(), [&](const double* a, int m, double* b) { mvd(a, b, m); }); nmv += k; proj(HX, k);
        tmul(n, k, X, HX, T); for (int i = 0; i < k; ++i) for (int j = 0; j < i; ++j) T[(size_t)i * k + j] = T[(size_t)j * k + i] = 0.5 * (T[(size_t)i * k + j] + T[(size_t)j * k + i]);
        eigd(k, T, th); vd Y((size_t)n * k), HY((size_t)n * k); rmul(n, k, k, X, T, true, Y); rmul(n, k, k, HX, T, true, HY); X = std::move(Y);
        nn = 0; while (nn < k && th[nn] < o.shift) ++nn; vd r2(k, 0.0); for (int i = 0; i < n; ++i) for (int j = 0; j < std::max(nn, 1); ++j) { double z = HY[(size_t)i * k + j] - th[j] * X[(size_t)i * k + j]; r2[j] += z * z; }
        double num = 0, p = 0; for (int j = 0; j < nn; ++j) { double l = th[j] - o.shift, gap = std::max(top - th[j], 1e-3); num += l * l * r2[j] / (gap * gap); p += l * l; } e.err = nn ? std::sqrt(num / p) : std::sqrt(r2[0]) / std::max(top - th[0], 1e-3);
        const int buf = std::max(16, (int)(o.guard * nn)), old = nn == k ? k - 1 : std::min(k - 1, nn + (k - nn) / 2); bool full = k - nn >= buf / 2 || k >= o.kmax, ok = full && e.err < o.rtol && (p0 >= 0 ? p - p0 <= std::min(1e-3, o.rtol) * p + 1e-15 : !o.two && warm); p0 = p; bottom = th[0]; top = nn == k ? th[k - 1] + 0.05 * e.ub : th[old];
        if (o.verbose) fprintf(stderr, "  n %d pass %d k %d below %d lowest %.4e filter edge %.2e sum of squares %.5e err %.1e t %.1f\n", n, pass, k, nn, th[0], top, p, e.err, now() - t0);
        if (o.stop && p > o.pmax) { *o.stop = e.over = true; int r = std::min(k, nn + 4); shrink(X, k, r); th.resize(r); e.th = th; e.nneg = nn; e.X = std::move(X); e.k = r; e.sec = now() - t0; return; } // the vectors found so far are kept
        if (ok) break;
        if (n <= 4000 && nn > n / 12) { dense_neg(n, phi, zero, mvd, e, o); return; }
        if (!full && k < o.kmax) { int add = std::min(nn + buf - k + (nn == k ? k / 2 : 0), o.kmax - k); grow(X, k, add); k += add; --pass; }
    }
    int r = std::min((int)th.size(), nn + std::max(16, (int)(o.guard * nn))); shrink(X, k, r); th.resize(r); e.th = th; e.nneg = nn; e.X = std::move(X); e.k = r; e.nmv = nmv; e.sec = now() - t0;
}
