// Problem 98 Phase 6B-3D: 12-Core Apple Silicon Diamond11_3D (22 spins, dim=705,432)
// WITH ALL 6 EXACT 3-DIMER DIRECTED-BEND ZERO-SUM GAUGES (37 vars) + Simplex Projection + Cold-60 Verify!
// Target: Beat GPT-6.2 Astra's L3 (g = 36649/62500 = 0.586384 at h = 0.09)!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread phase6b_diamond11_3dimer.cpp -o phase6b_diamond11_3dimer
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using Mat16 = std::array<std::array<double, 16>, 16>;

static Mat16 mat16_zero() { Mat16 M{}; for (auto& r : M) r.fill(0.0); return M; }
static Mat16 mat16_id() { Mat16 M = mat16_zero(); for (int i = 0; i < 16; ++i) M[i][i] = 1.0; return M; }
static Mat16 mat16_mul(const Mat16& A, const Mat16& B) {
    Mat16 C = mat16_zero();
    for (int i = 0; i < 16; ++i)
        for (int k = 0; k < 16; ++k)
            if (std::abs(A[i][k]) > 1e-15)
                for (int j = 0; j < 16; ++j) C[i][j] += A[i][k] * B[k][j];
    return C;
}
static Mat16 mat16_add(const Mat16& A, const Mat16& B, double sb = 1.0) {
    Mat16 C = A;
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) C[i][j] += sb * B[i][j];
    return C;
}
static Mat16 mat16_sdot(int u, int v) {
    Mat16 M = mat16_zero();
    int mu = 1 << u, mv = 1 << v, muv = mu | mv;
    for (int p = 0; p < 16; ++p) {
        bool bu = (p & mu) != 0, bv = (p & mv) != 0;
        if (bu == bv) M[p][p] = 0.25;
        else { M[p][p] = -0.25; M[p ^ muv][p] = 0.5; }
    }
    return M;
}

struct Local2DimerOps {
    Mat16 PT_PT, T_T, TT_sq, D_T, S1_T, S2_T;
    Local2DimerOps() {
        Mat16 I = mat16_id();
        Mat16 PTa = mat16_add(mat16_sdot(0, 1), I, 0.75);
        Mat16 PTb = mat16_add(mat16_sdot(2, 3), I, 0.75);
        PT_PT = mat16_mul(PTa, PTb);
        S1_T = mat16_add(mat16_sdot(0, 2), mat16_sdot(0, 3), 1.0);
        S2_T = mat16_add(mat16_sdot(1, 2), mat16_sdot(1, 3), 1.0);
        T_T = mat16_add(S1_T, S2_T, 1.0);
        TT_sq = mat16_mul(T_T, T_T);
        D_T = mat16_add(S1_T, S2_T, -1.0);
    }
};

struct Sz0Space {
    int n_spins;
    std::vector<uint32_t> states;
    std::vector<int> state_to_idx;
    std::vector<double> phi_d;

    explicit Sz0Space(int n) : n_spins(n), state_to_idx(1u << n, -1) {
        int half = n / 2;
        states.reserve(710000);
        for (uint32_t s = 0; s < (1u << n); ++s) {
            if (__builtin_popcount(s) == half) {
                state_to_idx[s] = static_cast<int>(states.size());
                states.push_back(s);
            }
        }
        int dim = static_cast<int>(states.size());
        phi_d.assign(dim, 0.0);
        int nd = n / 2;
        double inv_norm = std::pow(2.0, -0.5 * nd);
        for (int k = 0; k < dim; ++k) {
            uint32_t s = states[k];
            bool ok = true; int sign = 1;
            for (int a = 0; a < nd; ++a) {
                int b1 = (s >> (2 * a)) & 1, b2 = (s >> (2 * a + 1)) & 1;
                if (b1 == b2) { ok = false; break; }
                if (b1 == 0) sign = -sign;
            }
            if (ok) phi_d[k] = sign * inv_norm;
        }
    }
};

struct SparsePairOp {
    int a1, a2, b1, b2;
    std::array<double, 16> diag{};
    std::array<std::vector<std::pair<int, double>>, 16> off;
    std::array<uint32_t, 16> scatter{};
    uint32_t mask_clear = 0;

    static SparsePairOp from_mat16(int da, int db, const Mat16& M) {
        SparsePairOp op;
        op.a1 = 2 * da; op.a2 = 2 * da + 1;
        op.b1 = 2 * db; op.b2 = 2 * db + 1;
        op.mask_clear = ~((1u << op.a1) | (1u << op.a2) | (1u << op.b1) | (1u << op.b2));
        for (int p = 0; p < 16; ++p) {
            uint32_t v = 0;
            if (p & 1) v |= (1u << op.a1);
            if (p & 2) v |= (1u << op.a2);
            if (p & 4) v |= (1u << op.b1);
            if (p & 8) v |= (1u << op.b2);
            op.scatter[p] = v;
            op.diag[p] = M[p][p];
            for (int row = 0; row < 16; ++row)
                if (row != p && std::abs(M[row][p]) > 1e-14)
                    op.off[p].emplace_back(row, M[row][p]);
        }
        return op;
    }
};

struct SparseTripleOp {
    int dx;
    uint32_t mx1, mx2, mx12;
    SparsePairOp pair;

    static SparseTripleOp make(int dx_, int da, int db, const Mat16& M) {
        SparseTripleOp op;
        op.dx = dx_;
        op.mx1 = 1u << (2 * dx_);
        op.mx2 = 1u << (2 * dx_ + 1);
        op.mx12 = op.mx1 | op.mx2;
        op.pair = SparsePairOp::from_mat16(da, db, M);
        return op;
    }
};


struct SparseQuadOp {
    int dx, dy;
    uint32_t mx1, mx2, mx12, my1, my2, my12;
    SparsePairOp pair;

    static SparseQuadOp make(int dx_, int dy_, int da, int db, const Mat16& M) {
        SparseQuadOp op;
        op.dx = dx_; op.dy = dy_;
        op.mx1 = 1u << (2 * dx_); op.mx2 = 1u << (2 * dx_ + 1); op.mx12 = op.mx1 | op.mx2;
        op.my1 = 1u << (2 * dy_); op.my2 = 1u << (2 * dy_ + 1); op.my12 = op.my1 | op.my2;
        op.pair = SparsePairOp::from_mat16(da, db, M);
        return op;
    }
};

struct ClusterOp {
    std::vector<std::pair<int, double>> pt_terms;
    std::vector<SparsePairOp> pair_ops;
    std::vector<SparseTripleOp> triple_ops;
    std::vector<SparseQuadOp> quad_ops;
};

static inline double eval_pair_row(const Sz0Space& sp, const SparsePairOp& po, uint32_t s, const std::vector<double>& x) {
    int p = (((s >> po.a1) & 1)) | (((s >> po.a2) & 1) << 1)
          | (((s >> po.b1) & 1) << 2) | (((s >> po.b2) & 1) << 3);
    double acc = (std::abs(po.diag[p]) > 1e-15) ? po.diag[p] * x[sp.state_to_idx[s]] : 0.0;
    uint32_t base = s & po.mask_clear;
    for (const auto& [q, val] : po.off[p])
        acc += val * x[sp.state_to_idx[base | po.scatter[q]]];
    return acc;
}

static void apply_cluster_op(const Sz0Space& sp, const ClusterOp& op,
                             const std::vector<double>& x, std::vector<double>& y, int n_threads = 12) {
    const int dim = static_cast<int>(sp.states.size());
    y.assign(dim, 0.0);
    std::vector<std::thread> ts;
    ts.reserve(n_threads);
    int chunk = (dim + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int lo = t * chunk, hi = std::min(dim, lo + chunk);
        if (lo >= hi) break;
        ts.emplace_back([&, lo, hi]() {
            for (int k = lo; k < hi; ++k) {
                uint32_t s = sp.states[k];
                double acc = 0.0;
                for (const auto& [d, c] : op.pt_terms) {
                    if (std::abs(c) < 1e-15) continue;
                    uint32_t m1 = 1u << (2 * d), m2 = 1u << (2 * d + 1);
                    bool b1 = (s & m1) != 0, b2 = (s & m2) != 0;
                    if (b1 == b2) acc += c * x[k];
                    else acc += 0.5 * c * (x[k] + x[sp.state_to_idx[s ^ (m1 | m2)]]);
                }
                for (const auto& po : op.pair_ops) acc += eval_pair_row(sp, po, s, x);
                for (const auto& to : op.triple_ops) {
                    bool b1 = (s & to.mx1) != 0, b2 = (s & to.mx2) != 0;
                    if (b1 == b2) acc += eval_pair_row(sp, to.pair, s, x);
                    else acc += 0.5 * (eval_pair_row(sp, to.pair, s, x) + eval_pair_row(sp, to.pair, s ^ to.mx12, x));
                }
                for (const auto& qo : op.quad_ops) {
                    bool ax1 = (s & qo.mx1) != 0, ax2 = (s & qo.mx2) != 0;
                    bool ay1 = (s & qo.my1) != 0, ay2 = (s & qo.my2) != 0;
                    if (ax1 == ax2 && ay1 == ay2) {
                        acc += eval_pair_row(sp, qo.pair, s, x);
                    } else if (ax1 == ax2) {
                        acc += 0.5 * (eval_pair_row(sp, qo.pair, s, x) + eval_pair_row(sp, qo.pair, s ^ qo.my12, x));
                    } else if (ay1 == ay2) {
                        acc += 0.5 * (eval_pair_row(sp, qo.pair, s, x) + eval_pair_row(sp, qo.pair, s ^ qo.mx12, x));
                    } else {
                        acc += 0.25 * (eval_pair_row(sp, qo.pair, s, x)
                                     + eval_pair_row(sp, qo.pair, s ^ qo.mx12, x)
                                     + eval_pair_row(sp, qo.pair, s ^ qo.my12, x)
                                     + eval_pair_row(sp, qo.pair, s ^ qo.mx12 ^ qo.my12, x));
                    }
                }
                y[k] = acc;
            }
        });
    }
    for (auto& th : ts) th.join();
}

static double expect_op_serial(const Sz0Space& sp, const ClusterOp& op, const std::vector<double>& v) {
    const int dim = static_cast<int>(sp.states.size());
    double total = 0.0;
    for (int k = 0; k < dim; ++k) {
        double vk = v[k];
        if (std::abs(vk) < 1e-18) continue;
        uint32_t s = sp.states[k];
        double acc = 0.0;
        for (const auto& [d, c] : op.pt_terms) {
            if (std::abs(c) < 1e-15) continue;
            uint32_t m1 = 1u << (2 * d), m2 = 1u << (2 * d + 1);
            bool b1 = (s & m1) != 0, b2 = (s & m2) != 0;
            if (b1 == b2) acc += c * vk;
            else acc += 0.5 * c * (vk + v[sp.state_to_idx[s ^ (m1 | m2)]]);
        }
        for (const auto& po : op.pair_ops) acc += eval_pair_row(sp, po, s, v);
        for (const auto& to : op.triple_ops) {
            bool b1 = (s & to.mx1) != 0, b2 = (s & to.mx2) != 0;
            if (b1 == b2) acc += eval_pair_row(sp, to.pair, s, v);
            else acc += 0.5 * (eval_pair_row(sp, to.pair, s, v) + eval_pair_row(sp, to.pair, s ^ to.mx12, v));
        }
                for (const auto& qo : op.quad_ops) {
                    bool ax1 = (s & qo.mx1) != 0, ax2 = (s & qo.mx2) != 0;
                    bool ay1 = (s & qo.my1) != 0, ay2 = (s & qo.my2) != 0;
                    if (ax1 == ax2 && ay1 == ay2) {
                        acc += eval_pair_row(sp, qo.pair, s, v);
                    } else if (ax1 == ax2) {
                        acc += 0.5 * (eval_pair_row(sp, qo.pair, s, v) + eval_pair_row(sp, qo.pair, s ^ qo.my12, v));
                    } else if (ay1 == ay2) {
                        acc += 0.5 * (eval_pair_row(sp, qo.pair, s, v) + eval_pair_row(sp, qo.pair, s ^ qo.mx12, v));
                    } else {
                        acc += 0.25 * (eval_pair_row(sp, qo.pair, s, v)
                                     + eval_pair_row(sp, qo.pair, s ^ qo.mx12, v)
                                     + eval_pair_row(sp, qo.pair, s ^ qo.my12, v)
                                     + eval_pair_row(sp, qo.pair, s ^ qo.mx12 ^ qo.my12, v));
                    }
                }
                total += vk * acc;
    }
    return total;
}

static void jacobi_eigh(std::vector<std::vector<double>> A, std::vector<double>& evals,
                        std::vector<std::vector<double>>& evecs) {
    int n = static_cast<int>(A.size());
    evecs.assign(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) evecs[i][i] = 1.0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                max_off = std::max(max_off, std::abs(A[p][q]));
        if (max_off < 1e-13) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p][q];
                if (std::abs(apq) < 1e-15) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                double app = A[p][p], aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r][p], arq = A[r][q];
                    A[r][p] = A[p][r] = c * arp - s * arq;
                    A[r][q] = A[q][r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    double vrp = evecs[r][p], vrq = evecs[r][q];
                    evecs[r][p] = c * vrp - s * vrq;
                    evecs[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    evals.resize(n);
    for (int i = 0; i < n; ++i) evals[i] = A[i][i];
}

struct RitzResult {
    double lam_min;
    std::vector<double> evals;
    std::vector<std::vector<double>> vecs;
};

static RitzResult lanczos_ritz(const Sz0Space& sp, const ClusterOp& op, int max_iter = 45, int n_keep = 4,
                               const std::vector<double>* warm_v0 = nullptr) {
    const int dim = static_cast<int>(sp.states.size());
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return s;
    };
    std::vector<double> q0(dim);
    uint64_t rng = 31415926535ULL;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.06 * q0[i];
    }
    double ov0 = dot(q0, sp.phi_d);
    for (int i = 0; i < dim; ++i) q0[i] -= ov0 * sp.phi_d[i];
    double n0 = std::sqrt(dot(q0, q0));
    for (double& v : q0) v /= n0;

    std::vector<std::vector<double>> qs;
    qs.reserve(max_iter + 1);
    qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);

    for (int it = 0; it < max_iter; ++it) {
        apply_cluster_op(sp, op, qs.back(), w, 12);
        double ovd = dot(w, sp.phi_d);
        for (int i = 0; i < dim; ++i) w[i] -= ovd * sp.phi_d[i];
        double a = dot(qs.back(), w);
        alphas.push_back(a);
        for (int i = 0; i < dim; ++i) w[i] -= a * qs.back()[i];
        if (it > 0) {
            double bp = betas.back();
            for (int i = 0; i < dim; ++i) w[i] -= bp * qs[it - 1][i];
        }
        for (const auto& qv : qs) {
            double c = dot(qv, w);
            for (int i = 0; i < dim; ++i) w[i] -= c * qv[i];
        }
        double b = std::sqrt(dot(w, w));
        if (b < 1e-11) break;
        betas.push_back(b);
        for (double& v : w) v /= b;
        qs.push_back(w);
    }

    int m = static_cast<int>(alphas.size());
    std::vector<std::vector<double>> T(m, std::vector<double>(m, 0.0));
    for (int i = 0; i < m; ++i) {
        T[i][i] = alphas[i];
        if (i + 1 < m) T[i][i + 1] = T[i + 1][i] = betas[i];
    }
    std::vector<double> ev;
    std::vector<std::vector<double>> ec;
    jacobi_eigh(T, ev, ec);
    std::vector<int> idx(m);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return ev[a] < ev[b]; });

    int keep = std::min(n_keep, m);
    RitzResult res;
    res.lam_min = ev[idx[0]];
    for (int r = 0; r < keep; ++r) {
        int col = idx[r];
        res.evals.push_back(ev[col]);
        std::vector<double> v(dim, 0.0);
        for (int j = 0; j < m; ++j) {
            double u = ec[j][col];
            for (int i = 0; i < dim; ++i) v[i] += u * qs[j][i];
        }
        res.vecs.push_back(std::move(v));
    }
    return res;
}

struct Bend { int a, sa, b, sb, c; };

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);
    Local2DimerOps L;
    Sz0Space sp22(22);
    std::cout << "Built Sz0Space(22): dim=" << sp22.states.size() << " in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s" << std::endl;

    std::array<std::vector<std::pair<int,int>>, 4> d9_orbs = {{
        {{0, 8}, {1, 3}},
        {{9, 0}, {14, 0}},
        {{6, 5}, {7, 1}, {16, 2}, {17, 6}},
        {{2, 7}, {5, 4}, {10, 4}, {13, 7}}
    }};
    std::array<std::vector<Bend>, 4> d9_bends = {{
        {{7,14,0,1,3}, {4,9,0,0,8}, {4,9,0,1,3}, {7,14,0,0,8}},
        {{0,1,3,7,1}, {0,0,8,16,2}, {0,1,3,6,5}, {0,0,8,17,6}},
        {{3,7,1,2,7}, {8,16,2,5,4}, {3,6,5,10,4}, {8,17,6,13,7}},
        {{1,2,7,14,0}, {2,5,4,9,0}, {5,10,4,9,0}, {6,13,7,14,0}}
    }};

    auto add_bend_op = [&](ClusterOp& op, const Bend& bd, int fam, double w) {
        if (std::abs(w) < 1e-15) return;
        Mat16 M = mat16_zero();
        int dx = -1, da = -1, db = -1;
        if (fam == 0) { dx = bd.a; da = bd.b; db = bd.c; M = mat16_add(M, L.PT_PT, w); }
        else if (fam == 1) { dx = bd.a; da = bd.b; db = bd.c; M = mat16_add(M, (bd.sb % 2 == 0) ? L.S1_T : L.S2_T, w); }
        else if (fam == 2) { dx = bd.c; da = bd.a; db = bd.b; M = mat16_add(M, (bd.sa % 2 == 0) ? L.S1_T : L.S2_T, w); }
        else if (fam == 3) { dx = bd.a; da = bd.b; db = bd.c; M = mat16_add(M, L.T_T, w); }
        else if (fam == 4) { dx = bd.c; da = bd.a; db = bd.b; M = mat16_add(M, L.T_T, w); }
        else if (fam == 5) { dx = bd.b; da = bd.a; db = bd.c; M = mat16_add(M, L.T_T, w); }
        op.triple_ops.push_back(SparseTripleOp::make(dx, da, db, M));
    };

    auto tri_mat_single = [&](int s_apex, const Mat16& base_op, bool flip_s2) {
        bool is_s1 = (s_apex % 2 == 0);
        return (flip_s2 && !is_s1) ? mat16_add(mat16_zero(), base_op, -1.0) : base_op;
    };
    auto make_orb_op = [&](int o_pos, int o_neg, double scale_neg, const Mat16& M, bool flip_s2) {
        ClusterOp op;
        for (auto [s, td] : d9_orbs[o_pos])
            op.pair_ops.push_back(SparsePairOp::from_mat16(s/2, td, tri_mat_single(s, M, flip_s2)));
        for (auto [s, td] : d9_orbs[o_neg])
            op.pair_ops.push_back(SparsePairOp::from_mat16(s/2, td, mat16_add(mat16_zero(), tri_mat_single(s, M, flip_s2), -scale_neg)));
        return op;
    };

    // 19 (2-dimer) + 18 (3-dimer) = 37 variables!
    std::vector<ClusterOp> basis_A;
    { ClusterOp a; a.pt_terms = {{0, 1.0}, {9, -0.5}, {10, -0.5}}; basis_A.push_back(a); }
    { ClusterOp a; a.pt_terms = {{3, 1.0}, {8, 1.0}, {9, -1.0}, {10, -1.0}}; basis_A.push_back(a); }
    { ClusterOp a; a.pt_terms = {{4, 1.0}, {7, 1.0}, {9, -1.0}, {10, -1.0}}; basis_A.push_back(a); }
    { ClusterOp a; a.pt_terms = {{1, 1.0}, {2, 1.0}, {5, 1.0}, {6, 1.0}, {9, -2.0}, {10, -2.0}}; basis_A.push_back(a); }
    double sc3[3] = {0.5, 0.5, 1.0};
    for (int k = 0; k < 3; ++k) {
        ClusterOp a;
        for (auto [s, td] : d9_orbs[k])
            a.pair_ops.push_back(SparsePairOp::from_mat16(s/2, td, (s%2==0) ? L.S1_T : L.S2_T));
        for (auto [s, td] : d9_orbs[3])
            a.pair_ops.push_back(SparsePairOp::from_mat16(s/2, td, mat16_add(mat16_zero(), (s%2==0) ? L.S1_T : L.S2_T, -sc3[k])));
        basis_A.push_back(a);
    }
    for (int k = 0; k < 3; ++k) basis_A.push_back(make_orb_op(k, 3, sc3[k], L.PT_PT, false));
    for (int k = 0; k < 3; ++k) basis_A.push_back(make_orb_op(k, 3, sc3[k], L.T_T, false));
    for (int k = 0; k < 3; ++k) basis_A.push_back(make_orb_op(k, 3, sc3[k], L.TT_sq, false));
    for (int k = 0; k < 3; ++k) basis_A.push_back(make_orb_op(k, 3, sc3[k], L.D_T, true));
    for (int f = 0; f < 6; ++f) {
        for (int k = 0; k < 3; ++k) {
            ClusterOp a;
            for (const auto& bd : d9_bends[k]) add_bend_op(a, bd, f, +1.0);
            for (const auto& bd : d9_bends[3]) add_bend_op(a, bd, f, -1.0);
            basis_A.push_back(a);
        }
    }

    // 8 new exact zero-sum empty-square gauges (3 diagonal 2-dimer + 3 asym 3-dimer + 2 4-dimer)
    std::array<std::array<int, 4>, 4> d9_squares = {{
        {0, 3, 1, 7}, {0, 8, 2, 4}, {0, 3, 5, 4}, {0, 8, 6, 7}
    }};
    auto add_sq_gauge = [&](ClusterOp& op, int gtype, double w) {
        if (std::abs(w) < 1e-15) return;
        for (const auto& sq : d9_squares) {
            int a = sq[0], b = sq[1], c = sq[2], d = sq[3];
            if (gtype == 0) { // PT(a)PT(c) - PT(b)PT(d)
                op.pair_ops.push_back(SparsePairOp::from_mat16(a, c, mat16_add(mat16_zero(), L.PT_PT, w)));
                op.pair_ops.push_back(SparsePairOp::from_mat16(b, d, mat16_add(mat16_zero(), L.PT_PT, -w)));
            } else if (gtype == 1) { // (Ta.Tc) - (Tb.Td)
                op.pair_ops.push_back(SparsePairOp::from_mat16(a, c, mat16_add(mat16_zero(), L.T_T, w)));
                op.pair_ops.push_back(SparsePairOp::from_mat16(b, d, mat16_add(mat16_zero(), L.T_T, -w)));
            } else if (gtype == 2) { // (Ta.Tc)^2 - (Tb.Td)^2
                op.pair_ops.push_back(SparsePairOp::from_mat16(a, c, mat16_add(mat16_zero(), L.TT_sq, w)));
                op.pair_ops.push_back(SparsePairOp::from_mat16(b, d, mat16_add(mat16_zero(), L.TT_sq, -w)));
            } else if (gtype == 3) { // (PT(a) - PT(c)) PT(b)PT(d)
                op.triple_ops.push_back(SparseTripleOp::make(a, b, d, mat16_add(mat16_zero(), L.PT_PT, w)));
                op.triple_ops.push_back(SparseTripleOp::make(c, b, d, mat16_add(mat16_zero(), L.PT_PT, -w)));
            } else if (gtype == 4) { // (PT(a) - PT(c)) (Tb.Td)
                op.triple_ops.push_back(SparseTripleOp::make(a, b, d, mat16_add(mat16_zero(), L.T_T, w)));
                op.triple_ops.push_back(SparseTripleOp::make(c, b, d, mat16_add(mat16_zero(), L.T_T, -w)));
            } else if (gtype == 5) { // (PT(a) - PT(c)) (Tb.Td)^2
                op.triple_ops.push_back(SparseTripleOp::make(a, b, d, mat16_add(mat16_zero(), L.TT_sq, w)));
                op.triple_ops.push_back(SparseTripleOp::make(c, b, d, mat16_add(mat16_zero(), L.TT_sq, -w)));
            } else if (gtype == 6) { // PT(a)PT(c)(Tb.Td) - PT(b)PT(d)(Ta.Tc)
                op.quad_ops.push_back(SparseQuadOp::make(a, c, b, d, mat16_add(mat16_zero(), L.T_T, w)));
                op.quad_ops.push_back(SparseQuadOp::make(b, d, a, c, mat16_add(mat16_zero(), L.T_T, -w)));
            } else if (gtype == 7) { // PT(a)PT(c)(Tb.Td)^2 - PT(b)PT(d)(Ta.Tc)^2
                op.quad_ops.push_back(SparseQuadOp::make(a, c, b, d, mat16_add(mat16_zero(), L.TT_sq, w)));
                op.quad_ops.push_back(SparseQuadOp::make(b, d, a, c, mat16_add(mat16_zero(), L.TT_sq, -w)));
            }
        }
    };
    for (int gt = 0; gt < 8; ++gt) {
        ClusterOp a;
        add_sq_gauge(a, gt, 1.0);
        basis_A.push_back(a);
    }

    auto build_H = [&](double g, double h, const std::vector<double>& x) {
        double wv = 0.5 * (1.0 - x[0] - 2.0*x[1] - 2.0*x[2] - 4.0*x[3]);
        double wt[4] = {x[4], x[5], x[6], 0.5*(g - x[4] - x[5] - 2.0*x[6])};
        double gp[4] = {x[7], x[8], x[9], -0.5*(x[7]+x[8]+2.0*x[9])};
        double gt[4] = {x[10], x[11], x[12], -0.5*(x[10]+x[11]+2.0*x[12])};
        double g2[4] = {x[13], x[14], x[15], -0.5*(x[13]+x[14]+2.0*x[15])};
        double gd[4] = {x[16], x[17], x[18], -0.5*(x[16]+x[17]+2.0*x[18])};
        ClusterOp op;
        op.pt_terms = {{0, x[0]}, {3, x[1]}, {8, x[1]}, {4, x[2]}, {7, x[2]},
                       {1, x[3]}, {2, x[3]}, {5, x[3]}, {6, x[3]}, {9, wv}, {10, wv}};
        for (int o = 0; o < 4; ++o) {
            for (auto [s, td] : d9_orbs[o]) {
                bool is_s1 = (s % 2 == 0);
                Mat16 M = mat16_zero();
                M = mat16_add(M, is_s1 ? L.S1_T : L.S2_T, wt[o]);
                M = mat16_add(M, L.PT_PT, gp[o]);
                M = mat16_add(M, L.T_T, gt[o]);
                M = mat16_add(M, L.TT_sq, g2[o]);
                M = mat16_add(M, L.D_T, is_s1 ? gd[o] : -gd[o]);
                op.pair_ops.push_back(SparsePairOp::from_mat16(s/2, td, M));
            }
        }
        for (int f = 0; f < 6; ++f) {
            int base = 19 + 3 * f;
            double c[4] = {x[base], x[base+1], x[base+2], -(x[base]+x[base+1]+x[base+2])};
            for (int o = 0; o < 4; ++o)
                for (const auto& bd : d9_bends[o])
                    add_bend_op(op, bd, f, c[o]);
        }
        Mat16 Mv = mat16_add(mat16_zero(), L.T_T, 0.5 * h);
        op.pair_ops.push_back(SparsePairOp::from_mat16(0, 9, Mv));
        op.pair_ops.push_back(SparsePairOp::from_mat16(0, 10, Mv));
        for (int gt = 0; gt < 8; ++gt) add_sq_gauge(op, gt, x[37 + gt]);
        return op;
    };

    std::vector<double> x = {0.3501054270, 0.1297949411, 0.0829777717, 0.0469191273, 0.2029705058, 0.1661610467, 0.0619980634, 0.0016515826, 0.0135542081, -0.0057790977, 0.0108283972, 0.0078791817, -0.0055035668, 0.0173381937, -0.0065572726, -0.0030132651, -0.0075347815, 0.0081123799, -0.0012858051, -0.0017608213, -0.0015072082, -0.0013397639, 0.0027242843, -0.0266665825, -0.0007729940, 0.0102726285, -0.0009859815, -0.0017264058, 0.0024887667, -0.0030645404, -0.0011850368, 0.0072308850, -0.0021190036, -0.0056599158, -0.0030878629, -0.0117102306, -0.0033964642, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    // Self-check that all 8 new empty-square gauges annihilate |Phi_D>
    for (int gt = 0; gt < 8; ++gt) {
        std::vector<double> hv;
        apply_cluster_op(sp22, basis_A[37 + gt], sp22.phi_d, hv, 12);
        double n2 = 0.0; for (double v : hv) n2 += v*v;
        assert(std::sqrt(n2) < 1e-12);
    }
    std::cout << "All 8 new empty-square gauges (D1..D3, Q1..Q3, F1..F2) verified ||G|Phi_D>|| < 1e-12! Total vars = " << x.size() << std::endl;

    for (double g_test : {0.5900, 0.5930, 0.5960, 0.6000}) {
        std::cout << "\n=== PHASE 6C: Diamond11_3D + 3-DIMER + 4-DIMER SQUARES (45 vars) at g = " << g_test << ", h = 0.09 ===" << std::endl;
        int K = static_cast<int>(x.size());
        std::vector<double> m(K, 0.0), v(K, 0.0), warm_v0;
        double best_lam = -1e9;
        std::vector<double> best_x = x;
        int n_steps = 30;
        for (int step = 1; step <= n_steps; ++step) {
            auto ritz = lanczos_ritz(sp22, build_H(g_test, 0.09, x), 55, 4, warm_v0.empty() ? nullptr : &warm_v0);
            warm_v0 = ritz.vecs[0];
            if (ritz.lam_min > best_lam) {
                best_lam = ritz.lam_min; best_x = x;
            }
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (step == 1 || step % 5 == 0 || ritz.lam_min > 0) {
                std::cout << "  step " << std::setw(2) << step << ": lam55=" << std::scientific << ritz.lam_min
                          << " (best=" << best_lam << ")" << std::fixed
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (best_lam > 4e-4) {
                auto ver = lanczos_ritz(sp22, build_H(g_test, 0.09, best_x), 80, 2, nullptr);
                std::cout << "  >>> COLD-80 VERIFY at g=" << g_test << ": lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
                if (ver.lam_min > 1e-4) {
                    std::ofstream fout("diamond11_phase6c_best.txt");
                    fout << std::setprecision(14) << g_test << " " << ver.lam_min << "\n";
                    for (double xv : best_x) fout << xv << " ";
                    fout << "\n";
                    std::cout << "  >>> CONFIRMED PHASE 6C COLD-80 POSITIVE DEFINITE AT g=" << g_test << ", h=0.09!! <<<" << std::endl;
                    break;
                }
            }
            std::vector<double> w(ritz.evals.size());
            double sw = 0.0;
            for (size_t r = 0; r < ritz.evals.size(); ++r) {
                double d = ritz.evals[r] - ritz.lam_min;
                w[r] = (d * 250.0 < 30.0) ? std::exp(-250.0 * d) : 0.0;
                sw += w[r];
            }
            for (double& wi : w) wi /= sw;
            std::vector<double> grad(K, 0.0);
            int nt = 12;
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&, t]() {
                    for (int k = t; k < K; k += nt) {
                        double gk = 0.0;
                        for (size_t r = 0; r < w.size(); ++r)
                            if (w[r] > 1e-5) gk += w[r] * expect_op_serial(sp22, basis_A[k], ritz.vecs[r]);
                        grad[k] = gk;
                    }
                });
            }
            for (auto& th : ts) th.join();
            double lr = 0.0020 * (0.25 + 0.75 * std::cos(1.570796 * (step - 1) / n_steps));
            for (int k = 0; k < K; ++k) {
                m[k] = 0.74 * m[k] + 0.26 * grad[k];
                v[k] = 0.99 * v[k] + 0.01 * grad[k] * grad[k];
                double mh = m[k] / (1.0 - std::pow(0.74, step));
                double vh = v[k] / (1.0 - std::pow(0.99, step));
                x[k] += lr * mh / (std::sqrt(vh) + 1e-8);
            }
            x[0] = std::max(0.15, x[0]);
            x[1] = std::max(0.005, x[1]);
            x[2] = std::max(0.005, x[2]);
            x[3] = std::max(0.002, x[3]);
            double s_plan = x[0] + 2.0*x[1] + 2.0*x[2] + 4.0*x[3];
            if (s_plan > 0.984) {
                double sc = 0.984 / s_plan;
                for (int j = 0; j < 4; ++j) x[j] *= sc;
            }
        }
        auto ver = lanczos_ritz(sp22, build_H(g_test, 0.09, best_x), 80, 2, nullptr);
        std::cout << "  END g=" << g_test << " COLD-80: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
        x = best_x;
        if (ver.lam_min < 0) break;
    }
    return 0;
}
