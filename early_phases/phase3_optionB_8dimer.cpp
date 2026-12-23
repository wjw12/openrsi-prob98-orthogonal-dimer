// Problem 98 (frontier-ortho-dimer-3d) Phase-3 Option B Oracle (C++20, Apple Silicon)
// Fast exact S^z = 0 (dim = 12,870) sparse Lanczos + subgradient oracle for:
//   - 8-dimer 2x2x2 3D bilayer plaquette (16 spins: 4 dimers in layer z + 4 dimers in layer z+1)
//     containing BOTH closed 4-dimer planar squares AND 4 vertical J'' bonds in ONE Hilbert space!
//   - 8-dimer planar Shastry-Sutherland cluster (16 spins: 2x2 plaquette + 4 surrounding dimers)
//   - 3-dimer vertical chain C_V (6 spins)
//
// Exact SU(2) invariance guarantees: lambda_min(H |_{S^z=0}) == lambda_min(H_full) identically!
// Compile: clang++ -O3 -std=c++20 -march=native phase3_optionB_8dimer.cpp -o phase3_optionB_8dimer
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

struct SparseTerm {
    std::vector<std::pair<int, int>> bonds; // (i, j) pairs for S_i . S_j
    double scale = 1.0;
};

struct Sz0Space {
    int n_spins;
    std::vector<uint32_t> states;
    std::vector<int> state_to_idx; // direct lookup table of size 1 << n_spins

    explicit Sz0Space(int n) : n_spins(n), state_to_idx(1u << n, -1) {
        int half = n / 2;
        for (uint32_t s = 0; s < (1u << n); ++s) {
            if (__builtin_popcount(s) == half) {
                state_to_idx[s] = static_cast<int>(states.size());
                states.push_back(s);
            }
        }
    }
};

// Apply linear combination of S_i . S_j + const * I + P_T_a P_T_b terms
struct SpinOp {
    // Pairwise S_i . S_j coefficients (i < j)
    std::vector<std::tuple<int, int, double>> pair_terms;
    // Constant shift
    double const_shift = 0.0;
    // 2-dimer P_{T,a} P_{T,b} terms: (a1, a2, b1, b2, coeff)
    std::vector<std::tuple<int, int, int, int, double>> ptpt_terms;

    void add_sdot(int i, int j, double c) {
        if (i > j) std::swap(i, j);
        pair_terms.emplace_back(i, j, c);
    }
    void add_pt(int a1, int a2, double c) {
        add_sdot(a1, a2, c);
        const_shift += 0.75 * c;
    }
    void add_tdot(int a1, int a2, int b1, int b2, double c) {
        add_sdot(a1, b1, c);
        add_sdot(a1, b2, c);
        add_sdot(a2, b1, c);
        add_sdot(a2, b2, c);
    }
    void add_tri(int apex, int b1, int b2, double c) {
        add_sdot(apex, b1, c);
        add_sdot(apex, b2, c);
    }
    void add_ptpt(int a1, int a2, int b1, int b2, double c) {
        ptpt_terms.emplace_back(a1, a2, b1, b2, c);
    }
};

// Fast matrix-vector product y = H * x in S^z = 0 space
static void apply_op(const Sz0Space& sp, const SpinOp& op, const std::vector<double>& x, std::vector<double>& y) {
    const int dim = static_cast<int>(sp.states.size());
    y.assign(dim, 0.0);
    // Merge duplicate pair_terms for speed
    double diag_const = op.const_shift;
    for (int k = 0; k < dim; ++k) y[k] = diag_const * x[k];

    for (const auto& [i, j, c] : op.pair_terms) {
        if (std::abs(c) < 1e-15) continue;
        uint32_t mi = 1u << i, mj = 1u << j, mij = mi | mj;
        double c_same = 0.25 * c, c_diff = -0.25 * c, c_flip = 0.5 * c;
        for (int k = 0; k < dim; ++k) {
            uint32_t s = sp.states[k];
            bool bi = (s & mi) != 0, bj = (s & mj) != 0;
            if (bi == bj) {
                y[k] += c_same * x[k];
            } else {
                y[k] += c_diff * x[k];
                int k2 = sp.state_to_idx[s ^ mij];
                y[k2] += c_flip * x[k];
            }
        }
    }

    // Apply P_{T,a} P_{T,b}: on dimer (a1,a2), P_T = 1 if same spin, or (|ud>+|du>)/2 if opposite
    for (const auto& [a1, a2, b1, b2, c] : op.ptpt_terms) {
        if (std::abs(c) < 1e-15) continue;
        uint32_t ma1 = 1u << a1, ma2 = 1u << a2, ma = ma1 | ma2;
        uint32_t mb1 = 1u << b1, mb2 = 1u << b2, mb = mb1 | mb2;
        for (int k = 0; k < dim; ++k) {
            uint32_t s = sp.states[k];
            double xk = x[k];
            if (std::abs(xk) < 1e-18) continue;
            bool same_a = (((s & ma1) != 0) == ((s & ma2) != 0));
            bool same_b = (((s & mb1) != 0) == ((s & mb2) != 0));
            if (same_a && same_b) {
                y[k] += c * xk;
            } else if (same_a && !same_b) {
                y[k] += 0.5 * c * xk;
                y[sp.state_to_idx[s ^ mb]] += 0.5 * c * xk;
            } else if (!same_a && same_b) {
                y[k] += 0.5 * c * xk;
                y[sp.state_to_idx[s ^ ma]] += 0.5 * c * xk;
            } else {
                double q = 0.25 * c * xk;
                y[k] += q;
                y[sp.state_to_idx[s ^ ma]] += q;
                y[sp.state_to_idx[s ^ mb]] += q;
                y[sp.state_to_idx[s ^ ma ^ mb]] += q;
            }
        }
    }
}

// Compute lowest eigenvalue in S^z=0 ORTHOGONAL to the exact dimer-singlet product state |Phi_D>
static double lanczos_min_eig_orth_dimer(const Sz0Space& sp, const SpinOp& op, int n_dimers, int max_iter = 45) {
    const int dim = static_cast<int>(sp.states.size());
    // Construct exact dimer-singlet product vector |Phi_D> in S^z=0:
    // Each dimer (2a, 2a+1) is (|10> - |01>)/sqrt(2)
    std::vector<double> phi_d(dim, 0.0);
    double inv_norm = std::pow(2.0, -0.5 * n_dimers);
    for (int k = 0; k < dim; ++k) {
        uint32_t s = sp.states[k];
        bool ok = true;
        int sign = 1;
        for (int a = 0; a < n_dimers; ++a) {
            int b1 = (s >> (2 * a)) & 1;
            int b2 = (s >> (2 * a + 1)) & 1;
            if (b1 == b2) { ok = false; break; }
            if (b1 == 0) sign = -sign;
        }
        if (ok) phi_d[k] = sign * inv_norm;
    }

    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return s;
    };

    // Deterministic start vector orthogonal to |Phi_D>
    std::vector<double> q0(dim);
    uint64_t rng = 123456789ULL;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
    }
    double ov0 = dot(q0, phi_d);
    for (int i = 0; i < dim; ++i) q0[i] -= ov0 * phi_d[i];
    double n0 = std::sqrt(dot(q0, q0));
    for (double& v : q0) v /= n0;

    std::vector<std::vector<double>> qs;
    qs.reserve(max_iter + 1);
    qs.push_back(std::move(q0));
    std::vector<double> alphas, betas;
    std::vector<double> w(dim);

    for (int it = 0; it < max_iter; ++it) {
        apply_op(sp, op, qs.back(), w);
        // Project out |Phi_D>
        double ovd = dot(w, phi_d);
        for (int i = 0; i < dim; ++i) w[i] -= ovd * phi_d[i];
        double a = dot(qs.back(), w);
        alphas.push_back(a);
        for (int i = 0; i < dim; ++i) w[i] -= a * qs.back()[i];
        if (it > 0) {
            double bp = betas.back();
            for (int i = 0; i < dim; ++i) w[i] -= bp * qs[it - 1][i];
        }
        // Full reorthogonalization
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

    // Bisection on Sturm sequence of symmetric tridiagonal matrix for exact min eigenvalue!
    int m = static_cast<int>(alphas.size());
    double lo = -100.0, hi = 100.0;
    auto count_le = [&](double x) {
        int cnt = 0;
        double d = alphas[0] - x;
        if (d <= 0.0) ++cnt;
        for (int i = 1; i < m; ++i) {
            double b2 = betas[i - 1] * betas[i - 1];
            d = (alphas[i] - x) - b2 / (std::abs(d) < 1e-30 ? (d < 0 ? -1e-30 : 1e-30) : d);
            if (d <= 0.0) ++cnt;
        }
        return cnt;
    };
    for (int iter = 0; iter < 65; ++iter) {
        double mid = 0.5 * (lo + hi);
        if (count_le(mid) >= 1) hi = mid;
        else lo = mid;
    }
    return 0.5 * (lo + hi);
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    Sz0Space sp16(16);
    std::cout << "Built 8-dimer (16-spin) S^z=0 space: dim = " << sp16.states.size() << std::endl;

    // 1. Test standalone 8-dimer 2x2x2 3D bilayer plaquette:
    //    Layer z (dimers 0,1,2,3 around a closed 4-dimer Shastry-Sutherland square):
    //      0=(0,1), 1=(2,3), 2=(4,5), 3=(6,7)
    //      4 triangles: S_1.T_1, S_3.T_2, S_5.T_3, S_7.T_0  (each dimer has 1 triangle -> 1/2 of 2D J' bonds!)
    //    Layer z+1 (dimers 4,5,6,7 directly above 0,1,2,3, rotated 90 deg):
    //      4=(8,9) above 0, 5=(10,11) above 1, 6=(12,13) above 2, 7=(14,15) above 3
    //      4 triangles (reversed orientation in adjacent layer): S_8.T_7, S_10.T_4, S_12.T_5, S_14.T_6
    //    Vertical J'' bonds: (0,4), (1,5), (2,6), (3,7) -> 4 vertical bonds on 8 dimers (= 1/2 per dimer;
    //      in 3D lattice there is 1 vertical bond per dimer, so in a pure 2x2x2 tiling each dimer sits in
    //      4 copies -> each dimer gets w_J = 1/4, each planar triangle gets 1/2, each vertical bond gets 1/2!)
    //    WAIT: Check exact tiling of 2x2x2 bilayer plaquettes over ALL empty square plaquettes (x,y,z):
    //      - Each layer has N_d/2 empty squares (Wait: Shastry-Sutherland has 2 dimers per unit cell = 1 empty square per 2 dimers -> N_d/2 empty squares per layer!)
    //      - Actually every dimer borders 2 empty squares in its layer, AND lies in 2 bilayers (z-1,z) and (z,z+1) => each dimer appears in 4 copies of 2x2x2!
    //      - Each planar triangle lies inside 1 empty square (actually every J' bond is an edge of 1 empty square!) and in 2 bilayers => appears in 2 copies!
    //      - Each vertical J'' pair (a, a_up) borders 2 empty squares => appears in 2 copies!
    //      => Multiplying by 4 so each dimer has nominal P_T weight = 1:
    //         H_{2x2x2} = sum_{a=0..7} (1/4) P_{T,a} + (g/2) * (8 planar triangles) + (h/2) * (4 vertical J'' bonds)
    //      (Equivalently multiply by 4: sum P_{T,a} + 2*g*(8 triangles) + 2*h*(4 vertical) — wait!
    //       Check bond counts per dimer: 8 dimers * (1/4) = 2 P_T; 8 triangles * (1/2) = 4 triangles = 2 triangles/dimer!
    //       4 vertical bonds * (1/2) = 2 vertical bonds = 1 vertical bond/dimer! EXACT 1-to-1 MATCH TO FULL 3D LATTICE!!)
    //
    //    WAIT A SECOND! Check that!
    //    In H_{2x2x2} = sum_{a=0..7} (1/4) P_{T,a} + (g/2) sum_{8 tris} + (h/2) sum_{4 vert}:
    //      - Total P_T weight = 8 * (1/4) = 2  (for 2 dimers/plaquette!)
    //      - Total planar triangles = 8 * (1/2) = 4 (which is 2 triangles per dimer = EXACT!)
    //      - Total vertical J'' pairs = 4 * (1/2) = 2 (which is 1 vertical pair per dimer = EXACT!)
    //    Let's test this EXACT 2x2x2 3D bilayer plaquette at h=0.00 and h=0.09 right now!

    auto make_2x2x2_op = [](double g, double h) {
        SpinOp op;
        for (int a = 0; a < 8; ++a) op.add_pt(2 * a, 2 * a + 1, 0.25);
        // Layer z triangles (0->1->2->3->0)
        op.add_tri(1, 2, 3, 0.5 * g);
        op.add_tri(3, 4, 5, 0.5 * g);
        op.add_tri(5, 6, 7, 0.5 * g);
        op.add_tri(7, 0, 1, 0.5 * g);
        // Layer z+1 triangles (rotated 90 deg: 4->7->6->5->4)
        op.add_tri(8, 14, 15, 0.5 * g);
        op.add_tri(14, 12, 13, 0.5 * g);
        op.add_tri(12, 10, 11, 0.5 * g);
        op.add_tri(10, 8, 9, 0.5 * g);
        // Vertical J'' bonds: (0,4), (1,5), (2,6), (3,7)
        for (int a = 0; a < 4; ++a) {
            int b = a + 4;
            op.add_tdot(2 * a, 2 * a + 1, 2 * b, 2 * b + 1, 0.5 * h);
        }
        return op;
    };

    for (double h : {0.0, 0.09}) {
        double lo = 0.30, hi = 0.70;
        for (int it = 0; it < 16; ++it) {
            double mid = 0.5 * (lo + hi);
            double lam = lanczos_min_eig_orth_dimer(sp16, make_2x2x2_op(mid, h), 8, 50);
            if (lam >= -1e-7) lo = mid;
            else hi = mid;
        }
        std::cout << std::fixed << std::setprecision(6)
                  << "Pure 2x2x2 3D bilayer (8-dimer, ZERO gauges): h=" << h << " -> g_max = " << lo << std::endl;
    }

    // 2. Test 8-dimer planar Shastry-Sutherland cluster (2x2 square plaquette {0,1,2,3}
    //    + 4 outer orthogonal dimers {4,5,6,7} attached to the 4 outer spins of {0,1,2,3}!)
    //    Inner dimers 0,1,2,3 each have ALL 4 of their triangles inside the cluster!
    //    Specifically:
    //      Inner ring: 0=(0,1), 1=(2,3), 2=(4,5), 3=(6,7)
    //      4 inner triangles (ring): S_1.T_1, S_3.T_2, S_5.T_3, S_7.T_0
    //      4 outer dimers: 4=(8,9), 5=(10,11), 6=(12,13), 7=(14,15)
    //      4 outer triangles (inner spin -> outer dimer):
    //        S_0.T_4, S_2.T_5, S_4.T_6, S_6.T_7
    //      4 more triangles (outer spin -> inner dimer, completing all 4 triangles of inner dimers!):
    //        S_8.T_3, S_10.T_0, S_12.T_1, S_14.T_2
    //    Exact tiling over all N_d/2 empty squares:
    //      Each dimer appears 2 times as inner, 2 times as outer => w_in + w_out = 0.5 per dimer (total 2*(w_in+w_out)=1)!
    //      Wait: there are N_d/2 empty squares, so sum_{squares} [w_in sum_{inner 4} + w_out sum_{outer 4}]
    //      gives each dimer weight 2*w_in + 2*w_out = 1 => w_in + w_out = 0.5!
    //      And the 4 inner ring triangles each appear 1 time (in their own empty square) => weight 1.0!
    //      The 8 outer triangles (4 inner->outer + 4 outer->inner) each appear in 2 empty squares? Wait:
    //      Total triangles per empty square = 2 * (N_d / (N_d/2)) = 4 triangles per empty square!
    //      So assigning weight (1 - 2*alpha) to the 4 inner triangles and alpha to the 8 outer triangles
    //      gives total triangle weight 4*(1-2*alpha) + 8*alpha = 4 triangles per empty square = EXACT!
    auto make_8dimer_planar = [](double g, double w_in, double alpha_out) {
        double w_out = 0.5 - w_in;
        SpinOp op;
        for (int a = 0; a < 4; ++a) op.add_pt(2 * a, 2 * a + 1, w_in);
        for (int a = 4; a < 8; ++a) op.add_pt(2 * a, 2 * a + 1, w_out);
        double w_ring = (1.0 - 2.0 * alpha_out) * g;
        double w_wing = alpha_out * g;
        // 4 inner ring triangles
        op.add_tri(1, 2, 3, w_ring);
        op.add_tri(3, 4, 5, w_ring);
        op.add_tri(5, 6, 7, w_ring);
        op.add_tri(7, 0, 1, w_ring);
        // 4 inner->outer triangles
        op.add_tri(0, 8, 9, w_wing);
        op.add_tri(2, 10, 11, w_wing);
        op.add_tri(4, 12, 13, w_wing);
        op.add_tri(6, 14, 15, w_wing);
        // 4 outer->inner triangles
        op.add_tri(8, 6, 7, w_wing);
        op.add_tri(10, 0, 1, w_wing);
        op.add_tri(12, 2, 3, w_wing);
        op.add_tri(14, 4, 5, w_wing);
        return op;
    };

    double best_g_planar = 0.0, best_wi = 0.25, best_ao = 0.25;
    for (double wi : {0.32, 0.36, 0.40, 0.44}) {
        for (double ao : {0.20, 0.28, 0.35}) {
            double lo = 0.50, hi = 0.72;
            for (int it = 0; it < 14; ++it) {
                double mid = 0.5 * (lo + hi);
                double lam = lanczos_min_eig_orth_dimer(sp16, make_8dimer_planar(mid, wi, ao), 8, 50);
                if (lam >= -1e-7) lo = mid;
                else hi = mid;
            }
            if (lo > best_g_planar) {
                best_g_planar = lo;
                best_wi = wi;
                best_ao = ao;
            }
        }
    }
    std::cout << "8-dimer planar (2D, h=0, 2-param scan): g_max = " << best_g_planar
              << " (at w_in=" << best_wi << ", alpha_out=" << best_ao << ")" << std::endl;

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Total C++20 runtime: " << std::setprecision(2) << dt << "s" << std::endl;
    return 0;
}
