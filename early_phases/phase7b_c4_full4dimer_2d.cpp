// Problem 98 Phase 7B: FULL ~550-dim C4-traceless SU(2)-invariant 4-dimer overlap gauge
// on C_diamond9 (9 dimers = 18 spins, dim_Sz0 = 48,620)!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread phase7b_c4_full4dimer_2d.cpp -o phase7b_c4_full4dimer_2d
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>

using Mat256 = std::array<std::array<double, 256>, 256>;

static Mat256 mat256_zero() {
    Mat256 M{};
    for (auto& r : M) r.fill(0.0);
    return M;
}

static Mat256 mat256_sdot(int u, int v) {
    Mat256 M = mat256_zero();
    int mu = 1 << u, mv = 1 << v, muv = mu | mv;
    for (int s = 0; s < 256; ++s) {
        bool bu = (s & mu) != 0, bv = (s & mv) != 0;
        if (bu == bv) M[s][s] = 0.25;
        else { M[s][s] = -0.25; M[s ^ muv][s] = 0.5; }
    }
    return M;
}

struct SU2Projector8 {
    // U[row][col], row = 0..255 in (S, M, alpha) order, col = 0..255 in computational basis
    Mat256 U{};
    std::array<int, 5> mults = {14, 28, 20, 7, 1};
    std::array<int, 5> offsets{};
    std::array<int, 256> r90{}, r180{}, r270{};

    void load(const std::string& path) {
        std::ifstream fin(path, std::ios::binary);
        assert(fin.good());
        for (int i = 0; i < 256; ++i)
            fin.read(reinterpret_cast<char*>(U[i].data()), 256 * sizeof(double));
        int pos = 0;
        for (int S = 0; S < 5; ++S) {
            offsets[S] = pos;
            pos += (2 * S + 1) * mults[S];
        }
        assert(pos == 256);

        // Build exact C4 rotation permutation R90:
        //   new slot 0 <- old slot 1 (flip 0)
        //   new slot 1 <- old slot 2 (flip 1)
        //   new slot 2 <- old slot 3 (flip 0)
        //   new slot 3 <- old slot 0 (flip 1)
        int src_slot[4] = {1, 2, 3, 0};
        int src_flip[4] = {0, 1, 0, 1};
        for (int s = 0; s < 256; ++s) {
            int ns = 0;
            for (int d = 0; d < 4; ++d) {
                int od = src_slot[d];
                int b0 = (s >> (2 * od)) & 1;
                int b1 = (s >> (2 * od + 1)) & 1;
                if (src_flip[d]) std::swap(b0, b1);
                if (b0) ns |= (1 << (2 * d));
                if (b1) ns |= (1 << (2 * d + 1));
            }
            r90[s] = ns;
        }
        for (int s = 0; s < 256; ++s) r180[s] = r90[r90[s]];
        for (int s = 0; s < 256; ++s) r270[s] = r90[r180[s]];
        for (int s = 0; s < 256; ++s) assert(r90[r270[s]] == s);
    }

    // Project ANY 256x256 matrix M onto:
    //   1. Symmetric
    //   2. Exact SU(2)-invariant (averaged over M = -S..S in each spin block)
    //   3. Annihilates |Phi_D>_4 (row/col 0 of S=0 block = 0)
    //   4. Exact C4-traceless: O + R90(O) + R180(O) + R270(O) = 0
    Mat256 project_gauge(const Mat256& Min) const {
        // Step 1: Symmetrize + C4-traceless first
        Mat256 M = mat256_zero();
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j) {
                double sym = 0.5 * (Min[i][j] + Min[j][i]);
                double avg = 0.25 * (sym + 0.5*(Min[r90[i]][r90[j]] + Min[r90[j]][r90[i]])
                                         + 0.5*(Min[r180[i]][r180[j]] + Min[r180[j]][r180[i]])
                                         + 0.5*(Min[r270[i]][r270[j]] + Min[r270[j]][r270[i]]));
                M[i][j] = sym - avg;
            }
        // Step 2: Project onto exact SU(2) commutant + zero |Phi_D>_4 (row/col 0 of S=0)
        // Compute tmp = U * M (256 x 256)
        Mat256 tmp = mat256_zero();
        for (int i = 0; i < 256; ++i)
            for (int k = 0; k < 256; ++k) {
                double uik = U[i][k];
                if (std::abs(uik) < 1e-16) continue;
                for (int j = 0; j < 256; ++j) tmp[i][j] += uik * M[k][j];
            }
        // For each S, compute O_S = (1/(2S+1)) sum_m U_{S,m} M U_{S,m}^T, then reconstruct
        Mat256 Mout = mat256_zero();
        for (int S = 0; S < 5; ++S) {
            int mult = mults[S];
            int nM = 2 * S + 1;
            std::vector<double> OS(mult * mult, 0.0);
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                for (int a = 0; a < mult; ++a)
                    for (int b = a; b < mult; ++b) {
                        double val = 0.0;
                        for (int k = 0; k < 256; ++k) val += tmp[r0 + a][k] * U[r0 + b][k];
                        OS[a * mult + b] += val;
                    }
            }
            for (int a = 0; a < mult; ++a)
                for (int b = a; b < mult; ++b) {
                    double v = OS[a * mult + b] / nM;
                    OS[a * mult + b] = OS[b * mult + a] = v;
                }
            if (S == 0) {
                // Enforce O |Phi_D>_4 = 0!
                for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            }
            // Reconstruct U_{S,m}^T * OS * U_{S,m}
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                // B[a][j] = sum_b OS[a][b] U[r0+b][j]
                std::vector<double> B(mult * 256, 0.0);
                for (int a = 0; a < mult; ++a)
                    for (int b = 0; b < mult; ++b) {
                        double oab = OS[a * mult + b];
                        if (std::abs(oab) < 1e-16) continue;
                        for (int j = 0; j < 256; ++j) B[a * 256 + j] += oab * U[r0 + b][j];
                    }
                for (int i = 0; i < 256; ++i)
                    for (int a = 0; a < mult; ++a) {
                        double uai = U[r0 + a][i];
                        if (std::abs(uai) < 1e-16) continue;
                        for (int j = 0; j < 256; ++j) Mout[i][j] += uai * B[a * 256 + j];
                    }
            }
        }
        // Final C4-traceless cleanup (commutes with SU(2), just removes 1e-15 drift)
        Mat256 Mfin = mat256_zero();
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j) {
                double sym = 0.5 * (Mout[i][j] + Mout[j][i]);
                double avg = 0.25 * (sym + 0.5*(Mout[r90[i]][r90[j]] + Mout[r90[j]][r90[i]])
                                         + 0.5*(Mout[r180[i]][r180[j]] + Mout[r180[j]][r180[i]])
                                         + 0.5*(Mout[r270[i]][r270[j]] + Mout[r270[j]][r270[i]]));
                Mfin[i][j] = sym - avg;
            }
        return Mfin;
    }
};

struct Sz0Space {
    int n_spins;
    std::vector<uint32_t> states;
    std::vector<int> state_to_idx;
    std::vector<double> phi_d;

    explicit Sz0Space(int n) : n_spins(n), state_to_idx(1u << n, -1) {
        int half = n / 2;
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

struct SquareEmbed {
    std::array<int, 8> bit_pos{};
    uint32_t mask_clear = 0;
    std::array<uint32_t, 256> scatter{};

    void init(const std::array<std::pair<int, int>, 4>& sq) {
        uint32_t m = 0;
        for (int d = 0; d < 4; ++d) {
            int dim_id = sq[d].first;
            int flip = sq[d].second;
            bit_pos[2 * d]     = 2 * dim_id + (flip ? 1 : 0);
            bit_pos[2 * d + 1] = 2 * dim_id + (flip ? 0 : 1);
            m |= (1u << bit_pos[2 * d]) | (1u << bit_pos[2 * d + 1]);
        }
        mask_clear = ~m;
        for (int p = 0; p < 256; ++p) {
            uint32_t v = 0;
            for (int b = 0; b < 8; ++b)
                if ((p >> b) & 1) v |= (1u << bit_pos[b]);
            scatter[p] = v;
        }
    }
    inline int extract(uint32_t s) const {
        int p = 0;
        for (int b = 0; b < 8; ++b) p |= (((s >> bit_pos[b]) & 1) << b);
        return p;
    }
};

struct SparseMat256 {
    std::array<std::vector<std::pair<int, double>>, 256> rows;
    static SparseMat256 from_dense(const Mat256& M) {
        SparseMat256 sm;
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j)
                if (std::abs(M[i][j]) > 1e-13)
                    sm.rows[i].emplace_back(j, M[i][j]);
        return sm;
    }
};

static void apply_4sq(const Sz0Space& sp, const std::array<SquareEmbed, 4>& sqs,
                      const SparseMat256& sm, const std::vector<double>& x,
                      std::vector<double>& y, int n_threads = 12) {
    const int dim = static_cast<int>(sp.states.size());
    y.assign(dim, 0.0);
    std::vector<std::thread> ts;
    int chunk = (dim + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int lo = t * chunk, hi = std::min(dim, lo + chunk);
        if (lo >= hi) break;
        ts.emplace_back([&, lo, hi]() {
            for (int k = lo; k < hi; ++k) {
                uint32_t s = sp.states[k];
                double acc = 0.0;
                for (int q = 0; q < 4; ++q) {
                    int p = sqs[q].extract(s);
                    uint32_t base = s & sqs[q].mask_clear;
                    for (const auto& [col, val] : sm.rows[p])
                        acc += val * x[sp.state_to_idx[base | sqs[q].scatter[col]]];
                }
                y[k] = acc;
            }
        });
    }
    for (auto& th : ts) th.join();
}

static Mat256 partial_trace_4sq(const Sz0Space& sp, const std::array<SquareEmbed, 4>& sqs,
                                const std::vector<double>& v, int n_threads = 12) {
    // Compute rho[p][q] = sum_{sq} sum_env v(p, env) * v(q, env) ONLY for popcount(p) == popcount(q)!
    static std::array<std::vector<int>, 9> pop_states;
    static bool inited = false;
    if (!inited) {
        for (int p = 0; p < 256; ++p) pop_states[__builtin_popcount(p)].push_back(p);
        inited = true;
    }
    const int dim = static_cast<int>(sp.states.size());
    std::vector<Mat256> locals(n_threads, mat256_zero());
    std::vector<std::thread> ts;
    int chunk = (dim + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int lo = t * chunk, hi = std::min(dim, lo + chunk);
        if (lo >= hi) break;
        ts.emplace_back([&, t, lo, hi]() {
            auto& R = locals[t];
            for (int k = lo; k < hi; ++k) {
                double vk = v[k];
                if (std::abs(vk) < 1e-16) continue;
                uint32_t s = sp.states[k];
                for (int q = 0; q < 4; ++q) {
                    int p = sqs[q].extract(s);
                    int pc = __builtin_popcount(p);
                    uint32_t base = s & sqs[q].mask_clear;
                    for (int p2 : pop_states[pc]) {
                        int k2 = sp.state_to_idx[base | sqs[q].scatter[p2]];
                        R[p][p2] += vk * v[k2];
                    }
                }
            }
        });
    }
    for (auto& th : ts) th.join();
    Mat256 R = mat256_zero();
    for (int t = 0; t < n_threads; ++t)
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j)
                R[i][j] += locals[t][i][j];
    return R;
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
                A[p][p] = app - t * apq; A[q][q] = aqq + t * apq;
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

static RitzResult lanczos_4sq(const Sz0Space& sp, const std::array<SquareEmbed, 4>& sqs,
                              const SparseMat256& sm, int max_iter = 55, int n_keep = 6,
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
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.05 * q0[i];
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
        apply_4sq(sp, sqs, sm, qs.back(), w, 12);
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

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    SU2Projector8 proj;
    proj.load("su2_8spin_U.bin");
    Sz0Space sp18(18);
    std::cout << "Built Sz0Space(18): dim=" << sp18.states.size() << " in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s" << std::endl;

    // 4 canonical empty squares of C_diamond9 (dimers 0..8):
    //   0=(0,0)H, 1=(1,0)V, 2=(1,1)H, 3=(0,1)V, 4=(-1,0)V, 5=(-1,-1)H, 6=(0,-1)V, 7=(-1,1)H, 8=(1,-1)H
    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}}); // Q_NE
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}}); // Q_SW
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}}); // Q_NW
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}}); // Q_SE

    // Canonical square Hamiltonian terms:
    //   H_pt_sq  = 0.25 * PT(slot 0)   (sums to 1.0 * PT(center) across the 4 squares)
    //   H_tri_sq = 0.25 * (S_{0,1}.T_1 + S_{1,1}.T_2 + S_{2,0}.T_3 + S_{3,0}.T_0)
    //              (each triangle on the lattice appears in 4 clusters -> 0.25 * 4 = 1.0!)
    Mat256 H_pt_sq = mat256_sdot(0, 1);
    for (int i = 0; i < 256; ++i) H_pt_sq[i][i] += 0.75;
    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_pt_sq[i][j] *= 0.25;

    Mat256 H_tri_sq = mat256_zero();
    auto add_sdot = [&](int u, int v, double c) {
        Mat256 m = mat256_sdot(u, v);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_tri_sq[i][j] += c * m[i][j];
    };
    add_sdot(1, 2, 0.125); add_sdot(1, 3, 0.125);
    add_sdot(3, 4, 0.125); add_sdot(3, 5, 0.125);
    add_sdot(4, 6, 0.125); add_sdot(4, 7, 0.125);
    add_sdot(6, 0, 0.125); add_sdot(6, 1, 0.125);

    // Verify H_base |Phi_D> = 0
    {
        Mat256 M0 = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) M0[i][j] = H_pt_sq[i][j] + 0.6 * H_tri_sq[i][j];
        std::vector<double> hv;
        apply_4sq(sp18, sqs, SparseMat256::from_dense(M0), sp18.phi_d, hv, 12);
        double n2 = 0.0; for (double v : hv) n2 += v * v;
        std::cout << "Self-check ||H_base |Phi_D>|| = " << std::scientific << std::sqrt(n2) << std::fixed << std::endl;
        assert(std::sqrt(n2) < 1e-12);
    }

    Mat256 O = mat256_zero();
    for (double g_test : {0.615, 0.625, 0.630, 0.640, 0.650, 0.660}) {
        std::cout << "\n=== PHASE 7B (2D C_diamond9 + FULL 550-dim C4-traceless 4-dimer gauge) at g = " << g_test << " ===" << std::endl;
        Mat256 M_adam = mat256_zero(), V_adam = mat256_zero();
        std::vector<double> warm_v0;
        double best_lam = -1e9;
        Mat256 best_O = O;
        int n_steps = 150;
        for (int step = 1; step <= n_steps; ++step) {
            Mat256 Mtot = mat256_zero();
            for (int i = 0; i < 256; ++i)
                for (int j = 0; j < 256; ++j)
                    Mtot[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + O[i][j];
            auto ritz = lanczos_4sq(sp18, sqs, SparseMat256::from_dense(Mtot), 45, 6, warm_v0.empty() ? nullptr : &warm_v0);
            warm_v0 = ritz.vecs[0];
            if (ritz.lam_min > best_lam) { best_lam = ritz.lam_min; best_O = O; }
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (step == 1 || step % 10 == 0 || ritz.lam_min > 0) {
                std::cout << "  step " << std::setw(2) << step << ": lam45=" << std::scientific << ritz.lam_min
                          << " (best=" << best_lam << ")" << std::fixed
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (best_lam > 4e-4) {
                Mat256 Mver = mat256_zero();
                for (int i = 0; i < 256; ++i)
                    for (int j = 0; j < 256; ++j)
                        Mver[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + best_O[i][j];
                auto ver = lanczos_4sq(sp18, sqs, SparseMat256::from_dense(Mver), 70, 2, nullptr);
                std::cout << "  >>> COLD-70 VERIFY at g=" << g_test << ": lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
                if (ver.lam_min > 1e-4) {
                    std::cout << "  >>> CONFIRMED 2D COLD-70 STRICTLY POSITIVE AT g=" << g_test << "!! <<<" << std::endl;
                    O = best_O;
                    break;
                }
            }
            // Weighted partial trace gradient
            std::vector<double> w(ritz.evals.size());
            double sw = 0.0;
            for (size_t r = 0; r < ritz.evals.size(); ++r) {
                double d = ritz.evals[r] - ritz.lam_min;
                w[r] = (d * 180.0 < 30.0) ? std::exp(-180.0 * d) : 0.0;
                sw += w[r];
            }
            for (double& wi : w) wi /= sw;
            Mat256 G_raw = mat256_zero();
            for (size_t r = 0; r < w.size(); ++r) {
                if (w[r] < 1e-4) continue;
                Mat256 rho = partial_trace_4sq(sp18, sqs, ritz.vecs[r], 12);
                for (int i = 0; i < 256; ++i)
                    for (int j = 0; j < 256; ++j)
                        G_raw[i][j] += w[r] * rho[i][j];
            }
            Mat256 G = proj.project_gauge(G_raw);
            double lr = 0.012 * (0.25 + 0.75 * std::cos(1.570796 * (step - 1) / n_steps));
            for (int i = 0; i < 256; ++i) {
                for (int j = 0; j < 256; ++j) {
                    M_adam[i][j] = 0.75 * M_adam[i][j] + 0.25 * G[i][j];
                    V_adam[i][j] = 0.99 * V_adam[i][j] + 0.01 * G[i][j] * G[i][j];
                    double mh = M_adam[i][j] / (1.0 - std::pow(0.75, step));
                    double vh = V_adam[i][j] / (1.0 - std::pow(0.99, step));
                    O[i][j] += lr * mh / (std::sqrt(vh) + 1e-8);
                }
            }
            O = proj.project_gauge(O);
        }
        Mat256 Mver = mat256_zero();
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j)
                Mver[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + best_O[i][j];
        auto ver = lanczos_4sq(sp18, sqs, SparseMat256::from_dense(Mver), 70, 2, nullptr);
        std::cout << "  END g=" << g_test << " COLD-70: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
        O = best_O;
        if (ver.lam_min < 0) break;
    }
    return 0;
}
