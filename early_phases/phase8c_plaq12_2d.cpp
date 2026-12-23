// Problem 98 Phase 8C: 2D Plaq12 (12 dimers = 24 spins, dim_Sz0 = 2,704,156)
// 5 canonical empty squares with FULL 5-square zero-sum SU(2)-invariant 4-dimer gauge (sum_{r=0}^4 O[r] = 0)!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -Wl,-stack_size,0x4000000 phase8c_plaq12_2d.cpp -o phase8c_plaq12_2d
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

static Mat256 mat256_zero() { Mat256 M{}; for (auto& r : M) r.fill(0.0); return M; }
static double mat256_norm2(const Mat256& A) {
    double s = 0.0;
    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) s += A[i][j] * A[i][j];
    return s;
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
    Mat256 U{};
    std::array<int, 5> mults = {14, 28, 20, 7, 1};
    std::array<int, 5> offsets{};
    void load(const std::string& path) {
        std::ifstream fin(path, std::ios::binary);
        assert(fin.good());
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(U[i].data()), 256 * sizeof(double));
        int pos = 0;
        for (int S = 0; S < 5; ++S) { offsets[S] = pos; pos += (2 * S + 1) * mults[S]; }
    }
    Mat256 project_su2(const Mat256& Min) const {
        Mat256 M = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) M[i][j] = 0.5 * (Min[i][j] + Min[j][i]);
        Mat256 tmp = mat256_zero();
        for (int i = 0; i < 256; ++i)
            for (int k = 0; k < 256; ++k) {
                double uik = U[i][k];
                if (std::abs(uik) < 1e-16) continue;
                for (int j = 0; j < 256; ++j) tmp[i][j] += uik * M[k][j];
            }
        Mat256 Mout = mat256_zero();
        for (int S = 0; S < 5; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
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
                for (int b = a; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = OS[a * mult + b] / nM;
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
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
        return Mout;
    }
};

struct Sz0Space {
    int n_spins;
    std::vector<uint32_t> states;
    std::vector<int> state_to_idx;
    std::vector<double> phi_d;
    explicit Sz0Space(int n) : n_spins(n), state_to_idx(1u << n, -1) {
        int half = n / 2;
        states.reserve(2704156);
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
                int b1 = (s >> (2*a)) & 1, b2 = (s >> (2*a+1)) & 1;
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
            int dim_id = sq[d].first, flip = sq[d].second;
            bit_pos[2*d] = 2*dim_id + (flip ? 1 : 0);
            bit_pos[2*d+1] = 2*dim_id + (flip ? 0 : 1);
            m |= (1u << bit_pos[2*d]) | (1u << bit_pos[2*d+1]);
        }
        mask_clear = ~m;
        for (int p = 0; p < 256; ++p) {
            uint32_t v = 0;
            for (int b = 0; b < 8; ++b) if ((p >> b) & 1) v |= (1u << bit_pos[b]);
            scatter[p] = v;
        }
    }
    inline int extract(uint32_t s) const {
        int p = 0; for (int b = 0; b < 8; ++b) p |= (((s >> bit_pos[b]) & 1) << b); return p;
    }
};

struct SparseMat256 {
    std::array<std::vector<std::pair<int, double>>, 256> rows;
    static SparseMat256 from_dense(const Mat256& M) {
        SparseMat256 sm;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            if (std::abs(M[i][j]) > 1e-13) sm.rows[i].emplace_back(j, M[i][j]);
        return sm;
    }
};

static void apply_5sq(const Sz0Space& sp, const std::array<SquareEmbed, 5>& sqs,
                      const std::array<SparseMat256, 5>& sms, const std::vector<double>& x,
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
                for (int q = 0; q < 5; ++q) {
                    int p = sqs[q].extract(s);
                    uint32_t base = s & sqs[q].mask_clear;
                    for (const auto& [col, val] : sms[q].rows[p])
                        acc += val * x[sp.state_to_idx[base | sqs[q].scatter[col]]];
                }
                y[k] = acc;
            }
        });
    }
    for (auto& th : ts) th.join();
}

static std::array<Mat256, 5> partial_trace_5sq(const Sz0Space& sp, const std::array<SquareEmbed, 5>& sqs,
                                               const std::vector<double>& v, int n_threads = 12) {
    static std::array<std::vector<int>, 9> pop8;
    static bool inited = false;
    if (!inited) { for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p); inited = true; }
    const int dim = static_cast<int>(sp.states.size());
    std::vector<std::array<Mat256, 5>> locals(n_threads);
    for (int t = 0; t < n_threads; ++t) for (int q = 0; q < 5; ++q) locals[t][q] = mat256_zero();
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
                for (int q = 0; q < 5; ++q) {
                    int p = sqs[q].extract(s);
                    int pc = __builtin_popcount(p);
                    uint32_t base = s & sqs[q].mask_clear;
                    for (int p2 : pop8[pc]) {
                        int k2 = sp.state_to_idx[base | sqs[q].scatter[p2]];
                        R[q][p][p2] += vk * v[k2];
                    }
                }
            }
        });
    }
    for (auto& th : ts) th.join();
    std::array<Mat256, 5> out;
    for (int q = 0; q < 5; ++q) {
        out[q] = mat256_zero();
        for (int t = 0; t < n_threads; ++t)
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) out[q][i][j] += locals[t][q][i][j];
    }
    return out;
}

static void jacobi_eigh(std::vector<std::vector<double>> A, std::vector<double>& evals,
                        std::vector<std::vector<double>>& evecs) {
    int n = static_cast<int>(A.size());
    evecs.assign(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) evecs[i][i] = 1.0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n; ++p) for (int q = p + 1; q < n; ++q) max_off = std::max(max_off, std::abs(A[p][q]));
        if (max_off < 1e-13) break;
        for (int p = 0; p < n; ++p) for (int q = p + 1; q < n; ++q) {
            double apq = A[p][q]; if (std::abs(apq) < 1e-15) continue;
            double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
            double t = (tau >= 0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
            double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
            A[p][p] -= t * apq; A[q][q] += t * apq; A[p][q] = A[q][p] = 0.0;
            for (int r = 0; r < n; ++r) {
                if (r == p || r == q) continue;
                double arp = A[r][p], arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq; A[r][q] = A[q][r] = s * arp + c * arq;
            }
            for (int r = 0; r < n; ++r) {
                double vrp = evecs[r][p], vrq = evecs[r][q];
                evecs[r][p] = c * vrp - s * vrq; evecs[r][q] = s * vrp + c * vrq;
            }
        }
    }
    evals.resize(n); for (int i = 0; i < n; ++i) evals[i] = A[i][i];
}

struct RitzResult { double lam_min; std::vector<double> evals; std::vector<std::vector<double>> vecs; };

static RitzResult lanczos_5sq(const Sz0Space& sp, const std::array<SquareEmbed, 5>& sqs,
                              const std::array<SparseMat256, 5>& sms, int max_iter = 45, int n_keep = 5,
                              const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
    const int dim = static_cast<int>(sp.states.size());
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0; for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i]; return s;
    };
    std::vector<double> q0(dim);
    uint64_t rng = seed;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.04 * q0[i];
    }
    double ov0 = dot(q0, sp.phi_d);
    for (int i = 0; i < dim; ++i) q0[i] -= ov0 * sp.phi_d[i];
    double n0 = std::sqrt(dot(q0, q0));
    for (double& v : q0) v /= n0;
    std::vector<std::vector<double>> qs; qs.reserve(max_iter + 1); qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);
    for (int it = 0; it < max_iter; ++it) {
        apply_5sq(sp, sqs, sms, qs.back(), w, 12);
        double ovd = dot(w, sp.phi_d);
        for (int i = 0; i < dim; ++i) w[i] -= ovd * sp.phi_d[i];
        double a = dot(qs.back(), w); alphas.push_back(a);
        for (int i = 0; i < dim; ++i) w[i] -= a * qs.back()[i];
        if (it > 0) { double bp = betas.back(); for (int i = 0; i < dim; ++i) w[i] -= bp * qs[it-1][i]; }
        for (const auto& qv : qs) { double c = dot(qv, w); for (int i = 0; i < dim; ++i) w[i] -= c * qv[i]; }
        double b = std::sqrt(dot(w, w)); if (b < 1e-11) break;
        betas.push_back(b); for (double& v : w) v /= b; qs.push_back(w);
    }
    int m = static_cast<int>(alphas.size());
    std::vector<std::vector<double>> T(m, std::vector<double>(m, 0.0));
    for (int i = 0; i < m; ++i) { T[i][i] = alphas[i]; if (i+1 < m) T[i][i+1] = T[i+1][i] = betas[i]; }
    std::vector<double> ev; std::vector<std::vector<double>> ec;
    jacobi_eigh(T, ev, ec);
    std::vector<int> idx(m); std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return ev[a] < ev[b]; });
    int keep = std::min(n_keep, m);
    RitzResult res; res.lam_min = ev[idx[0]];
    for (int r = 0; r < keep; ++r) {
        int col = idx[r]; res.evals.push_back(ev[col]);
        std::vector<double> v(dim, 0.0);
        for (int j = 0; j < m; ++j) { double u = ec[j][col]; for (int i = 0; i < dim; ++i) v[i] += u * qs[j][i]; }
        res.vecs.push_back(std::move(v));
    }
    return res;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    SU2Projector8 proj;
    proj.load("su2_8spin_U.bin");
    Sz0Space sp24(24);
    std::cout << "Built Sz0Space(24): dim=" << sp24.states.size() << " in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s" << std::endl;

    // Verified 5 canonical squares of Plaq12 (dimers 0..11)
    std::array<SquareEmbed, 5> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});   // Q_0
    sqs[1].init({{{4,1}, {1,0}, {2,1}, {5,0}}});   // Q_E
    sqs[2].init({{{0,1}, {6,0}, {7,1}, {3,0}}});   // Q_W
    sqs[3].init({{{2,1}, {3,0}, {8,1}, {9,0}}});   // Q_N
    sqs[4].init({{{10,1}, {11,0}, {0,1}, {1,0}}}); // Q_S

    // Base PT on Q_0: 0.25 * (PT_0 + PT_1 + PT_2 + PT_3)
    // (each dimer appears in 4 Q_0's -> 0.25 * 4 = 1.0!)
    Mat256 H_pt_q0 = mat256_zero();
    for (int d = 0; d < 4; ++d) {
        Mat256 pt = mat256_sdot(2*d, 2*d+1);
        for (int i = 0; i < 256; ++i) pt[i][i] += 0.75;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_pt_q0[i][j] += 0.25 * pt[i][j];
    }

    // Base H_tri on EACH of the 5 squares: 0.1 * sum of 4 canonical triangles
    // (each triangle appears 10 times across all Plaq12 -> 0.1 * 10 = 1.0!)
    Mat256 H_tri_sq = mat256_zero();
    auto add_sdot = [&](int u, int v, double c) {
        Mat256 m = mat256_sdot(u, v);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_tri_sq[i][j] += c * m[i][j];
    };
    add_sdot(1, 2, 0.1); add_sdot(1, 3, 0.1);
    add_sdot(3, 4, 0.1); add_sdot(3, 5, 0.1);
    add_sdot(4, 6, 0.1); add_sdot(4, 7, 0.1);
    add_sdot(6, 0, 0.1); add_sdot(6, 1, 0.1);

    // Initialize O[0..4] to distribute PT uniformly across all 5 squares:
    // O[0] = -0.8 * H_pt_q0, O[1..4] = +0.2 * H_pt_q0 (sum = 0!)
    std::array<Mat256, 5> O;
    for (int q = 0; q < 5; ++q) O[q] = mat256_zero();
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 256; ++j) {
            O[0][i][j] = -0.8 * H_pt_q0[i][j];
            for (int q = 1; q < 5; ++q) O[q][i][j] = 0.2 * H_pt_q0[i][j];
        }

    // Self-check ||H |Phi_D>|| = 0
    {
        std::array<SparseMat256, 5> sms;
        for (int q = 0; q < 5; ++q) {
            Mat256 M = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M[i][j] = (q == 0 ? H_pt_q0[i][j] : 0.0) + 0.65 * H_tri_sq[i][j] + O[q][i][j];
            sms[q] = SparseMat256::from_dense(M);
        }
        std::vector<double> hv;
        apply_5sq(sp24, sqs, sms, sp24.phi_d, hv, 12);
        double n2 = 0.0; for (double v : hv) n2 += v * v;
        std::cout << "Self-check ||H_Plaq12 |Phi_D>|| = " << std::scientific << std::sqrt(n2) << std::fixed << std::endl;
        assert(std::sqrt(n2) < 1e-12);
    }

    for (double g_test : {0.630, 0.640, 0.650, 0.660}) {
        std::cout << "\n=== PHASE 8C (2D Plaq12 + FULL 5-square gauge) g = " << g_test << " ===" << std::endl;
        std::array<Mat256, 5> vel, best_O = O;
        for (int q = 0; q < 5; ++q) vel[q] = mat256_zero();
        std::vector<double> warm_v0;
        double best_lam = -1e9;
        double step_scale = 0.5;
        int no_imp = 0;

        for (int step = 1; step <= 45; ++step) {
            std::array<SparseMat256, 5> sms;
            for (int q = 0; q < 5; ++q) {
                Mat256 M = mat256_zero();
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                    M[i][j] = (q == 0 ? H_pt_q0[i][j] : 0.0) + g_test * H_tri_sq[i][j] + O[q][i][j];
                sms[q] = SparseMat256::from_dense(M);
            }
            auto ritz = lanczos_5sq(sp24, sqs, sms, 45, 5, warm_v0.empty() ? nullptr : &warm_v0);
            warm_v0 = ritz.vecs[0];
            bool new_best = false;
            if (ritz.lam_min > best_lam + 1e-7) {
                best_lam = ritz.lam_min; best_O = O; no_imp = 0; new_best = true;
            } else no_imp++;

            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (step == 1 || step % 5 == 0 || ritz.lam_min > 0) {
                std::cout << "  step " << std::setw(2) << step << ": lam45=" << std::scientific << ritz.lam_min
                          << " (best=" << best_lam << ")" << std::fixed
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (new_best && best_lam > 4e-4) {
                auto ver = lanczos_5sq(sp24, sqs, sms, 70, 2, nullptr, 987654321ULL);
                std::cout << "  >>> COLD-70 VERIFY at g=" << g_test << ": lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
                if (ver.lam_min > 1e-4) {
                    std::cout << "  >>> CONFIRMED 2D Plaq12 COLD-70 POSITIVE AT g=" << g_test << "!! <<<" << std::endl;
                    O = best_O;
                    break;
                }
            }

            double beta = std::min(500.0, std::max(80.0, 2.0 / std::max(1e-3, -ritz.lam_min)));
            std::vector<double> w(ritz.evals.size());
            double sw = 0.0;
            for (size_t r = 0; r < ritz.evals.size(); ++r) {
                double d = ritz.evals[r] - ritz.lam_min;
                w[r] = (d * beta < 30.0) ? std::exp(-beta * d) : 0.0; sw += w[r];
            }
            for (double& wi : w) wi /= sw;

            std::array<Mat256, 5> G;
            for (int q = 0; q < 5; ++q) G[q] = mat256_zero();
            for (size_t r = 0; r < w.size(); ++r) if (w[r] > 1e-4) {
                auto rho = partial_trace_5sq(sp24, sqs, ritz.vecs[r], 12);
                for (int q = 0; q < 5; ++q)
                    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) G[q][i][j] += w[r] * rho[q][i][j];
            }
            // Project each G[q] onto SU(2) and subtract mean across q=0..4
            Mat256 G_avg = mat256_zero();
            for (int q = 0; q < 5; ++q) {
                G[q] = proj.project_su2(G[q]);
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) G_avg[i][j] += 0.2 * G[q][i][j];
            }
            double gn2 = 0.0;
            for (int q = 0; q < 5; ++q) {
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) G[q][i][j] -= G_avg[i][j];
                gn2 += mat256_norm2(G[q]);
            }
            if (gn2 < 1e-18) break;
            double target = std::max(2e-3, best_lam + 2e-3);
            double polyak = step_scale * (target - ritz.lam_min) / gn2;
            double gn = std::sqrt(gn2);
            double max_d = std::max(0.01, 1.5 * std::abs(ritz.lam_min));
            if (polyak * gn > max_d) polyak = max_d / gn;

            for (int q = 0; q < 5; ++q)
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                    vel[q][i][j] = 0.45 * vel[q][i][j] + polyak * G[q][i][j];
                    O[q][i][j] += vel[q][i][j];
                }
            if (no_imp >= 10) {
                step_scale *= 0.6; O = best_O;
                for (int q = 0; q < 5; ++q) vel[q] = mat256_zero();
                no_imp = 0;
                if (step_scale < 0.03) break;
            }
        }
        std::array<SparseMat256, 5> sms;
        for (int q = 0; q < 5; ++q) {
            Mat256 M = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M[i][j] = (q == 0 ? H_pt_q0[i][j] : 0.0) + g_test * H_tri_sq[i][j] + best_O[q][i][j];
            sms[q] = SparseMat256::from_dense(M);
        }
        auto ver = lanczos_5sq(sp24, sqs, sms, 70, 2, nullptr, 987654321ULL);
        std::cout << "  END g=" << g_test << " COLD-70: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
        O = best_O;
        if (ver.lam_min < 0) break;
    }
    return 0;
}
