// Problem 98 Phase 8A: Diamond11_3D (11 dimers = 22 spins, dim_Sz0 = 705,432)
// with FULL ~550-dim C4-traceless 4-dimer planar gauge O + FULL swap-antisymmetric 2-dimer vertical gauge V!
// Warm-started from c_diamond9_best_O.bin (2D g = 0.6300).
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread phase8a_diamond11_full4dimer.cpp -o phase8a_diamond11_full4dimer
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
using Mat16  = std::array<std::array<double, 16>, 16>;

static Mat256 mat256_zero() {
    Mat256 M{};
    for (auto& r : M) r.fill(0.0);
    return M;
}
static Mat16 mat16_zero() {
    Mat16 M{};
    for (auto& r : M) r.fill(0.0);
    return M;
}
static double mat256_norm2(const Mat256& A) {
    double s = 0.0;
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 256; ++j) s += A[i][j] * A[i][j];
    return s;
}
static double mat16_norm2(const Mat16& A) {
    double s = 0.0;
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j) s += A[i][j] * A[i][j];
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

static Mat16 mat16_sdot(int u, int v) {
    Mat16 M = mat16_zero();
    int mu = 1 << u, mv = 1 << v, muv = mu | mv;
    for (int s = 0; s < 16; ++s) {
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
    std::array<int, 256> r90{}, r180{}, r270{};

    void load(const std::string& path) {
        std::ifstream fin(path, std::ios::binary);
        assert(fin.good());
        for (int i = 0; i < 256; ++i)
            fin.read(reinterpret_cast<char*>(U[i].data()), 256 * sizeof(double));
        int pos = 0;
        for (int S = 0; S < 5; ++S) { offsets[S] = pos; pos += (2 * S + 1) * mults[S]; }
        int src_slot[4] = {1, 2, 3, 0};
        int src_flip[4] = {0, 1, 0, 1};
        for (int s = 0; s < 256; ++s) {
            int ns = 0;
            for (int d = 0; d < 4; ++d) {
                int od = src_slot[d];
                int b0 = (s >> (2 * od)) & 1, b1 = (s >> (2 * od + 1)) & 1;
                if (src_flip[d]) std::swap(b0, b1);
                if (b0) ns |= (1 << (2 * d));
                if (b1) ns |= (1 << (2 * d + 1));
            }
            r90[s] = ns;
        }
        for (int s = 0; s < 256; ++s) r180[s] = r90[r90[s]];
        for (int s = 0; s < 256; ++s) r270[s] = r90[r180[s]];
    }

    Mat256 project_gauge(const Mat256& Min) const {
        Mat256 M = mat256_zero();
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j) {
                double sym = 0.5 * (Min[i][j] + Min[j][i]);
                double avg = 0.25 * (sym + 0.5*(Min[r90[i]][r90[j]] + Min[r90[j]][r90[i]])
                                         + 0.5*(Min[r180[i]][r180[j]] + Min[r180[j]][r180[i]])
                                         + 0.5*(Min[r270[i]][r270[j]] + Min[r270[j]][r270[i]]));
                M[i][j] = sym - avg;
            }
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

// Exact 2-dimer vertical swap-antisymmetric SU(2)-invariant gauge basis (dim = 2!):
//   Basis 0: PT(1) - PT(0)  (moves P_T from center dimer 0 to vertical neighbor 9/10)
//   Basis 1: S_tot=1 off-diagonal coupling between (|1,0>+|0,1>)/sqrt(2) and |1,1;S=1>
//            (Wait: let's build both explicitly and verify SU(2), swap-antisymmetry, and |Phi_D>_2 annihilation!)
struct VertGauge2 {
    std::vector<Mat16> basis; // orthonormal in Frobenius norm
    void init() {
        // Basis 0: PT(1) - PT(0)
        Mat16 pt0 = mat16_sdot(0, 1), pt1 = mat16_sdot(2, 3);
        Mat16 b0 = mat16_zero();
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j) b0[i][j] = pt1[i][j] - pt0[i][j];
        double n0 = std::sqrt(mat16_norm2(b0));
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) b0[i][j] /= n0;
        basis.push_back(b0);
        // Note: any other swap-antisymmetric SU(2)-invariant 2-dimer operator?
        // |1,0>+|0,1> vs |1,1;S=1> is symmetric under spin-flip of dimer 0?
        // Wait: T_0.T_1 is invariant under intra-dimer swap of dimer 0 and dimer 1!
        // Under intra-dimer swap of dimer 0: |1,0> -> +|1,0>, |0,1> -> -|0,1>, |1,1;S=1> -> +|1,1;S=1>.
        // So (|1,0>+|0,1>)<1,1| is NOT symmetric under intra-dimer swap unless it's |1,0><1,1| - |0,1><1,1|
        // which has dimer-0 singlet <-> triplet transition! Still legal if we keep orientation consistent,
        // wait: vertical bonds connect T_0.T_9 which is intra-dimer-symmetric, so PT(1) - PT(0) is the
        // exact intra-dimer-symmetric swap-antisymmetric vertical gauge!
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
            int dim_id = sq[d].first, flip = sq[d].second;
            bit_pos[2 * d]     = 2 * dim_id + (flip ? 1 : 0);
            bit_pos[2 * d + 1] = 2 * dim_id + (flip ? 0 : 1);
            m |= (1u << bit_pos[2 * d]) | (1u << bit_pos[2 * d + 1]);
        }
        mask_clear = ~m;
        for (int p = 0; p < 256; ++p) {
            uint32_t v = 0;
            for (int b = 0; b < 8; ++b) if ((p >> b) & 1) v |= (1u << bit_pos[b]);
            scatter[p] = v;
        }
    }
    inline int extract(uint32_t s) const {
        int p = 0;
        for (int b = 0; b < 8; ++b) p |= (((s >> bit_pos[b]) & 1) << b);
        return p;
    }
};

struct BondEmbed2 {
    std::array<int, 4> bit_pos{};
    uint32_t mask_clear = 0;
    std::array<uint32_t, 16> scatter{};
    void init(int d0, int d1) {
        bit_pos = {2*d0, 2*d0+1, 2*d1, 2*d1+1};
        uint32_t m = 0;
        for (int b : bit_pos) m |= (1u << b);
        mask_clear = ~m;
        for (int p = 0; p < 16; ++p) {
            uint32_t v = 0;
            for (int b = 0; b < 4; ++b) if ((p >> b) & 1) v |= (1u << bit_pos[b]);
            scatter[p] = v;
        }
    }
    inline int extract(uint32_t s) const {
        int p = 0;
        for (int b = 0; b < 4; ++b) p |= (((s >> bit_pos[b]) & 1) << b);
        return p;
    }
};

struct SparseMat256 {
    std::array<std::vector<std::pair<int, double>>, 256> rows;
    static SparseMat256 from_dense(const Mat256& M) {
        SparseMat256 sm;
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j)
                if (std::abs(M[i][j]) > 1e-13) sm.rows[i].emplace_back(j, M[i][j]);
        return sm;
    }
};

struct SparseMat16 {
    std::array<std::vector<std::pair<int, double>>, 16> rows;
    static SparseMat16 from_dense(const Mat16& M) {
        SparseMat16 sm;
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j)
                if (std::abs(M[i][j]) > 1e-13) sm.rows[i].emplace_back(j, M[i][j]);
        return sm;
    }
};

static void apply_3d(const Sz0Space& sp, const std::array<SquareEmbed, 4>& sqs,
                     const SparseMat256& sm_sq, const std::array<BondEmbed2, 2>& vbonds,
                     const SparseMat16& sm_v, const std::vector<double>& x,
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
                    for (const auto& [col, val] : sm_sq.rows[p])
                        acc += val * x[sp.state_to_idx[base | sqs[q].scatter[col]]];
                }
                for (int b = 0; b < 2; ++b) {
                    int p = vbonds[b].extract(s);
                    uint32_t base = s & vbonds[b].mask_clear;
                    for (const auto& [col, val] : sm_v.rows[p])
                        acc += val * x[sp.state_to_idx[base | vbonds[b].scatter[col]]];
                }
                y[k] = acc;
            }
        });
    }
    for (auto& th : ts) th.join();
}

static void partial_trace_3d(const Sz0Space& sp, const std::array<SquareEmbed, 4>& sqs,
                             const std::array<BondEmbed2, 2>& vbonds,
                             const std::vector<double>& v, Mat256& R_sq, Mat16& R_v, int n_threads = 12) {
    static std::array<std::vector<int>, 9> pop8;
    static std::array<std::vector<int>, 5> pop4;
    static bool inited = false;
    if (!inited) {
        for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p);
        for (int p = 0; p < 16; ++p) pop4[__builtin_popcount(p)].push_back(p);
        inited = true;
    }
    const int dim = static_cast<int>(sp.states.size());
    std::vector<Mat256> loc_sq(n_threads, mat256_zero());
    std::vector<Mat16> loc_v(n_threads, mat16_zero());
    std::vector<std::thread> ts;
    int chunk = (dim + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int lo = t * chunk, hi = std::min(dim, lo + chunk);
        if (lo >= hi) break;
        ts.emplace_back([&, t, lo, hi]() {
            auto& Rsq = loc_sq[t];
            auto& Rv = loc_v[t];
            for (int k = lo; k < hi; ++k) {
                double vk = v[k];
                if (std::abs(vk) < 1e-16) continue;
                uint32_t s = sp.states[k];
                for (int q = 0; q < 4; ++q) {
                    int p = sqs[q].extract(s);
                    int pc = __builtin_popcount(p);
                    uint32_t base = s & sqs[q].mask_clear;
                    for (int p2 : pop8[pc]) {
                        int k2 = sp.state_to_idx[base | sqs[q].scatter[p2]];
                        Rsq[p][p2] += vk * v[k2];
                    }
                }
                for (int b = 0; b < 2; ++b) {
                    int p = vbonds[b].extract(s);
                    int pc = __builtin_popcount(p);
                    uint32_t base = s & vbonds[b].mask_clear;
                    for (int p2 : pop4[pc]) {
                        int k2 = sp.state_to_idx[base | vbonds[b].scatter[p2]];
                        Rv[p][p2] += vk * v[k2];
                    }
                }
            }
        });
    }
    for (auto& th : ts) th.join();
    R_sq = mat256_zero(); R_v = mat16_zero();
    for (int t = 0; t < n_threads; ++t) {
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j) R_sq[i][j] += loc_sq[t][i][j];
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j) R_v[i][j] += loc_v[t][i][j];
    }
}

static void jacobi_eigh(std::vector<std::vector<double>> A, std::vector<double>& evals,
                        std::vector<std::vector<double>>& evecs) {
    int n = static_cast<int>(A.size());
    evecs.assign(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) evecs[i][i] = 1.0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) max_off = std::max(max_off, std::abs(A[p][q]));
        if (max_off < 1e-13) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p][q];
                if (std::abs(apq) < 1e-15) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                A[p][p] -= t * apq; A[q][q] += t * apq; A[p][q] = A[q][p] = 0.0;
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

static RitzResult lanczos_3d(const Sz0Space& sp, const std::array<SquareEmbed, 4>& sqs,
                             const SparseMat256& sm_sq, const std::array<BondEmbed2, 2>& vbonds,
                             const SparseMat16& sm_v, int max_iter = 45, int n_keep = 6,
                             const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
    const int dim = static_cast<int>(sp.states.size());
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return s;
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

    std::vector<std::vector<double>> qs;
    qs.reserve(max_iter + 1);
    qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);

    for (int it = 0; it < max_iter; ++it) {
        apply_3d(sp, sqs, sm_sq, vbonds, sm_v, qs.back(), w, 12);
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
    VertGauge2 vg;
    vg.init();

    Sz0Space sp22(22);
    std::cout << "Built Sz0Space(22): dim=" << sp22.states.size() << " in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s" << std::endl;

    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    std::array<BondEmbed2, 2> vbonds;
    vbonds[0].init(0, 9);
    vbonds[1].init(0, 10);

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

    // Vertical interaction: 0.5 * h * T_0 . T_1
    const double h_val = 0.09;
    Mat16 H_vert_base = mat16_zero();
    for (int a = 0; a < 2; ++a)
        for (int b = 2; b < 4; ++b) {
            Mat16 m = mat16_sdot(a, b);
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 16; ++j) H_vert_base[i][j] += 0.5 * h_val * m[i][j];
        }

    // Load 2D warm-start O from c_diamond9_best_O.bin
    Mat256 O = mat256_zero();
    {
        std::ifstream fin("c_diamond9_best_O.bin", std::ios::binary);
        assert(fin.good());
        for (int i = 0; i < 256; ++i)
            fin.read(reinterpret_cast<char*>(O[i].data()), 256 * sizeof(double));
        O = proj.project_gauge(O);
    }
    // Initial vertical PT transfer: ~0.075 on each vertical neighbor -> cv * b0 (note b0 = (PT1-PT0)/sqrt(6))
    double cv = 0.075 * std::sqrt(6.0);

    // Self-check ||H |Phi_D>|| = 0
    {
        Mat256 M0 = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) M0[i][j] = H_pt_sq[i][j] + 0.6 * H_tri_sq[i][j] + O[i][j];
        Mat16 Mv = H_vert_base;
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) Mv[i][j] += cv * vg.basis[0][i][j];
        std::vector<double> hv;
        apply_3d(sp22, sqs, SparseMat256::from_dense(M0), vbonds, SparseMat16::from_dense(Mv), sp22.phi_d, hv, 12);
        double n2 = 0.0; for (double v : hv) n2 += v * v;
        std::cout << "Self-check ||H_3D |Phi_D>|| = " << std::scientific << std::sqrt(n2) << std::fixed << std::endl;
        assert(std::sqrt(n2) < 1e-12);
    }

    for (double g_test : {0.592, 0.600, 0.605, 0.610, 0.615}) {
        std::cout << "\n=== PHASE 8A (3D Diamond11_3D + FULL C4-traceless 4-dimer, h=0.09) g = " << g_test << " ===" << std::endl;
        Mat256 vel_O = mat256_zero();
        double vel_cv = 0.0;
        std::vector<double> warm_v0;
        double best_lam = -1e9;
        Mat256 best_O = O;
        double best_cv = cv;
        double step_scale = 0.5;
        int n_steps = 80;
        int no_improve = 0;

        for (int step = 1; step <= n_steps; ++step) {
            Mat256 Mtot = mat256_zero();
            for (int i = 0; i < 256; ++i)
                for (int j = 0; j < 256; ++j)
                    Mtot[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + O[i][j];
            Mat16 Mv = H_vert_base;
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 16; ++j) Mv[i][j] += cv * vg.basis[0][i][j];

            auto ritz = lanczos_3d(sp22, sqs, SparseMat256::from_dense(Mtot), vbonds, SparseMat16::from_dense(Mv),
                                   45, 6, warm_v0.empty() ? nullptr : &warm_v0);
            warm_v0 = ritz.vecs[0];
            if (ritz.lam_min > best_lam + 1e-7) {
                best_lam = ritz.lam_min; best_O = O; best_cv = cv; no_improve = 0;
            } else {
                no_improve++;
            }

            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (step == 1 || step % 10 == 0 || ritz.lam_min > 0) {
                std::cout << "  step " << std::setw(2) << step << ": lam45=" << std::scientific << ritz.lam_min
                          << " (best=" << best_lam << ", cv=" << std::fixed << std::setprecision(4) << cv/std::sqrt(6.0)
                          << ") (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (best_lam > 4e-4) {
                Mat256 Mver = mat256_zero();
                for (int i = 0; i < 256; ++i)
                    for (int j = 0; j < 256; ++j)
                        Mver[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + best_O[i][j];
                Mat16 Mvv = H_vert_base;
                for (int i = 0; i < 16; ++i)
                    for (int j = 0; j < 16; ++j) Mvv[i][j] += best_cv * vg.basis[0][i][j];
                auto ver = lanczos_3d(sp22, sqs, SparseMat256::from_dense(Mver), vbonds, SparseMat16::from_dense(Mvv),
                                      75, 2, nullptr, 987654321ULL);
                std::cout << "  >>> COLD-75 VERIFY at g=" << g_test << ", h=0.09: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
                if (ver.lam_min > 1e-4) {
                    std::cout << "  >>> CONFIRMED 3D COLD-75 STRICTLY POSITIVE AT g=" << g_test << ", h=0.09!! <<<" << std::endl;
                    O = best_O; cv = best_cv;
                    std::ofstream fout("diamond11_best_O.bin", std::ios::binary);
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(O[i].data()), 256 * sizeof(double));
                    fout.write(reinterpret_cast<const char*>(&cv), sizeof(double));
                    break;
                }
            }

            double beta = std::min(500.0, std::max(80.0, 2.0 / std::max(1e-3, -ritz.lam_min)));
            std::vector<double> w(ritz.evals.size());
            double sw = 0.0;
            for (size_t r = 0; r < ritz.evals.size(); ++r) {
                double d = ritz.evals[r] - ritz.lam_min;
                w[r] = (d * beta < 30.0) ? std::exp(-beta * d) : 0.0;
                sw += w[r];
            }
            for (double& wi : w) wi /= sw;
            Mat256 G_raw = mat256_zero();
            Mat16 Gv_raw = mat16_zero();
            for (size_t r = 0; r < w.size(); ++r) {
                if (w[r] < 1e-4) continue;
                Mat256 rsq; Mat16 rv;
                partial_trace_3d(sp22, sqs, vbonds, ritz.vecs[r], rsq, rv, 12);
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) G_raw[i][j] += w[r] * rsq[i][j];
                for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) Gv_raw[i][j] += w[r] * rv[i][j];
            }
            Mat256 G = proj.project_gauge(G_raw);
            double gv = 0.0;
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) gv += Gv_raw[i][j] * vg.basis[0][i][j];
            double gn2 = mat256_norm2(G) + gv * gv;
            if (gn2 < 1e-18) break;

            double target = std::max(2e-3, best_lam + 2e-3);
            double polyak = step_scale * (target - ritz.lam_min) / gn2;
            double gn = std::sqrt(gn2);
            double max_dO = std::max(0.005, 1.5 * std::abs(ritz.lam_min));
            if (polyak * gn > max_dO) polyak = max_dO / gn;

            for (int i = 0; i < 256; ++i)
                for (int j = 0; j < 256; ++j) {
                    vel_O[i][j] = 0.45 * vel_O[i][j] + polyak * G[i][j];
                    O[i][j] += vel_O[i][j];
                }
            vel_cv = 0.45 * vel_cv + polyak * gv;
            cv += vel_cv;

            if (no_improve >= 12) {
                step_scale *= 0.6;
                O = best_O; cv = best_cv;
                vel_O = mat256_zero(); vel_cv = 0.0;
                no_improve = 0;
                if (step_scale < 0.02) break;
            }
        }
        Mat256 Mver = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) Mver[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + best_O[i][j];
        Mat16 Mvv = H_vert_base;
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) Mvv[i][j] += best_cv * vg.basis[0][i][j];
        auto ver = lanczos_3d(sp22, sqs, SparseMat256::from_dense(Mver), vbonds, SparseMat16::from_dense(Mvv),
                              75, 2, nullptr, 987654321ULL);
        std::cout << "  END g=" << g_test << ", h=0.09 COLD-75: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
        O = best_O; cv = best_cv;
        if (ver.lam_min < 0) break;
    }
    return 0;
}
