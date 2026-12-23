// Problem 98 Phase 8B: 3D Multi-Cluster Test!
// H_3D = sum C_diamond9 (2D, 9 dimers, dim=48620) + sum Cube8_3D (3D, 8 dimers, dim=12870)
// sharing ANY full 256x256 SU(2)-invariant 4-dimer empty-square operator W!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread phase8b_diamond9_plus_cube8.cpp -o phase8b_diamond9_plus_cube8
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

static Mat256 mat256_zero() { Mat256 M{}; for (auto& r : M) r.fill(0.0); return M; }
static Mat16  mat16_zero()  { Mat16  M{}; for (auto& r : M) r.fill(0.0); return M; }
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
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(U[i].data()), 256 * sizeof(double));
        int pos = 0;
        for (int S = 0; S < 5; ++S) { offsets[S] = pos; pos += (2 * S + 1) * mults[S]; }
        int src_slot[4] = {1, 2, 3, 0}, src_flip[4] = {0, 1, 0, 1};
        for (int s = 0; s < 256; ++s) {
            int ns = 0;
            for (int d = 0; d < 4; ++d) {
                int od = src_slot[d], b0 = (s >> (2*od)) & 1, b1 = (s >> (2*od+1)) & 1;
                if (src_flip[d]) std::swap(b0, b1);
                if (b0) ns |= (1 << (2*d));
                if (b1) ns |= (1 << (2*d+1));
            }
            r90[s] = ns;
        }
        for (int s = 0; s < 256; ++s) r180[s] = r90[r90[s]];
        for (int s = 0; s < 256; ++s) r270[s] = r90[r180[s]];
    }

    // Project onto symmetric SU(2)-invariant annihilating |Phi_D>_4
    Mat256 project_su2(const Mat256& Min) const {
        Mat256 M = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) M[i][j] = 0.5*(Min[i][j] + Min[j][i]);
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

    // C4-symmetrize (invariant under R90)
    Mat256 c4_avg(const Mat256& M) const {
        Mat256 A = mat256_zero();
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j)
                A[i][j] = 0.25 * (M[i][j] + M[r90[i]][r90[j]] + M[r180[i]][r180[j]] + M[r270[i]][r270[j]]);
        return A;
    }
    Mat256 project_c4_traceless(const Mat256& Min) const {
        Mat256 M = project_su2(Min);
        Mat256 A = c4_avg(M);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) M[i][j] -= A[i][j];
        return M;
    }
    Mat256 project_c4_inv(const Mat256& Min) const {
        return c4_avg(project_su2(Min));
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
        uint32_t m = 0; for (int b : bit_pos) m |= (1u << b);
        mask_clear = ~m;
        for (int p = 0; p < 16; ++p) {
            uint32_t v = 0;
            for (int b = 0; b < 4; ++b) if ((p >> b) & 1) v |= (1u << bit_pos[b]);
            scatter[p] = v;
        }
    }
    inline int extract(uint32_t s) const {
        int p = 0; for (int b = 0; b < 4; ++b) p |= (((s >> bit_pos[b]) & 1) << b); return p;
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
struct SparseMat16 {
    std::array<std::vector<std::pair<int, double>>, 16> rows;
    static SparseMat16 from_dense(const Mat16& M) {
        SparseMat16 sm;
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j)
            if (std::abs(M[i][j]) > 1e-13) sm.rows[i].emplace_back(j, M[i][j]);
        return sm;
    }
};

static void apply_cluster(const Sz0Space& sp, const std::vector<SquareEmbed>& sqs,
                          const SparseMat256& sm_sq, const std::vector<BondEmbed2>& vbonds,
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
                for (const auto& sq : sqs) {
                    int p = sq.extract(s);
                    uint32_t base = s & sq.mask_clear;
                    for (const auto& [col, val] : sm_sq.rows[p])
                        acc += val * x[sp.state_to_idx[base | sq.scatter[col]]];
                }
                for (const auto& vb : vbonds) {
                    int p = vb.extract(s);
                    uint32_t base = s & vb.mask_clear;
                    for (const auto& [col, val] : sm_v.rows[p])
                        acc += val * x[sp.state_to_idx[base | vb.scatter[col]]];
                }
                y[k] = acc;
            }
        });
    }
    for (auto& th : ts) th.join();
}

static Mat256 partial_trace_sq(const Sz0Space& sp, const std::vector<SquareEmbed>& sqs,
                               const std::vector<double>& v, int n_threads = 12) {
    static std::array<std::vector<int>, 9> pop8;
    static bool inited = false;
    if (!inited) { for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p); inited = true; }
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
                for (const auto& sq : sqs) {
                    int p = sq.extract(s);
                    int pc = __builtin_popcount(p);
                    uint32_t base = s & sq.mask_clear;
                    for (int p2 : pop8[pc]) {
                        int k2 = sp.state_to_idx[base | sq.scatter[p2]];
                        R[p][p2] += vk * v[k2];
                    }
                }
            }
        });
    }
    for (auto& th : ts) th.join();
    Mat256 R = mat256_zero();
    for (int t = 0; t < n_threads; ++t)
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) R[i][j] += locals[t][i][j];
    return R;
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

static RitzResult lanczos_cl(const Sz0Space& sp, const std::vector<SquareEmbed>& sqs,
                             const SparseMat256& sm_sq, const std::vector<BondEmbed2>& vbonds,
                             const SparseMat16& sm_v, int max_iter = 45, int n_keep = 6,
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
        apply_cluster(sp, sqs, sm_sq, vbonds, sm_v, qs.back(), w, 12);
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
    Sz0Space sp18(18), sp16(16);

    // C_diamond9 (4 squares)
    std::vector<SquareEmbed> sqs_d9(4);
    sqs_d9[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs_d9[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs_d9[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs_d9[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});
    std::vector<BondEmbed2> no_vb;

    // Cube8_3D (2 stacked squares: bottom 0..3, top 4..7, 4 vertical bonds (0,4),(1,5),(2,6),(3,7))
    std::vector<SquareEmbed> sqs_c8(2);
    sqs_c8[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs_c8[1].init({{{4,0}, {5,0}, {6,0}, {7,0}}});
    std::vector<BondEmbed2> vb_c8(4);
    for (int d = 0; d < 4; ++d) vb_c8[d].init(d, d + 4);

    // Exact multiplicities on 3D lattice:
    //   H_3D = sum_{x,y,z} H_d9(x,y,z) + sum_{x,y,z} H_c8(x,y,z)
    //   Every square Q appears in 4 C_diamond9 clusters (under C4) and 2 Cube8 clusters (top & bottom).
    //   So if C_diamond9 gets M_d9 = H_pt_sq + g*H_tri_sq + O_c4_tr - 0.5*W_c4_inv on each of its 4 squares
    //   and Cube8 gets M_c8 = W_c4_inv on each of its 2 squares + 0.25*h*sum_{4 vb} T_a.T_b:
    //   Total on every square Q = 4*(H_pt_sq + g*H_tri_sq) - 2*W_c4_inv + 2*W_c4_inv = EXACT H_3D!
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

    const double h_val = 0.09;
    Mat16 H_v_c8 = mat16_zero();
    for (int a = 0; a < 2; ++a) for (int b = 2; b < 4; ++b) {
        Mat16 m = mat16_sdot(a, b);
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) H_v_c8[i][j] += 0.25 * h_val * m[i][j];
    }
    SparseMat16 sm_v_c8 = SparseMat16::from_dense(H_v_c8);
    SparseMat16 sm_v_empty;

    // Load 2D warm start O
    Mat256 O = mat256_zero();
    {
        std::ifstream fin("c_diamond9_best_O.bin", std::ios::binary);
        assert(fin.good());
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O[i].data()), 256 * sizeof(double));
        O = proj.project_c4_traceless(O);
    }
    // Initial W: 0.12 * C4_avg(PT_sq) + 0.12 * g * H_tri_sq
    Mat256 W = proj.project_c4_inv(H_pt_sq);
    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) W[i][j] = 0.20 * W[i][j];

    for (double g_test : {0.580, 0.592, 0.600, 0.605, 0.610}) {
        std::cout << "\n=== PHASE 8B (3D C_diamond9 + Cube8_3D sharing W, h=0.09) g = " << g_test << " ===" << std::endl;
        double best_min = -1e9;
        Mat256 best_O = O, best_W = W;
        Mat256 vel_O = mat256_zero(), vel_W = mat256_zero();
        std::vector<double> wv_d9, wv_c8;
        double step_scale = 0.5;
        int no_imp = 0;
        for (int step = 1; step <= 180; ++step) {
            Mat256 M_d9 = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M_d9[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + O[i][j] - 0.5 * W[i][j];
            auto r_d9 = lanczos_cl(sp18, sqs_d9, SparseMat256::from_dense(M_d9), no_vb, sm_v_empty, 45, 6, wv_d9.empty() ? nullptr : &wv_d9);
            auto r_c8 = lanczos_cl(sp16, sqs_c8, SparseMat256::from_dense(W), vb_c8, sm_v_c8, 45, 6, wv_c8.empty() ? nullptr : &wv_c8);
            wv_d9 = r_d9.vecs[0]; wv_c8 = r_c8.vecs[0];
            double cur_min = std::min(r_d9.lam_min, r_c8.lam_min);
            if (cur_min > best_min + 1e-7) { best_min = cur_min; best_O = O; best_W = W; no_imp = 0; }
            else no_imp++;

            if (step == 1 || step % 20 == 0 || cur_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  step " << std::setw(3) << step << ": d9=" << std::scientific << r_d9.lam_min
                          << " c8=" << r_c8.lam_min << " (best=" << best_min << ")" << std::fixed
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (best_min > 3e-4) {
                Mat256 Mv_d9 = mat256_zero();
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                    Mv_d9[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + best_O[i][j] - 0.5 * best_W[i][j];
                auto vd9 = lanczos_cl(sp18, sqs_d9, SparseMat256::from_dense(Mv_d9), no_vb, sm_v_empty, 75, 2, nullptr, 987654321ULL);
                auto vc8 = lanczos_cl(sp16, sqs_c8, SparseMat256::from_dense(best_W), vb_c8, sm_v_c8, 75, 2, nullptr, 987654321ULL);
                if (std::min(vd9.lam_min, vc8.lam_min) > 1e-4) {
                    std::cout << "  >>> CONFIRMED 3D MULTI-CLUSTER COLD-75 POSITIVE at g=" << g_test
                              << ": d9=" << std::scientific << vd9.lam_min << " c8=" << vc8.lam_min << std::fixed << std::endl;
                    O = best_O; W = best_W;
                    break;
                }
            }
            // Joint soft-min gradient over BOTH clusters!
            double beta = std::min(500.0, std::max(80.0, 2.0 / std::max(1e-3, -cur_min)));
            double sw = 0.0;
            std::vector<double> wd9(r_d9.evals.size()), wc8(r_c8.evals.size());
            for (size_t r = 0; r < r_d9.evals.size(); ++r) {
                double d = r_d9.evals[r] - cur_min;
                wd9[r] = (d * beta < 30.0) ? std::exp(-beta * d) : 0.0; sw += wd9[r];
            }
            for (size_t r = 0; r < r_c8.evals.size(); ++r) {
                double d = r_c8.evals[r] - cur_min;
                wc8[r] = (d * beta < 30.0) ? std::exp(-beta * d) : 0.0; sw += wc8[r];
            }
            for (double& x : wd9) x /= sw;
            for (double& x : wc8) x /= sw;

            Mat256 Gd9 = mat256_zero(), Gc8 = mat256_zero();
            for (size_t r = 0; r < wd9.size(); ++r) if (wd9[r] > 1e-4) {
                Mat256 rho = partial_trace_sq(sp18, sqs_d9, r_d9.vecs[r], 12);
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) Gd9[i][j] += wd9[r] * rho[i][j];
            }
            for (size_t r = 0; r < wc8.size(); ++r) if (wc8[r] > 1e-4) {
                Mat256 rho = partial_trace_sq(sp16, sqs_c8, r_c8.vecs[r], 12);
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) Gc8[i][j] += wc8[r] * rho[i][j];
            }
            Mat256 GO = proj.project_c4_traceless(Gd9);
            Mat256 GW_raw = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) GW_raw[i][j] = Gc8[i][j] - 0.5 * Gd9[i][j];
            Mat256 GW = proj.project_c4_inv(GW_raw);

            double gn2 = mat256_norm2(GO) + mat256_norm2(GW);
            if (gn2 < 1e-18) break;
            double target = std::max(2e-3, best_min + 2e-3);
            double polyak = step_scale * (target - cur_min) / gn2;
            double gn = std::sqrt(gn2);
            double max_d = std::max(0.005, 1.5 * std::abs(cur_min));
            if (polyak * gn > max_d) polyak = max_d / gn;

            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                vel_O[i][j] = 0.45 * vel_O[i][j] + polyak * GO[i][j];
                vel_W[i][j] = 0.45 * vel_W[i][j] + polyak * GW[i][j];
                O[i][j] += vel_O[i][j];
                W[i][j] += vel_W[i][j];
            }
            if (no_imp >= 18) {
                step_scale *= 0.6; O = best_O; W = best_W;
                vel_O = mat256_zero(); vel_W = mat256_zero(); no_imp = 0;
                if (step_scale < 0.015) break;
            }
        }
        Mat256 Mv_d9 = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            Mv_d9[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + best_O[i][j] - 0.5 * best_W[i][j];
        auto vd9 = lanczos_cl(sp18, sqs_d9, SparseMat256::from_dense(Mv_d9), no_vb, sm_v_empty, 75, 2, nullptr, 987654321ULL);
        auto vc8 = lanczos_cl(sp16, sqs_c8, SparseMat256::from_dense(best_W), vb_c8, sm_v_c8, 75, 2, nullptr, 987654321ULL);
        std::cout << "  END g=" << g_test << " COLD-75: d9=" << std::scientific << vd9.lam_min << " c8=" << vc8.lam_min << std::fixed << std::endl;
        O = best_O; W = best_W;
        if (std::min(vd9.lam_min, vc8.lam_min) < 0) break;
    }
    return 0;
}
