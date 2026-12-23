// Problem 98 Phase 21A: 3D 4-Cluster 16-Dimer RG at (g, h) = (0.630, 0.090)
// Clusters: L1=C_diamond9 (48,620), L2_H=Rect2x4 (12,870), L2_Z=Cube8_3D (12,870),
//           L3_3D=SuperPlaq2x1x2 (17,920). NO split of M2_H into L3_2D!
// Smart warm-start: W_P_z initialized on Q-sector (0 on P), M2_Z initialized to P_A P_B (h H_z) P_A P_B.
// Exact zero-sum on every even periodic 3D box >= (4,4,2).
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase21a_3d_4cluster_rg.cpp -o phase21a_3d_4cluster_rg
#include <Accelerate/Accelerate.h>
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
static std::vector<double> make_spin_256(int spin, int type) {
    std::vector<double> M(256 * 256, 0.0);
    int mask = 1 << spin;
    for (int s = 0; s < 256; ++s) {
        bool up = (s & mask) != 0;
        if (type == 0) M[s * 256 + s] = up ? 0.5 : -0.5;
        else if (type == 1 && !up) M[(s | mask) * 256 + s] = 1.0;
        else if (type == 2 && up)  M[(s ^ mask) * 256 + s] = 1.0;
    }
    return M;
}

struct PopTable {
    int n_bits;
    std::vector<std::vector<int>> states_by_pc;
    explicit PopTable(int nb) : n_bits(nb), states_by_pc(nb + 1) {
        for (int s = 0; s < (1 << nb); ++s) states_by_pc[__builtin_popcount(s)].push_back(s);
    }
};

struct SU2Projector8 {
    std::vector<double> U;
    std::array<int, 5> mults = {14, 28, 20, 7, 1};
    std::array<int, 5> offsets{};
    std::array<int, 256> r90{}, r180{}, r270{};
    void load(const std::string& path) {
        U.resize(256 * 256);
        std::ifstream fin(path, std::ios::binary); assert(fin.good());
        fin.read(reinterpret_cast<char*>(U.data()), 256 * 256 * sizeof(double));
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
    Mat256 project_su2(const Mat256& Min) const {
        std::vector<double> M(256 * 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            M[i * 256 + j] = 0.5 * (Min[i][j] + Min[j][i]);
        std::vector<double> tmp(256 * 256, 0.0), Mout(256 * 256, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, U.data(), 256, M.data(), 256, 0.0, tmp.data(), 256);
        for (int S = 0; S < 5; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
            std::vector<double> OS(mult * mult, 0.0), B(mult * 256, 0.0);
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, 256, 1.0 / nM, &tmp[r0 * 256], 256, &U[r0 * 256], 256, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a; b < mult; ++b)
                OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, 256, mult, 1.0, OS.data(), mult, &U[r0 * 256], 256, 0.0, B.data(), 256);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, mult, 1.0, &U[r0 * 256], 256, B.data(), 256, 1.0, Mout.data(), 256);
            }
        }
        Mat256 out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) out[i][j] = Mout[i * 256 + j];
        return out;
    }
    Mat256 project_c4_traceless(const Mat256& Min) const {
        Mat256 M = project_su2(Min), out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i][j] = M[i][j] - 0.25 * (M[i][j] + M[r90[i]][r90[j]] + M[r180[i]][r180[j]] + M[r270[i]][r270[j]]);
        return out;
    }
    Mat256 project_c4_sym(const Mat256& Min) const {
        Mat256 M = project_su2(Min), out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i][j] = 0.25 * (M[i][j] + M[r90[i]][r90[j]] + M[r180[i]][r180[j]] + M[r270[i]][r270[j]]);
        return out;
    }
    Mat256 project_c2_sym(const Mat256& Min) const {
        Mat256 M = project_su2(Min), out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i][j] = 0.5 * (M[i][j] + M[r180[i]][r180[j]]);
        return out;
    }
};

struct Op12 {
    std::array<std::vector<double>, 13> blk;
    std::array<int, 13> dim{};
    void init(const PopTable& pt12) {
        for (int pc = 0; pc <= 12; ++pc) {
            dim[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
            blk[pc].assign(dim[pc] * dim[pc], 0.0);
        }
    }
    void zero() { for (int pc = 0; pc <= 12; ++pc) std::fill(blk[pc].begin(), blk[pc].end(), 0.0); }
    double norm2() const {
        double s = 0.0;
        for (int pc = 0; pc <= 12; ++pc) for (double v : blk[pc]) s += v * v;
        return s;
    }
};

struct SU2Projector12 {
    std::array<int, 7> mults = {132, 297, 275, 154, 54, 11, 1};
    std::array<std::vector<std::vector<double>>, 7> U;
    std::array<int, 13> dim_pc{};
    void load(const std::string& path, const PopTable& pt12) {
        for (int pc = 0; pc <= 12; ++pc) dim_pc[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
        std::ifstream fin(path, std::ios::binary); assert(fin.good());
        for (int S = 0; S <= 6; ++S) {
            U[S].resize(2 * S + 1);
            for (int M = -S; M <= S; ++M) {
                int cols = dim_pc[M + 6];
                U[S][M + S].resize(mults[S] * cols);
                fin.read(reinterpret_cast<char*>(U[S][M + S].data()), mults[S] * cols * sizeof(double));
            }
        }
        assert(fin.good());
    }
    void project_su2(Op12& op) const {
        for (int pc = 0; pc <= 12; ++pc) {
            int d = dim_pc[pc]; auto& B = op.blk[pc];
            for (int i = 0; i < d; ++i) for (int j = i + 1; j < d; ++j) {
                double v = 0.5 * (B[i * d + j] + B[j * d + i]); B[i * d + j] = B[j * d + i] = v;
            }
        }
        std::array<std::vector<double>, 13> out;
        for (int pc = 0; pc <= 12; ++pc) out[pc].assign(dim_pc[pc] * dim_pc[pc], 0.0);
        std::vector<double> tmp, OS;
        for (int S = 0; S <= 6; ++S) {
            int mult = mults[S], nM = 2 * S + 1; OS.assign(mult * mult, 0.0);
            for (int M = -S; M <= S; ++M) {
                int pc = M + 6, d = dim_pc[pc]; const double* Usm = U[S][M + S].data();
                tmp.resize(mult * d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, d, 1.0, Usm, d, op.blk[pc].data(), d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d, 1.0 / nM, tmp.data(), d, Usm, d, 1.0, OS.data(), mult);
            }
            for (int i = 0; i < mult; ++i) for (int j = i + 1; j < mult; ++j) {
                double v = 0.5 * (OS[i * mult + j] + OS[j * mult + i]); OS[i * mult + j] = OS[j * mult + i] = v;
            }
            if (S == 0) for (int i = 0; i < mult; ++i) OS[i] = OS[i * mult] = 0.0;
            for (int M = -S; M <= S; ++M) {
                int pc = M + 6, d = dim_pc[pc]; const double* Usm = U[S][M + S].data();
                tmp.resize(mult * d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, mult, 1.0, OS.data(), mult, Usm, d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, mult, 1.0, Usm, d, tmp.data(), d, 1.0, out[pc].data(), d);
            }
        }
        op.blk = std::move(out);
    }
};

struct Sz0Space {
    int n_spins;
    std::vector<uint32_t> states;
    std::vector<int> state_to_idx;
    std::vector<double> phi_d;
    explicit Sz0Space(int n) : n_spins(n), state_to_idx(1u << n, -1) {
        int half = n / 2;
        for (uint32_t s = 0; s < (1u << n); ++s)
            if (__builtin_popcount(s) == half) { state_to_idx[s] = static_cast<int>(states.size()); states.push_back(s); }
        int dim = static_cast<int>(states.size()), nd = n / 2;
        phi_d.assign(dim, 0.0);
        double inv_norm = std::pow(2.0, -0.5 * nd);
        for (int k = 0; k < dim; ++k) {
            uint32_t s = states[k]; bool ok = true; int sign = 1;
            for (int a = 0; a < nd; ++a) {
                int b1 = (s >> (2*a)) & 1, b2 = (s >> (2*a+1)) & 1;
                if (b1 == b2) { ok = false; break; }
                if (b1 == 0) sign = -sign;
            }
            if (ok) phi_d[k] = sign * inv_norm;
        }
    }
};

struct Rect6Map18 {
    double sign = 1.0;
    std::array<std::vector<int>, 13> idx_table;
    std::array<int, 13> n_act{}, n_env{};
    void init(const Sz0Space& sp18, const PopTable& pt12, const PopTable& pt6,
              const std::array<std::pair<int, int>, 6>& rect, double sgn) {
        sign = sgn;
        std::array<int, 12> act_bits{}; std::array<bool, 18> used{}; used.fill(false);
        for (int d = 0; d < 6; ++d) {
            int id = rect[d].first, fl = rect[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0); act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::array<int, 6> env_bits{}; int ep = 0;
        for (int b = 0; b < 18; ++b) if (!used[b]) env_bits[ep++] = b;
        for (int pc = 3; pc <= 9; ++pc) {
            int epc = 9 - pc;
            n_act[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
            n_env[pc] = static_cast<int>(pt6.states_by_pc[epc].size());
            idx_table[pc].resize(n_act[pc] * n_env[pc]);
            for (int a = 0; a < n_act[pc]; ++a) {
                int as = pt12.states_by_pc[pc][a]; uint32_t base_a = 0;
                for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                for (int e = 0; e < n_env[pc]; ++e) {
                    int es = pt6.states_by_pc[epc][e]; uint32_t s18 = base_a;
                    for (int b = 0; b < 6; ++b) if ((es >> b) & 1) s18 |= (1u << env_bits[b]);
                    idx_table[pc][a * n_env[pc] + e] = sp18.state_to_idx[s18];
                }
            }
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
            int id = sq[d].first, fl = sq[d].second;
            bit_pos[2*d] = 2*id + (fl ? 1 : 0); bit_pos[2*d+1] = 2*id + (fl ? 0 : 1);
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

template <typename MatVec>
static RitzResult lanczos_vec(int dim, const std::vector<double>* phi_d, int zero_idx, MatVec&& mv,
                              int max_iter = 55, int n_keep = 6,
                              const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
    };
    auto proj_zero = [&](std::vector<double>& v) {
        if (phi_d) { double ov = dot(v, *phi_d); cblas_daxpy(dim, -ov, phi_d->data(), 1, v.data(), 1); }
        else v[zero_idx] = 0.0;
    };
    std::vector<double> q0(dim); uint64_t rng = seed;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.05 * q0[i];
    }
    proj_zero(q0); double n0 = std::sqrt(dot(q0, q0)); cblas_dscal(dim, 1.0 / n0, q0.data(), 1);
    std::vector<std::vector<double>> qs; qs.reserve(max_iter + 1); qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);
    for (int it = 0; it < max_iter; ++it) {
        mv(qs.back(), w); proj_zero(w);
        double a = dot(qs.back(), w); alphas.push_back(a);
        cblas_daxpy(dim, -a, qs.back().data(), 1, w.data(), 1);
        if (it > 0) cblas_daxpy(dim, -betas.back(), qs[it-1].data(), 1, w.data(), 1);
        for (const auto& qv : qs) { double c = dot(qv, w); cblas_daxpy(dim, -c, qv.data(), 1, w.data(), 1); }
        proj_zero(w); double b = std::sqrt(dot(w, w)); if (b < 1e-11) break;
        betas.push_back(b); cblas_dscal(dim, 1.0 / b, w.data(), 1); qs.push_back(w);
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
        for (int j = 0; j < m; ++j) cblas_daxpy(dim, ec[j][col], qs[j].data(), 1, v.data(), 1);
        res.vecs.push_back(std::move(v));
    }
    return res;
}

struct Plaq4Basis {
    static constexpr int d_eff = 15, D = 16;
    std::vector<double> V;
    std::array<int, 16> sz16{};
    std::array<std::vector<double>, 3> S16;
    std::vector<double> R90_16;
    std::array<std::vector<int>, 9> st_idx_pc;
    std::array<std::vector<double>, 9> V_pc;

    void init(double g, const PopTable& pt8, const std::array<int, 256>& r90) {
        Mat256 H = mat256_zero();
        for (int d = 0; d < 4; ++d) {
            Mat256 pt = mat256_sdot(2*d, 2*d+1);
            for (int i = 0; i < 256; ++i) { pt[i][i] += 0.75; for (int j = 0; j < 256; ++j) H[i][j] += pt[i][j]; }
        }
        int tris[4][2] = {{1, 1}, {3, 2}, {4, 3}, {6, 0}};
        for (auto& tr : tris) {
            Mat256 m1 = mat256_sdot(tr[0], 2*tr[1]), m2 = mat256_sdot(tr[0], 2*tr[1]+1);
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H[i][j] += g * (m1[i][j] + m2[i][j]);
        }
        struct St { double e; int pc; std::vector<double> v; };
        std::vector<St> all;
        for (int pc = 0; pc <= 8; ++pc) {
            const auto& st = pt8.states_by_pc[pc]; int n = static_cast<int>(st.size());
            std::vector<double> A(n * n);
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A[j * n + i] = H[st[i]][st[j]];
            std::vector<double> w(n); char jobz = 'V', uplo = 'U'; __LAPACK_int N = n, lwork = -1, info = 0; double wkopt = 0;
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
            lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
            for (int k = 0; k < n; ++k) {
                std::vector<double> fv(256, 0.0);
                for (int i = 0; i < n; ++i) fv[st[i]] = A[k * n + i];
                all.push_back({w[k], pc, std::move(fv)});
            }
        }
        std::sort(all.begin(), all.end(), [](const St& a, const St& b) {
            if (std::abs(a.e - b.e) > 1e-8) return a.e < b.e;
            return a.pc < b.pc;
        });
        assert(all[d_eff].e - all[d_eff - 1].e > 1e-4);
        V.assign(d_eff * 256, 0.0);
        for (int pc = 0; pc <= 8; ++pc) st_idx_pc[pc].clear();
        for (int k = 0; k < d_eff; ++k) {
            sz16[k] = all[k].pc - 4;
            for (int s = 0; s < 256; ++s) V[k * 256 + s] = all[k].v[s];
            st_idx_pc[all[k].pc].push_back(k);
        }
        sz16[d_eff] = 0;
        for (int pc = 0; pc <= 8; ++pc) {
            int nr = static_cast<int>(st_idx_pc[pc].size()), nc = static_cast<int>(pt8.states_by_pc[pc].size());
            V_pc[pc].assign(nr * nc, 0.0);
            for (int r = 0; r < nr; ++r) {
                int k = st_idx_pc[pc][r];
                for (int c = 0; c < nc; ++c) V_pc[pc][r * nc + c] = V[k * 256 + pt8.states_by_pc[pc][c]];
            }
        }
        for (int tp = 0; tp < 3; ++tp) {
            std::vector<double> St256(256 * 256, 0.0);
            for (int sp = 0; sp < 8; ++sp) {
                auto m = make_spin_256(sp, tp);
                for (int i = 0; i < 65536; ++i) St256[i] += m[i];
            }
            std::vector<double> tmp(d_eff * 256, 0.0), eig(d_eff * d_eff, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d_eff, 256, 256, 1.0, V.data(), 256, St256.data(), 256, 0.0, tmp.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d_eff, d_eff, 256, 1.0, tmp.data(), 256, V.data(), 256, 0.0, eig.data(), d_eff);
            S16[tp].assign(D * D, 0.0);
            for (int i = 0; i < d_eff; ++i) for (int j = 0; j < d_eff; ++j) S16[tp][i * D + j] = eig[i * d_eff + j];
        }
        R90_16.assign(D * D, 0.0);
        for (int a = 0; a < d_eff; ++a) for (int b = 0; b < d_eff; ++b) {
            double s = 0.0;
            for (int x = 0; x < 256; ++x) s += V[a * 256 + r90[x]] * V[b * 256 + x];
            R90_16[a * D + b] = s;
        }
        R90_16[d_eff * D + d_eff] = 1.0;
    }
};

struct SU2Proj256 {
    int dim; std::vector<int> idx_map;
    std::array<int, 3> mults{};
    std::array<std::vector<std::vector<double>>, 3> U;
    void init(int btype, const std::array<int, 16>& sz16, const std::array<std::vector<double>, 3>& S16) {
        idx_map.clear();
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j)
            if (((i == 15 ? 2 : 0) + (j == 15 ? 1 : 0)) == btype) idx_map.push_back(i * 16 + j);
        dim = static_cast<int>(idx_map.size());
        std::vector<int> szt(dim);
        for (int k = 0; k < dim; ++k) szt[k] = sz16[idx_map[k] / 16] + sz16[idx_map[k] % 16];
        std::vector<double> Sp(dim * dim, 0.0), Sm(dim * dim, 0.0), S2(dim * dim, 0.0);
        for (int r = 0; r < dim; ++r) {
            int i1 = idx_map[r] / 16, j1 = idx_map[r] % 16;
            for (int c = 0; c < dim; ++c) {
                int i2 = idx_map[c] / 16, j2 = idx_map[c] % 16;
                double vp = 0.0, vm = 0.0;
                if (j1 == j2) { vp += S16[1][i1 * 16 + i2]; vm += S16[2][i1 * 16 + i2]; }
                if (i1 == i2) { vp += S16[1][j1 * 16 + j2]; vm += S16[2][j1 * 16 + j2]; }
                Sp[r * dim + c] = vp; Sm[r * dim + c] = vm;
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, dim, dim, 1.0, Sm.data(), dim, Sp.data(), dim, 0.0, S2.data(), dim);
        for (int r = 0; r < dim; ++r) S2[r * dim + r] += szt[r] * (szt[r] + 1.0);
        for (int S = 0; S <= 2; ++S) {
            std::vector<int> hw_idx;
            for (int r = 0; r < dim; ++r) if (szt[r] == S) hw_idx.push_back(r);
            int nh = static_cast<int>(hw_idx.size());
            if (nh == 0) { mults[S] = 0; continue; }
            std::vector<double> A(nh * nh);
            for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) A[b * nh + a] = S2[hw_idx[a] * dim + hw_idx[b]];
            std::vector<double> w(nh); char jobz = 'V', uplo = 'U'; __LAPACK_int N = nh, lwork = -1, info = 0; double wkopt = 0;
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
            lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(dim, 0.0);
                for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
                hw_vecs.push_back(std::move(v));
            }
            int mult = static_cast<int>(hw_vecs.size()); mults[S] = mult;
            if (mult == 0) continue;
            if (btype == 0 && S == 0) {
                std::vector<std::vector<double>> gs;
                std::vector<double> e0(dim, 0.0); e0[0] = 1.0; gs.push_back(e0);
                for (auto v : hw_vecs) {
                    for (const auto& u : gs) { double c = cblas_ddot(dim, u.data(), 1, v.data(), 1); cblas_daxpy(dim, -c, u.data(), 1, v.data(), 1); }
                    double nrm = std::sqrt(cblas_ddot(dim, v.data(), 1, v.data(), 1));
                    if (nrm > 1e-6) { cblas_dscal(dim, 1.0 / nrm, v.data(), 1); gs.push_back(v); }
                }
                hw_vecs = std::move(gs);
            }
            U[S].resize(2 * S + 1); U[S][2 * S].assign(mult * dim, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < dim; ++c) U[S][2 * S][a * dim + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U[S][M + S].assign(mult * dim, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, dim, dim, 1.0 / denom, Sm.data(), dim,
                                &U[S][M + 1 + S][a * dim], 1, 0.0, &U[S][M + S][a * dim], 1);
            }
        }
    }
    void project(std::vector<double>& M256, bool zero_00) const {
        std::vector<double> B(dim * dim, 0.0);
        for (int r = 0; r < dim; ++r) for (int c = 0; c < dim; ++c)
            B[r * dim + c] = 0.5 * (M256[idx_map[r] * 256 + idx_map[c]] + M256[idx_map[c] * 256 + idx_map[r]]);
        std::vector<double> out(dim * dim, 0.0), tmp, OS;
        for (int S = 0; S <= 2; ++S) {
            int mult = mults[S]; if (mult == 0) continue;
            int nM = 2 * S + 1; OS.assign(mult * mult, 0.0); tmp.resize(mult * dim);
            for (int M = -S; M <= S; ++M) {
                const double* Usm = U[S][M + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dim, dim, 1.0, Usm, dim, B.data(), dim, 0.0, tmp.data(), dim);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, dim, 1.0 / nM, tmp.data(), dim, Usm, dim, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b)
                OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (zero_00 && S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int M = -S; M <= S; ++M) {
                const double* Usm = U[S][M + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dim, mult, 1.0, OS.data(), mult, Usm, dim, 0.0, tmp.data(), dim);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dim, dim, mult, 1.0, Usm, dim, tmp.data(), dim, 1.0, out.data(), dim);
            }
        }
        for (int r = 0; r < dim; ++r) for (int c = 0; c < dim; ++c)
            M256[idx_map[r] * 256 + idx_map[c]] = out[r * dim + c];
    }
};

struct LiftHelper16 {
    const Plaq4Basis* pb;
    const std::array<std::vector<int>, 9>* tab;
    const std::array<int, 9>* nA;
    const std::array<int, 9>* nB;
    std::vector<std::pair<int,int>> pp_sz0;
    int n_pp0 = 0;
    std::array<std::vector<int>, 9> pp_slot_of_ab;

    void init(const Plaq4Basis& pb_, const std::array<std::vector<int>, 9>& tab_,
              const std::array<int, 9>& nA_, const std::array<int, 9>& nB_) {
        pb = &pb_; tab = &tab_; nA = &nA_; nB = &nB_;
        for (int a = 0; a < 15; ++a) for (int b = 0; b < 15; ++b)
            if (pb->sz16[a] + pb->sz16[b] == 0) pp_sz0.emplace_back(a, b);
        n_pp0 = static_cast<int>(pp_sz0.size());
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA;
            int da = static_cast<int>(pb->st_idx_pc[pcA].size()), db = static_cast<int>(pb->st_idx_pc[pcB].size());
            pp_slot_of_ab[pcA].resize(da * db);
            for (int ia = 0; ia < da; ++ia) for (int ib = 0; ib < db; ++ib) {
                int a = pb->st_idx_pc[pcA][ia], b = pb->st_idx_pc[pcB][ib];
                int pos = -1;
                for (int k = 0; k < n_pp0; ++k) if (pp_sz0[k].first == a && pp_sz0[k].second == b) { pos = k; break; }
                pp_slot_of_ab[pcA][ia * db + ib] = pos;
            }
        }
    }

    struct PrecompM {
        std::vector<double> M_PP0;
        std::array<std::vector<double>, 9> M_PQ_pc, M_QP_pc;
        double mQQ = 0.0;
    };

    PrecompM prepare(const std::vector<double>& M256) const {
        PrecompM pm;
        pm.M_PP0.assign(n_pp0 * n_pp0, 0.0);
        for (int r = 0; r < n_pp0; ++r) for (int c = 0; c < n_pp0; ++c)
            pm.M_PP0[r * n_pp0 + c] = M256[(pp_sz0[r].first * 16 + pp_sz0[r].second) * 256 + (pp_sz0[c].first * 16 + pp_sz0[c].second)];
        for (int pc = 0; pc <= 8; ++pc) {
            int na = static_cast<int>(pb->st_idx_pc[pc].size());
            pm.M_PQ_pc[pc].assign(na * na, 0.0); pm.M_QP_pc[pc].assign(na * na, 0.0);
            for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) {
                int ir = pb->st_idx_pc[pc][r], ic = pb->st_idx_pc[pc][c];
                pm.M_PQ_pc[pc][r * na + c] = M256[(ir * 16 + 15) * 256 + (ic * 16 + 15)];
                pm.M_QP_pc[pc][r * na + c] = M256[(15 * 16 + ir) * 256 + (15 * 16 + ic)];
            }
        }
        pm.mQQ = M256[255 * 256 + 255];
        return pm;
    }

    void sub_lift(const PrecompM& pm, const std::vector<double>& x, std::vector<double>& y) const {
        std::vector<double> x_pp0(n_pp0, 0.0), y_pp0(n_pp0, 0.0);
        std::array<std::vector<double>, 9> Xblk, Xpp, Xpq, Xqp;
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA;
            int na = (*nA)[pcA], nb = (*nB)[pcA];
            int dA = static_cast<int>(pb->st_idx_pc[pcA].size()), dB = static_cast<int>(pb->st_idx_pc[pcB].size());
            Xblk[pcA].resize(na * nb);
            for (int i = 0; i < na * nb; ++i) Xblk[pcA][i] = x[(*tab)[pcA][i]];
            if (dA > 0) {
                Xpq[pcA].assign(dA * nb, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nb, na, 1.0, pb->V_pc[pcA].data(), na, Xblk[pcA].data(), nb, 0.0, Xpq[pcA].data(), nb);
            }
            if (dB > 0) {
                Xqp[pcA].assign(na * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, dB, nb, 1.0, Xblk[pcA].data(), nb, pb->V_pc[pcB].data(), nb, 0.0, Xqp[pcA].data(), dB);
            }
            if (dA > 0 && dB > 0) {
                Xpp[pcA].assign(dA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nb, 1.0, Xpq[pcA].data(), nb, pb->V_pc[pcB].data(), nb, 0.0, Xpp[pcA].data(), dB);
                for (int i = 0; i < dA * dB; ++i) x_pp0[pp_slot_of_ab[pcA][i]] = Xpp[pcA][i];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nb, dB, -1.0, Xpp[pcA].data(), dB, pb->V_pc[pcB].data(), nb, 1.0, Xpq[pcA].data(), nb);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, na, dB, dA, -1.0, pb->V_pc[pcA].data(), na, Xpp[pcA].data(), dB, 1.0, Xqp[pcA].data(), dB);
            }
        }
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n_pp0, n_pp0, 1.0, pm.M_PP0.data(), n_pp0, x_pp0.data(), 1, 0.0, y_pp0.data(), 1);
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA;
            int na = (*nA)[pcA], nb = (*nB)[pcA];
            int dA = static_cast<int>(pb->st_idx_pc[pcA].size()), dB = static_cast<int>(pb->st_idx_pc[pcB].size());
            std::vector<double> Yblk(na * nb, 0.0);
            if (std::abs(pm.mQQ) > 1e-14) {
                std::vector<double> Xqq = Xblk[pcA];
                if (dA > 0) cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, na, nb, dA, -1.0, pb->V_pc[pcA].data(), na, Xpq[pcA].data(), nb, 1.0, Xqq.data(), nb);
                if (dB > 0) cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, nb, dB, -1.0, Xqp[pcA].data(), dB, pb->V_pc[pcB].data(), nb, 1.0, Xqq.data(), nb);
                if (dA > 0 && dB > 0) {
                    std::vector<double> t(dA * nb, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nb, dB, 1.0, Xpp[pcA].data(), dB, pb->V_pc[pcB].data(), nb, 0.0, t.data(), nb);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, na, nb, dA, -1.0, pb->V_pc[pcA].data(), na, t.data(), nb, 1.0, Xqq.data(), nb);
                }
                cblas_daxpy(na * nb, pm.mQQ, Xqq.data(), 1, Yblk.data(), 1);
            }
            if (dA > 0) {
                std::vector<double> Ypq(dA * nb, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nb, dA, 1.0, pm.M_PQ_pc[pcA].data(), dA, Xpq[pcA].data(), nb, 0.0, Ypq.data(), nb);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, na, nb, dA, 1.0, pb->V_pc[pcA].data(), na, Ypq.data(), nb, 1.0, Yblk.data(), nb);
            }
            if (dB > 0) {
                std::vector<double> Yqp(na * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, dB, dB, 1.0, Xqp[pcA].data(), dB, pm.M_QP_pc[pcB].data(), dB, 0.0, Yqp.data(), dB);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, nb, dB, 1.0, Yqp.data(), dB, pb->V_pc[pcB].data(), nb, 1.0, Yblk.data(), nb);
            }
            if (dA > 0 && dB > 0) {
                std::vector<double> Ypp(dA * dB, 0.0), t(dA * nb, 0.0);
                for (int i = 0; i < dA * dB; ++i) Ypp[i] = y_pp0[pp_slot_of_ab[pcA][i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nb, dB, 1.0, Ypp.data(), dB, pb->V_pc[pcB].data(), nb, 0.0, t.data(), nb);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, na, nb, dA, 1.0, pb->V_pc[pcA].data(), na, t.data(), nb, 1.0, Yblk.data(), nb);
            }
            for (int i = 0; i < na * nb; ++i) y[(*tab)[pcA][i]] -= Yblk[i];
        }
    }

    void accum_neg_grad(const std::vector<double>& v, double wt, std::vector<double>& GM) const {
        std::vector<double> v_pp0(n_pp0, 0.0); double gQQ = 0.0;
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA;
            int na = (*nA)[pcA], nb = (*nB)[pcA];
            int dA = static_cast<int>(pb->st_idx_pc[pcA].size()), dB = static_cast<int>(pb->st_idx_pc[pcB].size());
            std::vector<double> Xblk(na * nb), Xpq, Xqp, Xpp;
            for (int i = 0; i < na * nb; ++i) Xblk[i] = v[(*tab)[pcA][i]];
            if (dA > 0) { Xpq.assign(dA * nb, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nb, na, 1.0, pb->V_pc[pcA].data(), na, Xblk.data(), nb, 0.0, Xpq.data(), nb); }
            if (dB > 0) { Xqp.assign(na * dB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, dB, nb, 1.0, Xblk.data(), nb, pb->V_pc[pcB].data(), nb, 0.0, Xqp.data(), dB); }
            if (dA > 0 && dB > 0) {
                Xpp.assign(dA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nb, 1.0, Xpq.data(), nb, pb->V_pc[pcB].data(), nb, 0.0, Xpp.data(), dB);
                for (int i = 0; i < dA * dB; ++i) v_pp0[pp_slot_of_ab[pcA][i]] = Xpp[i];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nb, dB, -1.0, Xpp.data(), dB, pb->V_pc[pcB].data(), nb, 1.0, Xpq.data(), nb);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, na, dB, dA, -1.0, pb->V_pc[pcA].data(), na, Xpp.data(), dB, 1.0, Xqp.data(), dB);
            }
            if (dA > 0) {
                std::vector<double> GPQ(dA * dA, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dA, nb, -wt, Xpq.data(), nb, Xpq.data(), nb, 0.0, GPQ.data(), dA);
                for (int a = 0; a < dA; ++a) for (int b = 0; b < dA; ++b)
                    GM[(pb->st_idx_pc[pcA][a] * 16 + 15) * 256 + (pb->st_idx_pc[pcA][b] * 16 + 15)] += GPQ[a * dA + b];
            }
            if (dB > 0) {
                std::vector<double> GQP(dB * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dB, dB, na, -wt, Xqp.data(), dB, Xqp.data(), dB, 0.0, GQP.data(), dB);
                for (int a = 0; a < dB; ++a) for (int b = 0; b < dB; ++b)
                    GM[(15 * 16 + pb->st_idx_pc[pcB][a]) * 256 + (15 * 16 + pb->st_idx_pc[pcB][b])] += GQP[a * dB + b];
            }
            std::vector<double> Xqq = Xblk;
            if (dA > 0) cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, na, nb, dA, -1.0, pb->V_pc[pcA].data(), na, Xpq.data(), nb, 1.0, Xqq.data(), nb);
            if (dB > 0) cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, nb, dB, -1.0, Xqp.data(), dB, pb->V_pc[pcB].data(), nb, 1.0, Xqq.data(), nb);
            if (dA > 0 && dB > 0) {
                std::vector<double> t(dA * nb, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nb, dB, 1.0, Xpp.data(), dB, pb->V_pc[pcB].data(), nb, 0.0, t.data(), nb);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, na, nb, dA, -1.0, pb->V_pc[pcA].data(), na, t.data(), nb, 1.0, Xqq.data(), nb);
            }
            gQQ += cblas_ddot(na * nb, Xqq.data(), 1, Xqq.data(), 1);
        }
        for (int a = 0; a < n_pp0; ++a) for (int b = 0; b < n_pp0; ++b)
            GM[(pp_sz0[a].first * 16 + pp_sz0[a].second) * 256 + (pp_sz0[b].first * 16 + pp_sz0[b].second)] -= wt * v_pp0[a] * v_pp0[b];
        GM[255 * 256 + 255] -= wt * gQQ;
    }
};

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    PopTable pt12(12), pt8(8), pt6(6);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);
    Sz0Space sp18(18), sp16(16);

    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
    r2x4_A.init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    r2x4_B.init({{{4,0}, {5,0}, {6,0}, {7,0}}});
    r2x4_mid.init({{{4,1}, {1,0}, {2,1}, {7,0}}});

    std::array<Rect6Map18, 4> rects;
    rects[0].init(sp18, pt12, pt6, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
    rects[1].init(sp18, pt12, pt6, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
    rects[2].init(sp18, pt12, pt6, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
    rects[3].init(sp18, pt12, pt6, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);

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

    std::array<std::vector<int>, 9> r2x4_tab;
    std::array<int, 9> r2x4_nA{}, r2x4_nB{};
    for (int pcA = 0; pcA <= 8; ++pcA) {
        int pcB = 8 - pcA;
        r2x4_nA[pcA] = static_cast<int>(pt8.states_by_pc[pcA].size());
        r2x4_nB[pcA] = static_cast<int>(pt8.states_by_pc[pcB].size());
        r2x4_tab[pcA].resize(r2x4_nA[pcA] * r2x4_nB[pcA]);
        for (int a = 0; a < r2x4_nA[pcA]; ++a) {
            uint32_t sA = pt8.states_by_pc[pcA][a];
            for (int b = 0; b < r2x4_nB[pcA]; ++b) {
                uint32_t sB = pt8.states_by_pc[pcB][b];
                r2x4_tab[pcA][a * r2x4_nB[pcA] + b] = sp16.state_to_idx[sA | (sB << 8)];
            }
        }
    }

    // Cube8_3D vertical bonds: (0,4), (1,7), (2,6), (3,5) -> 16 spin-spin bonds
    std::vector<std::pair<int, int>> z_bonds;
    const int z_pairs[4][2] = {{0, 4}, {1, 7}, {2, 6}, {3, 5}};
    for (auto& zp : z_pairs)
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b)
            z_bonds.emplace_back(2 * zp[0] + a, 2 * zp[1] + b);

    Plaq4Basis pb; pb.init(0.650, pt8, proj8.r90);
    const int D = Plaq4Basis::D;
    LiftHelper16 lift16; lift16.init(pb, r2x4_tab, r2x4_nA, r2x4_nB);

    std::array<SU2Proj256, 4> projM;
    for (int bt = 0; bt < 4; ++bt) projM[bt].init(bt, pb.sz16, pb.S16);
    // R90_opp = R90_16 \otimes R90_16^T for C4 symmetry of M2_Z (since z=0 CCW and z=1 CW rotate opposite!)
    std::vector<double> R90_opp(256 * 256, 0.0);
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j)
        for (int k = 0; k < 16; ++k) for (int l = 0; l < 16; ++l)
            R90_opp[(i * 16 + j) * 256 + (k * 16 + l)] = pb.R90_16[i * 16 + k] * pb.R90_16[l * 16 + j];

    auto project_M256 = [&](std::vector<double>& M, bool c4_opp = false) {
        for (int r = 0; r < 256; ++r) {
            int btr = (r / 16 == 15 ? 2 : 0) + (r % 16 == 15 ? 1 : 0);
            for (int c = 0; c < 256; ++c) {
                int btc = (c / 16 == 15 ? 2 : 0) + (c % 16 == 15 ? 1 : 0);
                if (btr != btc) M[r * 256 + c] = 0.0;
            }
        }
        for (int bt = 0; bt < 4; ++bt) projM[bt].project(M, bt == 0);
        if (c4_opp) {
            std::vector<double> acc = M, cur = M, tmp(65536, 0.0), nxt(65536, 0.0);
            for (int k = 0; k < 3; ++k) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, R90_opp.data(), 256, cur.data(), 256, 0.0, tmp.data(), 256);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 256, 256, 256, 1.0, tmp.data(), 256, R90_opp.data(), 256, 0.0, nxt.data(), 256);
                for (int i = 0; i < 65536; ++i) acc[i] += nxt[i];
                cur = nxt;
            }
            for (int i = 0; i < 65536; ++i) M[i] = 0.25 * acc[i];
        }
    };

    std::vector<std::array<uint8_t, 4>> st3; st3.reserve(20000);
    std::vector<int> map3(65536, -1);
    for (int b0 = 0; b0 < D; ++b0) for (int b1 = 0; b1 < D; ++b1)
    for (int b2 = 0; b2 < D; ++b2) for (int b3 = 0; b3 < D; ++b3) {
        if (pb.sz16[b0] + pb.sz16[b1] + pb.sz16[b2] + pb.sz16[b3] == 0) {
            int code = (((b0 * 16 + b1) * 16 + b2) * 16 + b3);
            map3[code] = static_cast<int>(st3.size());
            st3.push_back({(uint8_t)b0, (uint8_t)b1, (uint8_t)b2, (uint8_t)b3});
        }
    }
    int dim3 = static_cast<int>(st3.size()), zero3 = map3[0];
    const int edge_u[4] = {0, 2, 0, 1}, edge_v[4] = {1, 3, 2, 3};
    struct EdgeMapL3 {
        std::array<std::vector<int>, 5> idx_tab, pair_codes;
        std::array<int, 5> n_act{}, n_env{};
    };
    std::array<EdgeMapL3, 4> emaps;
    for (int e = 0; e < 4; ++e) {
        int u = edge_u[e], v = edge_v[e];
        std::array<int, 2> env_pos{}; int ep = 0;
        for (int p = 0; p < 4; ++p) if (p != u && p != v) env_pos[ep++] = p;
        for (int sp = -2; sp <= 2; ++sp) {
            int sidx = sp + 2;
            std::vector<std::pair<int, int>> act, env;
            for (int a = 0; a < D; ++a) for (int b = 0; b < D; ++b) {
                if (pb.sz16[a] + pb.sz16[b] == sp) act.emplace_back(a, b);
                if (pb.sz16[a] + pb.sz16[b] == -sp) env.emplace_back(a, b);
            }
            emaps[e].n_act[sidx] = static_cast<int>(act.size());
            emaps[e].n_env[sidx] = static_cast<int>(env.size());
            emaps[e].pair_codes[sidx].resize(act.size());
            for (size_t a = 0; a < act.size(); ++a) emaps[e].pair_codes[sidx][a] = act[a].first * D + act[a].second;
            emaps[e].idx_tab[sidx].resize(act.size() * env.size());
            for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                int cfg[4]; cfg[u] = act[a].first; cfg[v] = act[a].second;
                cfg[env_pos[0]] = env[b].first; cfg[env_pos[1]] = env[b].second;
                emaps[e].idx_tab[sidx][a * env.size() + b] = map3[(((cfg[0]*16+cfg[1])*16+cfg[2])*16+cfg[3])];
            }
        }
    }
    std::vector<double> R90_2(256 * 256, 0.0);
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j)
        for (int k = 0; k < 16; ++k) for (int l = 0; l < 16; ++l)
            R90_2[(i * 16 + j) * 256 + (k * 16 + l)] = pb.R90_16[i * 16 + k] * pb.R90_16[j * 16 + l];

    // Warm-start from rg16_2d_best.bin!
    Mat256 O4 = mat256_zero(), W_P_xy = mat256_zero(), W_P_z = mat256_zero(), W_B = mat256_zero();
    Op12 O6; O6.init(pt12);
    std::vector<double> M2_H(65536, 0.0), M2_Z(65536, 0.0);
    {
        std::ifstream fin("rg16_2d_best.bin", std::ios::binary); assert(fin.good());
        double g_saved = 0; fin.read(reinterpret_cast<char*>(&g_saved), sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_P_xy[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_B[i].data()), 256 * sizeof(double));
        fin.read(reinterpret_cast<char*>(M2_H.data()), 65536 * sizeof(double));
        for (int pc = 0; pc <= 12; ++pc) fin.read(reinterpret_cast<char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
        std::cout << "Loaded 2D warm-start from rg16_2d_best.bin (g=" << g_saved << ")" << std::endl;
    }

    // Smart initialization of W_P_z = 0.60 * Q * H_pt * Q (ZERO on P!)
    {
        std::vector<double> Qmat(256 * 256, 0.0), Hpt(256 * 256, 0.0), tmp(256 * 256, 0.0), QH(256 * 256, 0.0);
        for (int i = 0; i < 256; ++i) Qmat[i * 256 + i] = 1.0;
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, 15, -1.0, pb.V.data(), 256, pb.V.data(), 256, 1.0, Qmat.data(), 256);
        for (int d = 0; d < 4; ++d) {
            Mat256 pt = mat256_sdot(2*d, 2*d+1);
            for (int i = 0; i < 256; ++i) { pt[i][i] += 0.75; for (int j = 0; j < 256; ++j) Hpt[i * 256 + j] += pt[i][j]; }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, Qmat.data(), 256, Hpt.data(), 256, 0.0, tmp.data(), 256);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 0.60, tmp.data(), 256, Qmat.data(), 256, 0.0, QH.data(), 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) W_P_z[i][j] = QH[i * 256 + j];
        W_P_z = proj8.project_c4_sym(W_P_z);
    }

    // Smart initialization of M2_Z = P_A P_B (h * H_z) P_A P_B - 0.025 * (P_A P_B - |0,0><0,0|)
    const double h_val = 0.090;
    {
        // Compute T_d^a (a = z, +, -) in the 15-state P basis for d = 0..3
        std::array<std::array<std::vector<double>, 3>, 4> Tp;
        for (int d = 0; d < 4; ++d) {
            for (int tp = 0; tp < 3; ++tp) {
                auto m0 = make_spin_256(2*d, tp), m1 = make_spin_256(2*d+1, tp);
                for (int i = 0; i < 65536; ++i) m0[i] += m1[i];
                std::vector<double> tmp(15 * 256, 0.0);
                Tp[d][tp].assign(15 * 15, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 15, 256, 256, 1.0, pb.V.data(), 256, m0.data(), 256, 0.0, tmp.data(), 256);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 15, 15, 256, 1.0, tmp.data(), 256, pb.V.data(), 256, 0.0, Tp[d][tp].data(), 15);
            }
        }
        const int zp_loc[4][2] = {{0, 0}, {1, 3}, {2, 2}, {3, 1}};
        for (int a1 = 0; a1 < 15; ++a1) for (int b1 = 0; b1 < 15; ++b1)
        for (int a2 = 0; a2 < 15; ++a2) for (int b2 = 0; b2 < 15; ++b2) {
            double v = 0.0;
            for (auto& zp : zp_loc) {
                int da = zp[0], db = zp[1];
                v += Tp[da][0][a1*15+a2] * Tp[db][0][b1*15+b2]
                   + 0.5 * Tp[da][1][a1*15+a2] * Tp[db][2][b1*15+b2]
                   + 0.5 * Tp[da][2][a1*15+a2] * Tp[db][1][b1*15+b2];
            }
            M2_Z[(a1*16+b1)*256 + (a2*16+b2)] = h_val * v;
        }
        for (int a = 0; a < 15; ++a) for (int b = 0; b < 15; ++b)
            if (a != 0 || b != 0) M2_Z[(a*16+b)*256 + (a*16+b)] -= 0.025;
        project_M256(M2_Z, true);
    }

    for (double g_test : {0.630}) {
        std::cout << "\n=== PHASE 21A: 3D 4-CLUSTER RG (NO L3_2D SPLIT) g=" << g_test << ", h=" << h_val << " ===" << std::endl;
        Mat256 vel4 = mat256_zero(), velWPxy = mat256_zero(), velWPz = mat256_zero(), velWB = mat256_zero();
        Mat256 best_O4 = O4, best_WPxy = W_P_xy, best_WPz = W_P_z, best_WB = W_B;
        Op12 vel6 = O6; vel6.zero(); Op12 best_O6 = O6;
        std::vector<double> velMH(65536, 0.0), velMZ(65536, 0.0);
        std::vector<double> best_MH = M2_H, best_MZ = M2_Z;
        double best_min = -1e9, lr = 0.015;
        int no_imp = 0;
        std::vector<double> wv1, wv2h, wv2z, wv3;

        for (int step = 1; step <= 1200; ++step) {
            // L1: C_diamond9
            Mat256 M_sq[4];
            for (int q = 0; q < 4; ++q)
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                    M_sq[q][i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + O4[i][j];
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                double wp = 0.125 * (W_P_xy[i][j] + W_P_z[i][j]);
                M_sq[0][i][j] -= wp; M_sq[1][i][j] -= wp;
                M_sq[2][i][j] -= 0.25 * W_B[i][j]; M_sq[3][i][j] -= 0.25 * W_B[i][j];
            }
            SparseMat256 sm_sq[4];
            for (int q = 0; q < 4; ++q) sm_sq[q] = SparseMat256::from_dense(M_sq[q]);

            auto mv1 = [&](const std::vector<double>& x, std::vector<double>& y) {
                const int dim = static_cast<int>(sp18.states.size());
                y.assign(dim, 0.0);
                int nt = 10; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, lo, hi]() {
                        for (int k = lo; k < hi; ++k) {
                            uint32_t s = sp18.states[k]; double acc = 0.0;
                            for (int q = 0; q < 4; ++q) {
                                int p = sqs[q].extract(s); uint32_t base = s & sqs[q].mask_clear;
                                for (const auto& [col, val] : sm_sq[q].rows[p])
                                    acc += val * x[sp18.state_to_idx[base | sqs[q].scatter[col]]];
                            }
                            y[k] = acc;
                        }
                    });
                }
                for (auto& th : ts) th.join();
                std::vector<double> Xbuf, Ybuf;
                for (int r = 0; r < 4; ++r) {
                    double sgn = rects[r].sign;
                    for (int pc = 3; pc <= 9; ++pc) {
                        int na = rects[r].n_act[pc], ne = rects[r].n_env[pc];
                        const auto& tab = rects[r].idx_table[pc];
                        Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                        for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, sgn, O6.blk[pc].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                        for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
                    }
                }
            };

            SparseMat256 sm_WPxy = SparseMat256::from_dense(W_P_xy);
            SparseMat256 sm_WPz = SparseMat256::from_dense(W_P_z);
            SparseMat256 sm_WB = SparseMat256::from_dense(W_B);
            auto pm_H = lift16.prepare(M2_H);
            auto pm_Z = lift16.prepare(M2_Z);

            auto mv2h = [&](const std::vector<double>& x, std::vector<double>& y) {
                const int dim = static_cast<int>(sp16.states.size());
                y.assign(dim, 0.0);
                int nt = 8; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, lo, hi]() {
                        for (int k = lo; k < hi; ++k) {
                            uint32_t s = sp16.states[k]; double acc = 0.0;
                            { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                              for (const auto& [col, val] : sm_WPxy.rows[p]) acc += 0.25 * val * x[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                            { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                              for (const auto& [col, val] : sm_WPxy.rows[p]) acc += 0.25 * val * x[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                            { int p = r2x4_mid.extract(s); uint32_t base = s & r2x4_mid.mask_clear;
                              for (const auto& [col, val] : sm_WB.rows[p]) acc += val * x[sp16.state_to_idx[base | r2x4_mid.scatter[col]]]; }
                            y[k] = acc;
                        }
                    });
                }
                for (auto& th : ts) th.join();
                lift16.sub_lift(pm_H, x, y);
            };

            auto mv2z = [&](const std::vector<double>& x, std::vector<double>& y) {
                const int dim = static_cast<int>(sp16.states.size());
                y.assign(dim, 0.0);
                int nt = 8; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, lo, hi]() {
                        for (int k = lo; k < hi; ++k) {
                            uint32_t s = sp16.states[k]; double acc = 0.0;
                            { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                              for (const auto& [col, val] : sm_WPz.rows[p]) acc += 0.5 * val * x[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                            { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                              for (const auto& [col, val] : sm_WPz.rows[p]) acc += 0.5 * val * x[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                            for (const auto& [u, v] : z_bonds) {
                                uint32_t mu = 1u << u, mv = 1u << v;
                                if (((s & mu) != 0) == ((s & mv) != 0)) acc += 0.25 * h_val * x[k];
                                else { acc -= 0.25 * h_val * x[k]; acc += 0.5 * h_val * x[sp16.state_to_idx[s ^ mu ^ mv]]; }
                            }
                            y[k] = acc;
                        }
                    });
                }
                for (auto& th : ts) th.join();
                lift16.sub_lift(pm_Z, x, y);
            };

            // L3_3D: SuperPlaq2x1x2 (100% of M2_H goes here!)
            std::vector<double> tmpR(65536, 0.0), M2_top(65536, 0.0);
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, 256, 1.0, R90_2.data(), 256, M2_H.data(), 256, 0.0, tmpR.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, tmpR.data(), 256, R90_2.data(), 256, 0.0, M2_top.data(), 256);

            const std::vector<double>* M_3d_ptr[4] = {&M2_H, &M2_top, &M2_Z, &M2_Z};
            const double c_3d[4] = {0.5, 0.5, 0.25, 0.25};
            std::array<std::array<std::vector<double>, 5>, 4> blk_3;
            for (int e = 0; e < 4; ++e) {
                const auto& Mref = *M_3d_ptr[e];
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps[e].n_act[sidx]; blk_3[e][sidx].resize(na * na);
                    const auto& pc = emaps[e].pair_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c)
                        blk_3[e][sidx][r * na + c] = c_3d[e] * Mref[pc[r] * 256 + pc[c]];
                }
            }
            auto mv3 = [&](const std::vector<double>& x, std::vector<double>& y) {
                y.assign(dim3, 0.0);
                std::vector<double> Xbuf, Ybuf;
                for (int e = 0; e < 4; ++e) for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx];
                    if (na == 0 || ne == 0) continue;
                    const auto& tab = emaps[e].idx_tab[sidx];
                    Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                    for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, blk_3[e][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                    for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
                }
            };

            auto r1 = lanczos_vec(static_cast<int>(sp18.states.size()), &sp18.phi_d, 0, mv1, 55, 6, wv1.empty() ? nullptr : &wv1);
            auto r2h = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, 0, mv2h, 55, 6, wv2h.empty() ? nullptr : &wv2h);
            auto r2z = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, 0, mv2z, 55, 6, wv2z.empty() ? nullptr : &wv2z);
            auto r3 = lanczos_vec(dim3, nullptr, zero3, mv3, 55, 6, wv3.empty() ? nullptr : &wv3);
            wv1 = r1.vecs[0]; wv2h = r2h.vecs[0]; wv2z = r2z.vecs[0]; wv3 = r3.vecs[0];

            double cur_min = std::min({r1.lam_min, r2h.lam_min, r2z.lam_min, r3.lam_min});
            if (cur_min > best_min + 1e-7) {
                best_min = cur_min; best_O4 = O4; best_O6 = O6; best_WPxy = W_P_xy; best_WPz = W_P_z; best_WB = W_B;
                best_MH = M2_H; best_MZ = M2_Z; no_imp = 0;
            } else no_imp++;

            if (step == 1 || step % 25 == 0 || cur_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  step " << std::setw(4) << step << ": L1=" << std::scientific << r1.lam_min
                          << " L2H=" << r2h.lam_min << " L2Z=" << r2z.lam_min << " L3=" << r3.lam_min
                          << " (best=" << best_min << ")" << std::fixed << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (best_min > 1.5e-4) {
                auto v1 = lanczos_vec(static_cast<int>(sp18.states.size()), &sp18.phi_d, 0, mv1, 80, 2, nullptr, 987654321ULL);
                auto v2h = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, 0, mv2h, 80, 2, nullptr, 987654321ULL);
                auto v2z = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, 0, mv2z, 80, 2, nullptr, 987654321ULL);
                auto v3 = lanczos_vec(dim3, nullptr, zero3, mv3, 80, 2, nullptr, 987654321ULL);
                if (std::min({v1.lam_min, v2h.lam_min, v2z.lam_min, v3.lam_min}) > 5e-5) {
                    std::cout << "  >>> CONFIRMED 3D 4-CLUSTER RG COLD-80 POSITIVE AT g=" << g_test << ", h=" << h_val
                              << "!! (L1=" << std::scientific << v1.lam_min << ", L2H=" << v2h.lam_min
                              << ", L2Z=" << v2z.lam_min << ", L3=" << v3.lam_min << ") <<<" << std::fixed << std::endl;
                    O4 = best_O4; O6 = best_O6; W_P_xy = best_WPxy; W_P_z = best_WPz; W_B = best_WB;
                    M2_H = best_MH; M2_Z = best_MZ;
                    std::ofstream fout("rg3d_21a_best.bin", std::ios::binary);
                    fout.write(reinterpret_cast<const char*>(&g_test), sizeof(double));
                    fout.write(reinterpret_cast<const char*>(&h_val), sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(O4[i].data()), 256 * sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(W_P_xy[i].data()), 256 * sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(W_P_z[i].data()), 256 * sizeof(double));
                    for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(W_B[i].data()), 256 * sizeof(double));
                    fout.write(reinterpret_cast<const char*>(M2_H.data()), 65536 * sizeof(double));
                    fout.write(reinterpret_cast<const char*>(M2_Z.data()), 65536 * sizeof(double));
                    for (int pc = 0; pc <= 12; ++pc) fout.write(reinterpret_cast<const char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
                    break;
                }
            }

            double beta = std::min(1200.0, std::max(80.0, 3.0 / std::max(5e-4, -cur_min)));
            double sw = 0.0;
            auto mk_w = [&](const std::vector<double>& ev) {
                std::vector<double> w(ev.size());
                for (size_t r = 0; r < ev.size(); ++r) { double d = ev[r] - cur_min; w[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w[r]; }
                return w;
            };
            auto w1 = mk_w(r1.evals), w2h = mk_w(r2h.evals), w2z = mk_w(r2z.evals), w3 = mk_w(r3.evals);
            for (double& x : w1) x /= sw; for (double& x : w2h) x /= sw; for (double& x : w2z) x /= sw; for (double& x : w3) x /= sw;

            Mat256 G4 = mat256_zero(), GWPxy = mat256_zero(), GWPz = mat256_zero(), GWB = mat256_zero();
            Op12 G6; G6.init(pt12);
            std::vector<double> GMH(65536, 0.0), GMtop(65536, 0.0), GMZ(65536, 0.0);
            static std::array<std::vector<int>, 9> pop8;
            static bool p8_init = false;
            if (!p8_init) { for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p); p8_init = true; }

            // Grad from L1
            for (size_t r = 0; r < w1.size(); ++r) if (w1[r] > 1e-4) {
                const auto& v = r1.vecs[r]; double wt = w1[r];
                std::vector<double> Vbuf;
                for (int q = 0; q < 4; ++q) {
                    double w = wt * rects[q].sign;
                    for (int pc = 3; pc <= 9; ++pc) {
                        int na = rects[q].n_act[pc], ne = rects[q].n_env[pc];
                        const auto& tab = rects[q].idx_table[pc]; Vbuf.resize(na * ne);
                        for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, w, Vbuf.data(), ne, Vbuf.data(), ne, 1.0, G6.blk[pc].data(), na);
                    }
                }
                const int dim1 = static_cast<int>(sp18.states.size());
                int nt = 10; std::vector<Mat256> l4(nt, mat256_zero()), lWP(nt, mat256_zero()), lWB(nt, mat256_zero());
                std::vector<std::thread> ts; int ch = (dim1 + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim1, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, t, lo, hi]() {
                        auto& R4 = l4[t]; auto& RWP = lWP[t]; auto& RWB = lWB[t];
                        for (int k = lo; k < hi; ++k) {
                            double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                            uint32_t s = sp18.states[k];
                            for (int q = 0; q < 4; ++q) {
                                int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                                uint32_t base = s & sqs[q].mask_clear;
                                for (int p2 : pop8[pc]) {
                                    double val = wt * vk * v[sp18.state_to_idx[base | sqs[q].scatter[p2]]];
                                    R4[p][p2] += val;
                                    if (q == 0 || q == 1) RWP[p][p2] -= 0.125 * val;
                                    else RWB[p][p2] -= 0.25 * val;
                                }
                            }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                    G4[i][j] += l4[t][i][j]; GWPxy[i][j] += lWP[t][i][j]; GWPz[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
                }
            }

            // Grad from L2_H
            for (size_t r = 0; r < w2h.size(); ++r) if (w2h[r] > 1e-4) {
                const auto& v = r2h.vecs[r]; double wt = w2h[r];
                const int dim2 = static_cast<int>(sp16.states.size());
                int nt = 8; std::vector<Mat256> lWP(nt, mat256_zero()), lWB(nt, mat256_zero());
                std::vector<std::thread> ts; int ch = (dim2 + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim2, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, t, lo, hi]() {
                        auto& RWP = lWP[t]; auto& RWB = lWB[t];
                        for (int k = lo; k < hi; ++k) {
                            double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                            uint32_t s = sp16.states[k];
                            { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                              for (int p2 : pop8[pc]) RWP[p][p2] += 0.25 * wt * vk * v[sp16.state_to_idx[base | r2x4_A.scatter[p2]]]; }
                            { int p = r2x4_B.extract(s); int pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                              for (int p2 : pop8[pc]) RWP[p][p2] += 0.25 * wt * vk * v[sp16.state_to_idx[base | r2x4_B.scatter[p2]]]; }
                            { int p = r2x4_mid.extract(s); int pc = __builtin_popcount(p); uint32_t base = s & r2x4_mid.mask_clear;
                              for (int p2 : pop8[pc]) RWB[p][p2] += wt * vk * v[sp16.state_to_idx[base | r2x4_mid.scatter[p2]]]; }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                    GWPxy[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
                }
                lift16.accum_neg_grad(v, wt, GMH);
            }

            // Grad from L2_Z
            for (size_t r = 0; r < w2z.size(); ++r) if (w2z[r] > 1e-4) {
                const auto& v = r2z.vecs[r]; double wt = w2z[r];
                const int dim2 = static_cast<int>(sp16.states.size());
                int nt = 8; std::vector<Mat256> lWP(nt, mat256_zero());
                std::vector<std::thread> ts; int ch = (dim2 + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim2, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, t, lo, hi]() {
                        auto& RWP = lWP[t];
                        for (int k = lo; k < hi; ++k) {
                            double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                            uint32_t s = sp16.states[k];
                            { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                              for (int p2 : pop8[pc]) RWP[p][p2] += 0.5 * wt * vk * v[sp16.state_to_idx[base | r2x4_A.scatter[p2]]]; }
                            { int p = r2x4_B.extract(s); int pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                              for (int p2 : pop8[pc]) RWP[p][p2] += 0.5 * wt * vk * v[sp16.state_to_idx[base | r2x4_B.scatter[p2]]]; }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) GWPz[i][j] += lWP[t][i][j];
                lift16.accum_neg_grad(v, wt, GMZ);
            }

            // Grad from L3_3D
            std::vector<double>* G3d_dst[4] = {&GMH, &GMtop, &GMZ, &GMZ};
            for (size_t r = 0; r < w3.size(); ++r) if (w3[r] > 1e-4) {
                const auto& v = r3.vecs[r]; double wt = w3[r];
                std::vector<double> Vbuf, Gblk;
                for (int e = 0; e < 4; ++e) for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx];
                    if (na == 0 || ne == 0) continue;
                    const auto& tab = emaps[e].idx_tab[sidx]; const auto& pc = emaps[e].pair_codes[sidx];
                    Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                    for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, c_3d[e] * wt, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                    auto& Gd = *G3d_dst[e];
                    for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gd[pc[a] * 256 + pc[b]] += Gblk[a * na + b];
                }
            }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, R90_2.data(), 256, GMtop.data(), 256, 0.0, tmpR.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 256, 256, 256, 1.0, tmpR.data(), 256, R90_2.data(), 256, 1.0, GMH.data(), 256);

            G4 = proj8.project_c4_traceless(G4);
            proj12.project_su2(G6);
            GWPxy = proj8.project_c4_sym(GWPxy);
            GWPz = proj8.project_c4_sym(GWPz);
            GWB = proj8.project_c2_sym(GWB);
            project_M256(GMH, false);
            project_M256(GMZ, true);

            auto upd_mat = [&](Mat256& X, Mat256& vel, const Mat256& G, double mult) {
                double n = std::sqrt(mat256_norm2(G)); if (n < 1e-12) return;
                double sc = mult * lr / n;
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) { vel[i][j] = 0.5*vel[i][j] + sc*G[i][j]; X[i][j] += vel[i][j]; }
            };
            auto upd_vec = [&](std::vector<double>& X, std::vector<double>& vel, const std::vector<double>& G, double mult) {
                double n = std::sqrt(cblas_ddot(65536, G.data(), 1, G.data(), 1)); if (n < 1e-12) return;
                double sc = mult * lr / n;
                for (int i = 0; i < 65536; ++i) { vel[i] = 0.5*vel[i] + sc*G[i]; X[i] += vel[i]; }
            };
            upd_mat(O4, vel4, G4, 1.0);
            upd_mat(W_P_xy, velWPxy, GWPxy, 2.0);
            upd_mat(W_P_z, velWPz, GWPz, 2.0);
            upd_mat(W_B, velWB, GWB, 2.0);
            { double n6 = std::sqrt(G6.norm2()); if (n6 > 1e-12) { double s6 = lr / n6;
              for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < O6.blk[pc].size(); ++i) {
                  vel6.blk[pc][i] = 0.5*vel6.blk[pc][i] + s6*G6.blk[pc][i]; O6.blk[pc][i] += vel6.blk[pc][i]; } } }
            upd_vec(M2_H, velMH, GMH, 2.0);
            upd_vec(M2_Z, velMZ, GMZ, 2.0);

            if (no_imp >= 40) {
                lr *= 0.65; O4 = best_O4; O6 = best_O6; W_P_xy = best_WPxy; W_P_z = best_WPz; W_B = best_WB;
                M2_H = best_MH; M2_Z = best_MZ;
                vel4 = mat256_zero(); vel6.zero(); velWPxy = mat256_zero(); velWPz = mat256_zero(); velWB = mat256_zero();
                std::fill(velMH.begin(), velMH.end(), 0.0); std::fill(velMZ.begin(), velMZ.end(), 0.0);
                no_imp = 0;
                if (lr < 5e-5) break;
            }
        }
        if (best_min < 0) {
            std::cout << "  [DIAG] Stalled at g=" << g_test << ", best_min=" << std::scientific << best_min << std::endl;
            break;
        }
    }
    return 0;
}
