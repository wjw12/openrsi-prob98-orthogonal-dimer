// Problem 98 Phase 14C: 2D Full Triangular Brick-Wall RG-12 Dual!
// L1a = C_diamond9 (9 dimers, dim_Sz0 = 48,620): (1-alpha)*H + O4 + O6 - 0.5*O4_xfer - E*(M_NE1) - E*(M_NW1)
// L1b = P8 (4-block parallelogram, 8 dimers, dim_Sz0 = 12,870): alpha*H + O4_xfer - E*(M_NE2) - 0.5*E*(M_NW2) - 0.5*E*(M_EW)
// L2  = 2x3 triangular 6-block cluster (12 dimers, D=8, dim_Sz0 = 59,136): ALL 3 brick-wall edge types (NE, NW, EW)!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase14c_2d_full_tri_rg12.cpp -o phase14c_2d_full_tri_rg12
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
static std::vector<double> make_sdot_16(int u, int v) {
    std::vector<double> M(16 * 16, 0.0);
    int mu = 1 << u, mv = 1 << v, muv = mu | mv;
    for (int s = 0; s < 16; ++s) {
        bool bu = (s & mu) != 0, bv = (s & mv) != 0;
        if (bu == bv) M[s * 16 + s] = 0.25;
        else { M[s * 16 + s] = -0.25; M[(s ^ muv) * 16 + s] = 0.5; }
    }
    return M;
}
static std::vector<double> make_spin_16(int spin, int type) {
    std::vector<double> M(16 * 16, 0.0);
    int mask = 1 << spin;
    for (int s = 0; s < 16; ++s) {
        bool up = (s & mask) != 0;
        if (type == 0) M[s * 16 + s] = up ? 0.5 : -0.5;
        else if (type == 1 && !up) M[(s | mask) * 16 + s] = 1.0;
        else if (type == 2 && up)  M[(s ^ mask) * 16 + s] = 1.0;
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
    Mat256 project_su2_only(const Mat256& Min) const {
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
        Mat256 Mout = project_su2_only(Min);
        Mat256 out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i][j] = Mout[i][j] - 0.25 * (Mout[i][j] + Mout[r90[i]][r90[j]] + Mout[r180[i]][r180[j]] + Mout[r270[i]][r270[j]]);
        return out;
    }
    Mat256 project_c4_invariant(const Mat256& Min) const {
        Mat256 Mout = project_su2_only(Min);
        Mat256 out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            out[i][j] = 0.25 * (Mout[i][j] + Mout[r90[i]][r90[j]] + Mout[r180[i]][r180[j]] + Mout[r270[i]][r270[j]]);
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
                double v = 0.5 * (B[i * d + j] + B[j * d + i]);
                B[i * d + j] = B[j * d + i] = v;
            }
        }
        std::array<std::vector<double>, 13> out;
        for (int pc = 0; pc <= 12; ++pc) out[pc].assign(dim_pc[pc] * dim_pc[pc], 0.0);
        std::vector<double> tmp, OS;
        for (int S = 0; S <= 6; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
            OS.assign(mult * mult, 0.0);
            for (int M = -S; M <= S; ++M) {
                int pc = M + 6, d = dim_pc[pc];
                const double* Usm = U[S][M + S].data();
                tmp.resize(mult * d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, d, 1.0, Usm, d, op.blk[pc].data(), d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d, 1.0 / nM, tmp.data(), d, Usm, d, 1.0, OS.data(), mult);
            }
            for (int i = 0; i < mult; ++i) for (int j = i + 1; j < mult; ++j) {
                double v = 0.5 * (OS[i * mult + j] + OS[j * mult + i]);
                OS[i * mult + j] = OS[j * mult + i] = v;
            }
            if (S == 0) for (int i = 0; i < mult; ++i) OS[i] = OS[i * mult] = 0.0;
            for (int M = -S; M <= S; ++M) {
                int pc = M + 6, d = dim_pc[pc];
                const double* Usm = U[S][M + S].data();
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

struct Rect6Map18 {
    double sign = 1.0;
    std::array<std::vector<int>, 13> idx_table;
    std::array<int, 13> n_act{}, n_env{};
    void init(const Sz0Space& sp18, const PopTable& pt12, const PopTable& pt6,
              const std::array<std::pair<int, int>, 6>& rect, double sgn) {
        sign = sgn;
        std::array<int, 12> act_bits{};
        std::array<bool, 18> used{}; used.fill(false);
        for (int d = 0; d < 6; ++d) {
            int id = rect[d].first, fl = rect[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0);
            act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::array<int, 6> env_bits{};
        int ep = 0;
        for (int b = 0; b < 18; ++b) if (!used[b]) env_bits[ep++] = b;
        assert(ep == 6);
        for (int pc = 3; pc <= 9; ++pc) {
            int epc = 9 - pc;
            n_act[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
            n_env[pc] = static_cast<int>(pt6.states_by_pc[epc].size());
            idx_table[pc].resize(n_act[pc] * n_env[pc]);
            for (int a = 0; a < n_act[pc]; ++a) {
                int as = pt12.states_by_pc[pc][a];
                uint32_t base_a = 0;
                for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                for (int e = 0; e < n_env[pc]; ++e) {
                    int es = pt6.states_by_pc[epc][e];
                    uint32_t s18 = base_a;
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
            bit_pos[2*d] = 2*id + (fl ? 1 : 0);
            bit_pos[2*d+1] = 2*id + (fl ? 0 : 1);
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
                              int max_iter = 50, int n_keep = 6,
                              const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
    };
    auto proj_zero = [&](std::vector<double>& v) {
        if (phi_d) {
            double ov = dot(v, *phi_d);
            cblas_daxpy(dim, -ov, phi_d->data(), 1, v.data(), 1);
        } else v[zero_idx] = 0.0;
    };
    std::vector<double> q0(dim);
    uint64_t rng = seed;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.05 * q0[i];
    }
    proj_zero(q0);
    double n0 = std::sqrt(dot(q0, q0));
    cblas_dscal(dim, 1.0 / n0, q0.data(), 1);

    std::vector<std::vector<double>> qs; qs.reserve(max_iter + 1); qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);
    for (int it = 0; it < max_iter; ++it) {
        mv(qs.back(), w);
        proj_zero(w);
        double a = dot(qs.back(), w); alphas.push_back(a);
        cblas_daxpy(dim, -a, qs.back().data(), 1, w.data(), 1);
        if (it > 0) cblas_daxpy(dim, -betas.back(), qs[it-1].data(), 1, w.data(), 1);
        for (const auto& qv : qs) { double c = dot(qv, w); cblas_daxpy(dim, -c, qv.data(), 1, w.data(), 1); }
        proj_zero(w);
        double b = std::sqrt(dot(w, w)); if (b < 1e-11) break;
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

struct Block2Basis {
    static constexpr int d_eff = 7, D = 8;
    std::vector<double> V, Q16;
    std::array<int, 8> sz8{};
    std::array<std::vector<double>, 3> S8;

    void init(double g) {
        auto pt0 = make_sdot_16(0, 1), pt1 = make_sdot_16(2, 3);
        auto t0 = make_sdot_16(1, 2), t1 = make_sdot_16(1, 3);
        std::vector<double> H(16 * 16, 0.0);
        for (int i = 0; i < 256; ++i) H[i] = pt0[i] + pt1[i] + g * (t0[i] + t1[i]);
        for (int s = 0; s < 16; ++s) H[s * 16 + s] += 1.5;

        PopTable pt4(4);
        struct St { double e; int pc; std::vector<double> v; };
        std::vector<St> all;
        for (int pc = 0; pc <= 4; ++pc) {
            const auto& st = pt4.states_by_pc[pc];
            int n = static_cast<int>(st.size());
            std::vector<double> A(n * n);
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A[j * n + i] = H[st[i] * 16 + st[j]];
            std::vector<double> w(n);
            char jobz = 'V', uplo = 'U'; __LAPACK_int N = n, lwork = -1, info = 0; double wkopt = 0.0;
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
            lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
            for (int k = 0; k < n; ++k) {
                std::vector<double> fv(16, 0.0);
                for (int i = 0; i < n; ++i) fv[st[i]] = A[k * n + i];
                all.push_back({w[k], pc, std::move(fv)});
            }
        }
        std::sort(all.begin(), all.end(), [](const St& a, const St& b) {
            if (std::abs(a.e - b.e) > 1e-10) return a.e < b.e;
            return a.pc < b.pc;
        });
        V.assign(16 * 16, 0.0);
        for (int k = 0; k < 16; ++k) for (int s = 0; s < 16; ++s) V[k * 16 + s] = all[k].v[s];
        for (int k = 0; k < d_eff; ++k) sz8[k] = all[k].pc - 2;
        sz8[d_eff] = 0;

        Q16.assign(16 * 16, 0.0);
        for (int s = 0; s < 16; ++s) Q16[s * 16 + s] = 1.0;
        for (int k = 0; k < d_eff; ++k)
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j)
                Q16[i * 16 + j] -= V[k * 16 + i] * V[k * 16 + j];

        for (int tp = 0; tp < 3; ++tp) {
            std::vector<double> St16(16 * 16, 0.0);
            for (int sp = 0; sp < 4; ++sp) {
                auto m = make_spin_16(sp, tp);
                for (int i = 0; i < 256; ++i) St16[i] += m[i];
            }
            std::vector<double> tmp(256, 0.0), eig(256, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 16, 16, 16, 1.0, V.data(), 16, St16.data(), 16, 0.0, tmp.data(), 16);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 16, 16, 16, 1.0, tmp.data(), 16, V.data(), 16, 0.0, eig.data(), 16);
            S8[tp].assign(D * D, 0.0);
            for (int i = 0; i < d_eff; ++i) for (int j = 0; j < d_eff; ++j) S8[tp][i * D + j] = eig[i * 16 + j];
        }
    }

    Mat256 lift(const std::vector<double>& M64) const {
        Mat256 out = mat256_zero();
        std::vector<double> W(d_eff * 16);
        for (int k = 0; k < d_eff; ++k) for (int s = 0; s < 16; ++s) W[k * 16 + s] = V[k * 16 + s];
        std::vector<double> W2(49 * 256, 0.0), MPP(49 * 49, 0.0), tmp(49 * 256, 0.0), res(256 * 256, 0.0);
        for (int i = 0; i < d_eff; ++i) for (int j = 0; j < d_eff; ++j)
            for (int sA = 0; sA < 16; ++sA) for (int sB = 0; sB < 16; ++sB)
                W2[(i * d_eff + j) * 256 + (sA + 16 * sB)] = W[i * 16 + sA] * W[j * 16 + sB];
        for (int r = 0; r < 49; ++r) for (int c = 0; c < 49; ++c)
            MPP[r * 49 + c] = M64[((r/7) * D + (r%7)) * 64 + ((c/7) * D + (c%7))];
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 49, 256, 49, 1.0, MPP.data(), 49, W2.data(), 256, 0.0, tmp.data(), 256);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, 49, 1.0, W2.data(), 256, tmp.data(), 256, 0.0, res.data(), 256);

        std::vector<double> MPQ(49, 0.0), MQP(49, 0.0), t7(7 * 16, 0.0), Apq(256, 0.0), Bqp(256, 0.0);
        for (int a = 0; a < 7; ++a) for (int b = 0; b < 7; ++b) {
            MPQ[a * 7 + b] = M64[(a * D + 7) * 64 + (b * D + 7)];
            MQP[a * 7 + b] = M64[(7 * D + a) * 64 + (7 * D + b)];
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 7, 16, 7, 1.0, MPQ.data(), 7, W.data(), 16, 0.0, t7.data(), 16);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 16, 16, 7, 1.0, W.data(), 16, t7.data(), 16, 0.0, Apq.data(), 16);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 7, 16, 7, 1.0, MQP.data(), 7, W.data(), 16, 0.0, t7.data(), 16);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 16, 16, 7, 1.0, W.data(), 16, t7.data(), 16, 0.0, Bqp.data(), 16);
        double mQQ = M64[(7 * D + 7) * 64 + (7 * D + 7)];

        for (int sA = 0; sA < 16; ++sA) for (int sB = 0; sB < 16; ++sB) {
            int r = sA + 16 * sB;
            for (int tA = 0; tA < 16; ++tA) for (int tB = 0; tB < 16; ++tB) {
                int c = tA + 16 * tB;
                out[r][c] = res[r * 256 + c]
                          + Apq[sA * 16 + tA] * Q16[sB * 16 + tB]
                          + Q16[sA * 16 + tA] * Bqp[sB * 16 + tB]
                          + mQQ * Q16[sA * 16 + tA] * Q16[sB * 16 + tB];
            }
        }
        return out;
    }

    std::vector<double> compress(const Mat256& rho) const {
        std::vector<double> out(64 * 64, 0.0), R(256 * 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) R[i * 256 + j] = rho[i][j];
        std::vector<double> W(d_eff * 16);
        for (int k = 0; k < d_eff; ++k) for (int s = 0; s < 16; ++s) W[k * 16 + s] = V[k * 16 + s];
        std::vector<double> W2(49 * 256, 0.0), tmp(49 * 256, 0.0), GPP(49 * 49, 0.0);
        for (int i = 0; i < 7; ++i) for (int j = 0; j < 7; ++j)
            for (int sA = 0; sA < 16; ++sA) for (int sB = 0; sB < 16; ++sB)
                W2[(i * 7 + j) * 256 + (sA + 16 * sB)] = W[i * 16 + sA] * W[j * 16 + sB];
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 49, 256, 256, 1.0, W2.data(), 256, R.data(), 256, 0.0, tmp.data(), 256);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 49, 49, 256, 1.0, tmp.data(), 256, W2.data(), 256, 0.0, GPP.data(), 49);
        for (int r = 0; r < 49; ++r) for (int c = 0; c < 49; ++c)
            out[((r / 7) * D + (r % 7)) * 64 + ((c / 7) * D + (c % 7))] = GPP[r * 49 + c];

        std::vector<double> RA(256, 0.0), RB(256, 0.0);
        double gQQ = 0.0;
        for (int sA = 0; sA < 16; ++sA) for (int tA = 0; tA < 16; ++tA) {
            double qA = Q16[sA * 16 + tA];
            for (int sB = 0; sB < 16; ++sB) for (int tB = 0; tB < 16; ++tB) {
                double val = R[(sA + 16 * sB) * 256 + (tA + 16 * tB)];
                double qB = Q16[sB * 16 + tB];
                RA[sA * 16 + tA] += val * qB;
                RB[sB * 16 + tB] += val * qA;
                gQQ += val * qA * qB;
            }
        }
        std::vector<double> t7(7 * 16, 0.0), G7(49, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 7, 16, 16, 1.0, W.data(), 16, RA.data(), 16, 0.0, t7.data(), 16);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 7, 7, 16, 1.0, t7.data(), 16, W.data(), 16, 0.0, G7.data(), 7);
        for (int a = 0; a < 7; ++a) for (int b = 0; b < 7; ++b) out[(a * D + 7) * 64 + (b * D + 7)] = G7[a * 7 + b];
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 7, 16, 16, 1.0, W.data(), 16, RB.data(), 16, 0.0, t7.data(), 16);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 7, 7, 16, 1.0, t7.data(), 16, W.data(), 16, 0.0, G7.data(), 7);
        for (int a = 0; a < 7; ++a) for (int b = 0; b < 7; ++b) out[(7 * D + a) * 64 + (7 * D + b)] = G7[a * 7 + b];
        out[(7 * D + 7) * 64 + (7 * D + 7)] = gQQ;
        return out;
    }
};

struct SU2Proj64 {
    int dim; std::vector<int> idx_map;
    std::array<int, 3> mults{};
    std::array<std::vector<std::vector<double>>, 3> U;
    void init(int btype, const std::array<int, 8>& sz8, const std::array<std::vector<double>, 3>& S8) {
        idx_map.clear();
        for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j)
            if (((i == 7 ? 2 : 0) + (j == 7 ? 1 : 0)) == btype) idx_map.push_back(i * 8 + j);
        dim = static_cast<int>(idx_map.size());
        std::vector<int> szt(dim);
        for (int k = 0; k < dim; ++k) szt[k] = sz8[idx_map[k] / 8] + sz8[idx_map[k] % 8];
        std::vector<double> Sp(dim * dim, 0.0), Sm(dim * dim, 0.0), S2(dim * dim, 0.0);
        for (int r = 0; r < dim; ++r) {
            int i1 = idx_map[r] / 8, j1 = idx_map[r] % 8;
            for (int c = 0; c < dim; ++c) {
                int i2 = idx_map[c] / 8, j2 = idx_map[c] % 8;
                double vp = 0.0, vm = 0.0;
                if (j1 == j2) { vp += S8[1][i1 * 8 + i2]; vm += S8[2][i1 * 8 + i2]; }
                if (i1 == i2) { vp += S8[1][j1 * 8 + j2]; vm += S8[2][j1 * 8 + j2]; }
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
            std::vector<double> w(nh);
            char jobz = 'V', uplo = 'U'; __LAPACK_int N = nh, lwork = -1, info = 0; double wkopt = 0.0;
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
            lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-6) {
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
    void project(std::vector<double>& M64, bool zero_00) const {
        std::vector<double> B(dim * dim, 0.0);
        for (int r = 0; r < dim; ++r) for (int c = 0; c < dim; ++c)
            B[r * dim + c] = 0.5 * (M64[idx_map[r] * 64 + idx_map[c]] + M64[idx_map[c] * 64 + idx_map[r]]);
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
            M64[idx_map[r] * 64 + idx_map[c]] = out[r * dim + c];
    }
};

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    PopTable pt12(12), pt6(6);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);
    Sz0Space sp18(18), sp16(16);

    // L1a = C_diamond9 (18 spins)
    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    std::array<Rect6Map18, 4> rects;
    rects[0].init(sp18, pt12, pt6, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
    rects[1].init(sp18, pt12, pt6, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
    rects[2].init(sp18, pt12, pt6, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
    rects[3].init(sp18, pt12, pt6, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);

    std::array<SquareEmbed, 2> emb_NE1, emb_NW1;
    emb_NE1[0].init({{{7,0}, {3,0}, {0,0}, {1,0}}});
    emb_NE1[1].init({{{3,1}, {0,0}, {4,1}, {5,0}}});
    emb_NW1[0].init({{{0,0}, {1,0}, {5,0}, {6,0}}});
    emb_NW1[1].init({{{1,1}, {8,0}, {3,1}, {0,0}}});

    // L1b = P8 (16 spins): B0={0,1}=(0,0),(1,0); B1={2,3}=(2,0),(3,0); B2={4,5}=(-1,1),(0,1); B3={6,7}=(1,1),(2,1)
    std::array<SquareEmbed, 2> sqs_p8;
    sqs_p8[0].init({{{0,0}, {1,1}, {6,0}, {5,1}}}); // sqA
    sqs_p8[1].init({{{6,0}, {7,0}, {2,0}, {1,0}}}); // sqB
    SquareEmbed emb_NE2; emb_NE2.init({{{0,0}, {1,0}, {6,0}, {7,0}}});
    std::array<SquareEmbed, 2> emb_NW2, emb_EW;
    emb_NW2[0].init({{{0,0}, {1,0}, {4,0}, {5,0}}});
    emb_NW2[1].init({{{2,0}, {3,0}, {6,0}, {7,0}}});
    emb_EW[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    emb_EW[1].init({{{4,0}, {5,0}, {6,0}, {7,0}}});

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

    // Warm-start O4 from c_diamond9_best_O.bin
    Mat256 O4 = mat256_zero(), O4_xfer = mat256_zero();
    {
        std::ifstream fin("c_diamond9_best_O.bin", std::ios::binary); assert(fin.good());
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        O4 = proj8.project_c4_traceless(O4);
    }
    Op12 O6; O6.init(pt12);

    // L2: 2x3 triangular 6-block cluster (12 dimers!)
    // b0=(0,0), b1=(1,1), b2=(2,2), b3=(-1,1), b4=(0,2), b5=(1,3)
    // NE (4): (0,1),(1,2),(3,4),(4,5) w=1/4
    // NW (3): (0,3),(1,4),(2,5)       w=1/3
    // EW (2): (3,1),(4,2)             w=1/2
    const int n_edges = 9;
    const int edge_u[9] = {0, 1, 3, 4, 0, 1, 2, 3, 4};
    const int edge_v[9] = {1, 2, 4, 5, 3, 4, 5, 1, 2};
    const int edge_type[9] = {0, 0, 0, 0, 1, 1, 1, 2, 2}; // 0=NE, 1=NW, 2=EW
    const double edge_w[9] = {0.25, 0.25, 0.25, 0.25, 1.0/3.0, 1.0/3.0, 1.0/3.0, 0.5, 0.5};

    std::vector<double> M_NE1_prev, M_NW1_prev, M_NE2_prev, M_NW2_prev, M_EW_prev;
    for (double g_test : {0.640, 0.645, 0.650, 0.655, 0.660}) {
        std::cout << "\n=== PHASE 14C: 2D C_diamond9 + P8 + TRIANGULAR RG-12 (D=8) g = " << g_test << " ===" << std::endl;
        Block2Basis bb; bb.init(g_test);
        const int D = Block2Basis::D;
        std::array<SU2Proj64, 4> projM;
        for (int bt = 0; bt < 4; ++bt) projM[bt].init(bt, bb.sz8, bb.S8);
        auto project_M64 = [&](std::vector<double>& M) {
            for (int r = 0; r < 64; ++r) {
                int btr = (r / 8 == 7 ? 2 : 0) + (r % 8 == 7 ? 1 : 0);
                for (int c = 0; c < 64; ++c) {
                    int btc = (c / 8 == 7 ? 2 : 0) + (c % 8 == 7 ? 1 : 0);
                    if (btr != btc) M[r * 64 + c] = 0.0;
                }
            }
            for (int bt = 0; bt < 4; ++bt) projM[bt].project(M, bt == 0);
        };

        std::vector<std::array<uint8_t, 6>> st2; st2.reserve(70000);
        std::vector<int> map2(262144, -1);
        for (int b0 = 0; b0 < D; ++b0) for (int b1 = 0; b1 < D; ++b1)
        for (int b2 = 0; b2 < D; ++b2) for (int b3 = 0; b3 < D; ++b3)
        for (int b4 = 0; b4 < D; ++b4) for (int b5 = 0; b5 < D; ++b5) {
            if (bb.sz8[b0]+bb.sz8[b1]+bb.sz8[b2]+bb.sz8[b3]+bb.sz8[b4]+bb.sz8[b5] == 0) {
                int code = (((((b0*8+b1)*8+b2)*8+b3)*8+b4)*8+b5);
                map2[code] = static_cast<int>(st2.size());
                st2.push_back({(uint8_t)b0,(uint8_t)b1,(uint8_t)b2,(uint8_t)b3,(uint8_t)b4,(uint8_t)b5});
            }
        }
        int dim2 = static_cast<int>(st2.size()), zero2 = map2[0];

        struct EdgeMapL2 {
            std::array<std::vector<int>, 5> idx_tab, pair_codes;
            std::array<int, 5> n_act{}, n_env{};
        };
        std::array<EdgeMapL2, 9> emaps;
        for (int e = 0; e < n_edges; ++e) {
            int u = edge_u[e], v = edge_v[e];
            std::array<int, 4> env_pos{}; int ep = 0;
            for (int p = 0; p < 6; ++p) if (p != u && p != v) env_pos[ep++] = p;
            for (int sp = -2; sp <= 2; ++sp) {
                int sidx = sp + 2;
                std::vector<std::pair<int, int>> act;
                for (int a = 0; a < D; ++a) for (int b = 0; b < D; ++b)
                    if (bb.sz8[a] + bb.sz8[b] == sp) act.emplace_back(a, b);
                std::vector<std::array<int, 4>> env;
                for (int e0 = 0; e0 < D; ++e0) for (int e1 = 0; e1 < D; ++e1)
                for (int e2 = 0; e2 < D; ++e2) for (int e3 = 0; e3 < D; ++e3)
                    if (bb.sz8[e0]+bb.sz8[e1]+bb.sz8[e2]+bb.sz8[e3] == -sp) env.push_back({e0,e1,e2,e3});
                emaps[e].n_act[sidx] = static_cast<int>(act.size());
                emaps[e].n_env[sidx] = static_cast<int>(env.size());
                emaps[e].pair_codes[sidx].resize(act.size());
                for (size_t a = 0; a < act.size(); ++a) emaps[e].pair_codes[sidx][a] = act[a].first * D + act[a].second;
                emaps[e].idx_tab[sidx].resize(act.size() * env.size());
                for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                    int cfg[6];
                    cfg[u] = act[a].first; cfg[v] = act[a].second;
                    for (int k = 0; k < 4; ++k) cfg[env_pos[k]] = env[b][k];
                    int code = (((((cfg[0]*8+cfg[1])*8+cfg[2])*8+cfg[3])*8+cfg[4])*8+cfg[5]);
                    emaps[e].idx_tab[sidx][a * env.size() + b] = map2[code];
                }
            }
        }

        // Initialize O4_xfer so P8 starts with 0.25 of H_sq (strictly positive!)
        if (M_NE1_prev.empty()) {
            Mat256 init_x = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                init_x[i][j] = 0.20 * (H_pt_sq[i][j] + g_test * H_tri_sq[i][j]);
            O4_xfer = proj8.project_c4_invariant(init_x);
        }

        std::vector<double> M_NE1(4096, 0.0), M_NW1(4096, 0.0), M_NE2(4096, 0.0), M_NW2(4096, 0.0), M_EW(4096, 0.0);
        if (!M_NE1_prev.empty()) {
            M_NE1 = M_NE1_prev; M_NW1 = M_NW1_prev; M_NE2 = M_NE2_prev; M_NW2 = M_NW2_prev; M_EW = M_EW_prev;
        } else {
            for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) if (i != 0 || j != 0) {
                M_NE1[(i*D+j)*64 + (i*D+j)] = 0.01;
                M_NW1[(i*D+j)*64 + (i*D+j)] = 0.01;
                M_EW[(i*D+j)*64 + (i*D+j)] = 0.01;
            }
            project_M64(M_NE1); project_M64(M_NW1); project_M64(M_EW);
        }

        Mat256 vel4 = mat256_zero(), best_O4 = O4, velX = mat256_zero(), best_OX = O4_xfer;
        Op12 vel6 = O6; vel6.zero(); Op12 best_O6 = O6;
        std::vector<double> vNE1(4096,0), vNW1(4096,0), vNE2(4096,0), vNW2(4096,0), vEW(4096,0);
        auto bNE1 = M_NE1, bNW1 = M_NW1, bNE2 = M_NE2, bNW2 = M_NW2, bEW = M_EW;
        double best_min = -1e9, step_scale = 0.35;
        int no_imp = 0;
        std::vector<double> wv1, wvP, wv2;

        for (int step = 1; step <= 450; ++step) {
            Mat256 M_sq1 = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M_sq1[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + O4[i][j] - 0.5 * O4_xfer[i][j];
            SparseMat256 sm_sq1 = SparseMat256::from_dense(M_sq1);
            SparseMat256 sm_sqP = SparseMat256::from_dense(O4_xfer);
            SparseMat256 sm_NE1 = SparseMat256::from_dense(bb.lift(M_NE1));
            SparseMat256 sm_NW1 = SparseMat256::from_dense(bb.lift(M_NW1));
            SparseMat256 sm_NE2 = SparseMat256::from_dense(bb.lift(M_NE2));
            SparseMat256 sm_NW2 = SparseMat256::from_dense(bb.lift(M_NW2));
            SparseMat256 sm_EW  = SparseMat256::from_dense(bb.lift(M_EW));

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
                                for (const auto& [col, val] : sm_sq1.rows[p]) acc += val * x[sp18.state_to_idx[base | sqs[q].scatter[col]]];
                            }
                            for (int o = 0; o < 2; ++o) {
                                int p = emb_NE1[o].extract(s); uint32_t base = s & emb_NE1[o].mask_clear;
                                for (const auto& [col, val] : sm_NE1.rows[p]) acc -= 0.5 * val * x[sp18.state_to_idx[base | emb_NE1[o].scatter[col]]];
                            }
                            for (int o = 0; o < 2; ++o) {
                                int p = emb_NW1[o].extract(s); uint32_t base = s & emb_NW1[o].mask_clear;
                                for (const auto& [col, val] : sm_NW1.rows[p]) acc -= 0.5 * val * x[sp18.state_to_idx[base | emb_NW1[o].scatter[col]]];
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

            auto mvP = [&](const std::vector<double>& x, std::vector<double>& y) {
                const int dim = static_cast<int>(sp16.states.size());
                y.assign(dim, 0.0);
                int nt = 8; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, lo, hi]() {
                        for (int k = lo; k < hi; ++k) {
                            uint32_t s = sp16.states[k]; double acc = 0.0;
                            for (int q = 0; q < 2; ++q) {
                                int p = sqs_p8[q].extract(s); uint32_t base = s & sqs_p8[q].mask_clear;
                                for (const auto& [col, val] : sm_sqP.rows[p]) acc += val * x[sp16.state_to_idx[base | sqs_p8[q].scatter[col]]];
                            }
                            {
                                int p = emb_NE2.extract(s); uint32_t base = s & emb_NE2.mask_clear;
                                for (const auto& [col, val] : sm_NE2.rows[p]) acc -= val * x[sp16.state_to_idx[base | emb_NE2.scatter[col]]];
                            }
                            for (int o = 0; o < 2; ++o) {
                                int p = emb_NW2[o].extract(s); uint32_t base = s & emb_NW2[o].mask_clear;
                                for (const auto& [col, val] : sm_NW2.rows[p]) acc -= 0.5 * val * x[sp16.state_to_idx[base | emb_NW2[o].scatter[col]]];
                            }
                            for (int o = 0; o < 2; ++o) {
                                int p = emb_EW[o].extract(s); uint32_t base = s & emb_EW[o].mask_clear;
                                for (const auto& [col, val] : sm_EW.rows[p]) acc -= 0.5 * val * x[sp16.state_to_idx[base | emb_EW[o].scatter[col]]];
                            }
                            y[k] = acc;
                        }
                    });
                }
                for (auto& th : ts) th.join();
            };

            std::vector<double> M_NE(4096), M_NW(4096);
            for (int i = 0; i < 4096; ++i) { M_NE[i] = M_NE1[i] + M_NE2[i]; M_NW[i] = M_NW1[i] + M_NW2[i]; }
            std::array<std::array<std::vector<double>, 5>, 9> M_blk;
            for (int e = 0; e < n_edges; ++e) {
                const auto& Mref = (edge_type[e] == 0) ? M_NE : ((edge_type[e] == 1) ? M_NW : M_EW);
                double w = edge_w[e];
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps[e].n_act[sidx]; M_blk[e][sidx].resize(na * na);
                    const auto& pc = emaps[e].pair_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c)
                        M_blk[e][sidx][r * na + c] = w * Mref[pc[r] * 64 + pc[c]];
                }
            }
            auto mv2 = [&](const std::vector<double>& x, std::vector<double>& y) {
                y.assign(dim2, 0.0);
                std::vector<double> Xbuf, Ybuf;
                for (int e = 0; e < n_edges; ++e) for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx];
                    if (na == 0 || ne == 0) continue;
                    const auto& tab = emaps[e].idx_tab[sidx];
                    Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                    for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, M_blk[e][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                    for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
                }
            };

            auto r1 = lanczos_vec(static_cast<int>(sp18.states.size()), &sp18.phi_d, 0, mv1, 50, 6, wv1.empty() ? nullptr : &wv1);
            auto rP = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, 0, mvP, 50, 6, wvP.empty() ? nullptr : &wvP);
            auto r2 = lanczos_vec(dim2, nullptr, zero2, mv2, 50, 6, wv2.empty() ? nullptr : &wv2);
            wv1 = r1.vecs[0]; wvP = rP.vecs[0]; wv2 = r2.vecs[0];
            double cur_min = std::min({r1.lam_min, rP.lam_min, r2.lam_min});
            if (cur_min > best_min + 1e-7) {
                best_min = cur_min; best_O4 = O4; best_OX = O4_xfer; best_O6 = O6;
                bNE1 = M_NE1; bNW1 = M_NW1; bNE2 = M_NE2; bNW2 = M_NW2; bEW = M_EW; no_imp = 0;
            } else no_imp++;

            if (step == 1 || step % 25 == 0 || cur_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  step " << std::setw(3) << step << ": L1=" << std::scientific << r1.lam_min
                          << " P8=" << rP.lam_min << " L2=" << r2.lam_min << " (best=" << best_min << ")" << std::fixed
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (best_min > 2e-4) {
                auto v1 = lanczos_vec(static_cast<int>(sp18.states.size()), &sp18.phi_d, 0, mv1, 75, 2, nullptr, 987654321ULL);
                auto vP = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, 0, mvP, 75, 2, nullptr, 987654321ULL);
                auto v2 = lanczos_vec(dim2, nullptr, zero2, mv2, 75, 2, nullptr, 987654321ULL);
                double vmin = std::min({v1.lam_min, vP.lam_min, v2.lam_min});
                if (vmin > 1e-4) {
                    std::cout << "  >>> CONFIRMED 2D TRI-RG-12 COLD-75 POSITIVE AT g=" << g_test
                              << "!! (L1=" << std::scientific << v1.lam_min << ", P8=" << vP.lam_min
                              << ", L2=" << v2.lam_min << ") <<<" << std::fixed << std::endl;
                    O4 = best_O4; O4_xfer = best_OX; O6 = best_O6;
                    M_NE1_prev = bNE1; M_NW1_prev = bNW1; M_NE2_prev = bNE2; M_NW2_prev = bNW2; M_EW_prev = bEW;
                    break;
                }
            }

            double beta = std::min(600.0, std::max(80.0, 2.0 / std::max(1e-3, -cur_min)));
            double sw = 0.0;
            std::vector<double> w1(r1.evals.size()), wP(rP.evals.size()), w2(r2.evals.size());
            for (size_t r = 0; r < r1.evals.size(); ++r) { double d = r1.evals[r] - cur_min; w1[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w1[r]; }
            for (size_t r = 0; r < rP.evals.size(); ++r) { double d = rP.evals[r] - cur_min; wP[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += wP[r]; }
            for (size_t r = 0; r < r2.evals.size(); ++r) { double d = r2.evals[r] - cur_min; w2[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w2[r]; }
            for (double& x : w1) x /= sw; for (double& x : wP) x /= sw; for (double& x : w2) x /= sw;

            Mat256 G4 = mat256_zero(), GX = mat256_zero(), rNE1 = mat256_zero(), rNW1 = mat256_zero();
            Mat256 rNE2 = mat256_zero(), rNW2 = mat256_zero(), rEW = mat256_zero();
            Op12 G6; G6.init(pt12);
            static std::array<std::vector<int>, 9> pop8;
            static bool p8_init = false;
            if (!p8_init) { for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p); p8_init = true; }

            for (size_t r = 0; r < w1.size(); ++r) if (w1[r] > 1e-4) {
                const auto& v = r1.vecs[r]; double wt = w1[r];
                std::vector<double> Vbuf;
                for (int q = 0; q < 4; ++q) {
                    double w = wt * rects[q].sign;
                    for (int pc = 3; pc <= 9; ++pc) {
                        int na = rects[q].n_act[pc], ne = rects[q].n_env[pc];
                        const auto& tab = rects[q].idx_table[pc];
                        Vbuf.resize(na * ne);
                        for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, w, Vbuf.data(), ne, Vbuf.data(), ne, 1.0, G6.blk[pc].data(), na);
                    }
                }
                const int dim1 = static_cast<int>(sp18.states.size());
                int nt = 10;
                std::vector<Mat256> l4(nt, mat256_zero()), lNE(nt, mat256_zero()), lNW(nt, mat256_zero());
                std::vector<std::thread> ts; int ch = (dim1 + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dim1, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, t, lo, hi]() {
                        auto& R4 = l4[t]; auto& RNE = lNE[t]; auto& RNW = lNW[t];
                        for (int k = lo; k < hi; ++k) {
                            double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                            uint32_t s = sp18.states[k];
                            for (int q = 0; q < 4; ++q) {
                                int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                                uint32_t base = s & sqs[q].mask_clear;
                                for (int p2 : pop8[pc]) R4[p][p2] += wt * vk * v[sp18.state_to_idx[base | sqs[q].scatter[p2]]];
                            }
                            for (int o = 0; o < 2; ++o) {
                                int p = emb_NE1[o].extract(s), pc = __builtin_popcount(p);
                                uint32_t base = s & emb_NE1[o].mask_clear;
                                for (int p2 : pop8[pc]) RNE[p][p2] += 0.5 * wt * vk * v[sp18.state_to_idx[base | emb_NE1[o].scatter[p2]]];
                            }
                            for (int o = 0; o < 2; ++o) {
                                int p = emb_NW1[o].extract(s), pc = __builtin_popcount(p);
                                uint32_t base = s & emb_NW1[o].mask_clear;
                                for (int p2 : pop8[pc]) RNW[p][p2] += 0.5 * wt * vk * v[sp18.state_to_idx[base | emb_NW1[o].scatter[p2]]];
                            }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                for (int t = 0; t < nt; ++t)
                    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                        G4[i][j] += l4[t][i][j]; GX[i][j] -= 0.5 * l4[t][i][j];
                        rNE1[i][j] += lNE[t][i][j]; rNW1[i][j] += lNW[t][i][j];
                    }
            }

            for (size_t r = 0; r < wP.size(); ++r) if (wP[r] > 1e-4) {
                const auto& v = rP.vecs[r]; double wt = wP[r];
                const int dimP = static_cast<int>(sp16.states.size());
                int nt = 8;
                std::vector<Mat256> lX(nt, mat256_zero()), lNE(nt, mat256_zero()), lNW(nt, mat256_zero()), lEW(nt, mat256_zero());
                std::vector<std::thread> ts; int ch = (dimP + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int lo = t * ch, hi = std::min(dimP, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, t, lo, hi]() {
                        auto& RX = lX[t]; auto& RNE = lNE[t]; auto& RNW = lNW[t]; auto& REW = lEW[t];
                        for (int k = lo; k < hi; ++k) {
                            double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                            uint32_t s = sp16.states[k];
                            for (int q = 0; q < 2; ++q) {
                                int p = sqs_p8[q].extract(s), pc = __builtin_popcount(p);
                                uint32_t base = s & sqs_p8[q].mask_clear;
                                for (int p2 : pop8[pc]) RX[p][p2] += wt * vk * v[sp16.state_to_idx[base | sqs_p8[q].scatter[p2]]];
                            }
                            {
                                int p = emb_NE2.extract(s), pc = __builtin_popcount(p);
                                uint32_t base = s & emb_NE2.mask_clear;
                                for (int p2 : pop8[pc]) RNE[p][p2] += wt * vk * v[sp16.state_to_idx[base | emb_NE2.scatter[p2]]];
                            }
                            for (int o = 0; o < 2; ++o) {
                                int p = emb_NW2[o].extract(s), pc = __builtin_popcount(p);
                                uint32_t base = s & emb_NW2[o].mask_clear;
                                for (int p2 : pop8[pc]) RNW[p][p2] += 0.5 * wt * vk * v[sp16.state_to_idx[base | emb_NW2[o].scatter[p2]]];
                            }
                            for (int o = 0; o < 2; ++o) {
                                int p = emb_EW[o].extract(s), pc = __builtin_popcount(p);
                                uint32_t base = s & emb_EW[o].mask_clear;
                                for (int p2 : pop8[pc]) REW[p][p2] += 0.5 * wt * vk * v[sp16.state_to_idx[base | emb_EW[o].scatter[p2]]];
                            }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                for (int t = 0; t < nt; ++t)
                    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                        GX[i][j] += lX[t][i][j]; rNE2[i][j] += lNE[t][i][j];
                        rNW2[i][j] += lNW[t][i][j]; rEW[i][j] += lEW[t][i][j];
                    }
            }

            std::vector<double> GNE1 = bb.compress(rNE1), GNW1 = bb.compress(rNW1);
            std::vector<double> GNE2 = bb.compress(rNE2), GNW2 = bb.compress(rNW2), GEW = bb.compress(rEW);
            for (double& x : GNE1) x = -x; for (double& x : GNW1) x = -x;
            for (double& x : GNE2) x = -x; for (double& x : GNW2) x = -x; for (double& x : GEW) x = -x;

            std::vector<double> GNE_L2(4096, 0.0), GNW_L2(4096, 0.0), GEW_L2(4096, 0.0);
            for (size_t r = 0; r < w2.size(); ++r) if (w2[r] > 1e-4) {
                const auto& v = r2.vecs[r]; double wt = w2[r];
                std::vector<double> Vbuf, Gblk;
                for (int e = 0; e < n_edges; ++e) {
                    auto& Gdst = (edge_type[e] == 0) ? GNE_L2 : ((edge_type[e] == 1) ? GNW_L2 : GEW_L2);
                    double w = wt * edge_w[e];
                    for (int sidx = 0; sidx < 5; ++sidx) {
                        int na = emaps[e].n_act[sidx], ne = emaps[e].n_env[sidx];
                        if (na == 0 || ne == 0) continue;
                        const auto& tab = emaps[e].idx_tab[sidx];
                        const auto& pc = emaps[e].pair_codes[sidx];
                        Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                        for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, w, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                        for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * 64 + pc[b]] += Gblk[a * na + b];
                    }
                }
            }
            for (int i = 0; i < 4096; ++i) {
                GNE1[i] += GNE_L2[i]; GNE2[i] += GNE_L2[i];
                GNW1[i] += GNW_L2[i]; GNW2[i] += GNW_L2[i];
                GEW[i]  += GEW_L2[i];
            }

            G4 = proj8.project_c4_traceless(G4);
            GX = proj8.project_c4_invariant(GX);
            proj12.project_su2(G6);
            project_M64(GNE1); project_M64(GNW1); project_M64(GNE2); project_M64(GNW2); project_M64(GEW);

            double gn2 = mat256_norm2(G4) + mat256_norm2(GX) + G6.norm2()
                       + cblas_ddot(4096, GNE1.data(), 1, GNE1.data(), 1)
                       + cblas_ddot(4096, GNW1.data(), 1, GNW1.data(), 1)
                       + cblas_ddot(4096, GNE2.data(), 1, GNE2.data(), 1)
                       + cblas_ddot(4096, GNW2.data(), 1, GNW2.data(), 1)
                       + cblas_ddot(4096, GEW.data(), 1, GEW.data(), 1);
            if (gn2 < 1e-18) break;
            double target = std::max(1.5e-3, best_min + 1.5e-3);
            double polyak = step_scale * (target - cur_min) / gn2;
            double gn = std::sqrt(gn2);
            double max_d = std::max(0.008, 1.2 * std::abs(cur_min));
            if (polyak * gn > max_d) polyak = max_d / gn;

            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                vel4[i][j] = 0.40*vel4[i][j] + polyak*G4[i][j]; O4[i][j] += vel4[i][j];
                velX[i][j] = 0.40*velX[i][j] + polyak*GX[i][j]; O4_xfer[i][j] += velX[i][j];
            }
            for (int pc = 0; pc <= 12; ++pc) {
                int n = static_cast<int>(O6.blk[pc].size());
                for (int i = 0; i < n; ++i) { vel6.blk[pc][i] = 0.40*vel6.blk[pc][i] + polyak*G6.blk[pc][i]; O6.blk[pc][i] += vel6.blk[pc][i]; }
            }
            for (int i = 0; i < 4096; ++i) {
                vNE1[i] = 0.40*vNE1[i] + polyak*GNE1[i]; M_NE1[i] += vNE1[i];
                vNW1[i] = 0.40*vNW1[i] + polyak*GNW1[i]; M_NW1[i] += vNW1[i];
                vNE2[i] = 0.40*vNE2[i] + polyak*GNE2[i]; M_NE2[i] += vNE2[i];
                vNW2[i] = 0.40*vNW2[i] + polyak*GNW2[i]; M_NW2[i] += vNW2[i];
                vEW[i]  = 0.40*vEW[i]  + polyak*GEW[i];  M_EW[i]  += vEW[i];
            }

            if (no_imp >= 25) {
                step_scale *= 0.6; O4 = best_O4; O4_xfer = best_OX; O6 = best_O6;
                M_NE1 = bNE1; M_NW1 = bNW1; M_NE2 = bNE2; M_NW2 = bNW2; M_EW = bEW;
                vel4 = mat256_zero(); velX = mat256_zero(); vel6.zero();
                std::fill(vNE1.begin(), vNE1.end(), 0); std::fill(vNW1.begin(), vNW1.end(), 0);
                std::fill(vNE2.begin(), vNE2.end(), 0); std::fill(vNW2.begin(), vNW2.end(), 0); std::fill(vEW.begin(), vEW.end(), 0);
                no_imp = 0;
                if (step_scale < 0.01) break;
            }
        }
        if (best_min < 0) {
            std::cout << "  [DIAG] Stalled at g=" << g_test << ", best_min=" << std::scientific << best_min << std::endl;
            break;
        }
    }
    return 0;
}
