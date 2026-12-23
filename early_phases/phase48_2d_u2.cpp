// Problem 98 Phase 48: Pure 2D Breakthrough Test — UNSTRANGLED L4_2D (SuperRect4x6) with direct U_2 edge mediator!
// Key fix over phase43 (which was strangled by scalar w_v, w_q forcing W4_PPPP >= 0):
//   - Remove w_v, w_q completely.
//   - Add direct 2-plaquette edge mediator U_2 = (U_PP on sub6^2, U_PQ[3] on sub6 x Q6_q, u_QQ[6] on Q6 x Q6)
//     between L2_H (Rect2x4, -U_2) and L4_2D (SuperRect4x6, +(1/7)*sum_{7 edges} U_2).
//   - Exact zero-sum tiling: L2_H gets -(M_2D + U_2), L3_2D gets 0.5*sum_4 M_2D - W4_PPPP,
//     L4_2D gets (1/7)*sum_7 U_2 + 0.25*(W4_PPPP(left) + W4_PPPP(right)).
//   - Checks ALL exact sectors k = 0, 1, 2, 3, 4, 5, 6 of L4_2D!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase48_2d_u2.cpp -o phase48_2d_u2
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
#include <string>
#include <thread>
#include <vector>

using Mat256 = std::array<std::array<double, 256>, 256>;
static Mat256 mat256_zero() { Mat256 M{}; for (auto& r : M) r.fill(0.0); return M; }
static double mat256_norm(const Mat256& M) {
    double s = 0.0; for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) s += M[i][j] * M[i][j]; return std::sqrt(s);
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
                if (b0) ns |= (1 << (2*d)); if (b1) ns |= (1 << (2*d+1));
            }
            r90[s] = ns;
        }
        for (int s = 0; s < 256; ++s) r180[s] = r90[r90[s]];
        for (int s = 0; s < 256; ++s) r270[s] = r90[r180[s]];
    }
    Mat256 project_su2(const Mat256& Min) const {
        std::vector<double> M(256 * 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) M[i * 256 + j] = 0.5 * (Min[i][j] + Min[j][i]);
        std::vector<double> tmp(256 * 256, 0.0), Mout(256 * 256, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, U.data(), 256, M.data(), 256, 0.0, tmp.data(), 256);
        for (int S = 0; S < 5; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
            std::vector<double> OS(mult * mult, 0.0), B(mult * 256, 0.0);
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, 256, 1.0 / nM, &tmp[r0 * 256], 256, &U[r0 * 256], 256, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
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
    Mat256 apply_r180(const Mat256& M) const {
        Mat256 out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) out[i][j] = M[r180[i]][r180[j]];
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
    struct Slice { int pc, na, ne; std::vector<int> tab; };
    std::vector<Slice> slices;
    void init(const Sz0Space& sp, const PopTable& pt12, const PopTable& pt6,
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
            Slice sl; sl.pc = pc;
            sl.na = static_cast<int>(pt12.states_by_pc[pc].size());
            sl.ne = static_cast<int>(pt6.states_by_pc[epc].size());
            sl.tab.resize(sl.na * sl.ne);
            for (int a = 0; a < sl.na; ++a) {
                int as = pt12.states_by_pc[pc][a]; uint32_t base_a = 0;
                for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                for (int e = 0; e < sl.ne; ++e) {
                    int es = pt6.states_by_pc[epc][e]; uint32_t s18 = base_a;
                    for (int b = 0; b < 6; ++b) if ((es >> b) & 1) s18 |= (1u << env_bits[b]);
                    sl.tab[a * sl.ne + e] = sp.state_to_idx[s18];
                }
            }
            slices.push_back(std::move(sl));
        }
    }
};

struct Rect6Map16 {
    struct Slice { int pc, na, ne; std::vector<int> tab; };
    std::vector<Slice> slices;
    void init(const Sz0Space& sp, const PopTable& pt12, const PopTable& pt4,
              const std::array<std::pair<int, int>, 6>& rect) {
        std::array<int, 12> act_bits{}; std::array<bool, 16> used{}; used.fill(false);
        for (int d = 0; d < 6; ++d) {
            int id = rect[d].first, fl = rect[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0); act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::array<int, 4> env_bits{}; int ep = 0;
        for (int b = 0; b < 16; ++b) if (!used[b]) env_bits[ep++] = b;
        for (int pc = 4; pc <= 8; ++pc) {
            int epc = 8 - pc;
            Slice sl; sl.pc = pc;
            sl.na = static_cast<int>(pt12.states_by_pc[pc].size());
            sl.ne = static_cast<int>(pt4.states_by_pc[epc].size());
            sl.tab.resize(sl.na * sl.ne);
            for (int a = 0; a < sl.na; ++a) {
                int as = pt12.states_by_pc[pc][a]; uint32_t base_a = 0;
                for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                for (int e = 0; e < sl.ne; ++e) {
                    int es = pt4.states_by_pc[epc][e]; uint32_t s16 = base_a;
                    for (int b = 0; b < 4; ++b) if ((es >> b) & 1) s16 |= (1u << env_bits[b]);
                    sl.tab[a * sl.ne + e] = sp.state_to_idx[s16];
                }
            }
            slices.push_back(std::move(sl));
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

struct RitzResult { double lam_min; std::vector<double> evals; std::vector<std::vector<double>> vecs; };

template <typename MatVec>
static RitzResult lanczos_vec(int dim, const std::vector<double>* phi_d, int zero_idx, MatVec&& mv,
                              int max_iter = 65, int n_keep = 4,
                              const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
    };
    auto proj_zero = [&](std::vector<double>& v) {
        if (phi_d) {
            if (!phi_d->empty()) { double ov = dot(v, *phi_d); cblas_daxpy(dim, -ov, phi_d->data(), 1, v.data(), 1); }
        } else if (zero_idx >= 0) {
            v[zero_idx] = 0.0;
        }
    };
    std::vector<double> q0(dim); uint64_t rng = seed;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.25 * q0[i];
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
    std::vector<double> T(m * m, 0.0);
    for (int i = 0; i < m; ++i) { T[i * m + i] = alphas[i]; if (i+1 < m) T[i * m + (i+1)] = T[(i+1) * m + i] = betas[i]; }
    std::vector<double> ev(m); char jobz = 'V', uplo = 'U'; __LAPACK_int N = m, lwork = -1, info = 0; double wkopt = 0;
    dsyev_(&jobz, &uplo, &N, T.data(), &N, ev.data(), &wkopt, &lwork, &info);
    lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &N, T.data(), &N, ev.data(), work.data(), &lwork, &info);
    int keep = std::min(n_keep, m);
    RitzResult res; res.lam_min = ev[0];
    for (int r = 0; r < keep; ++r) {
        res.evals.push_back(ev[r]);
        std::vector<double> v(dim, 0.0);
        for (int j = 0; j < m; ++j) cblas_daxpy(dim, T[r * m + j], qs[j].data(), 1, v.data(), 1);
        res.vecs.push_back(std::move(v));
    }
    return res;
}

struct Plaq4Basis23 {
    static constexpr int d = 23, d2 = d * d, d4 = d2 * d2, NQ = 3;
    std::vector<double> V;
    std::array<int, d> sz{};
    std::array<int, d> spin_q{}; // 0 for S=0 (0..5), 1 for S=1 (6..17), 2 for S=2 (18..22)
    std::array<std::vector<double>, 3> S_op;
    std::vector<double> R90, R180;
    std::array<std::vector<int>, 9> st_idx_pc;
    std::array<std::vector<double>, 9> V_pc;
    std::array<std::array<std::vector<double>, 9>, NQ> Q_pc;
    std::array<std::array<bool, 9>, NQ> Q_nonzero{};

    void init(const std::string& vpath, const PopTable& pt8, const SU2Projector8& proj8) {
        V.resize(d * 256);
        std::ifstream fin(vpath, std::ios::binary); assert(fin.good());
        fin.read(reinterpret_cast<char*>(V.data()), d * 256 * sizeof(double));
        for (int k = 0; k < d; ++k) spin_q[k] = (k < 6 ? 0 : (k < 18 ? 1 : 2));
        for (int pc = 0; pc <= 8; ++pc) st_idx_pc[pc].clear();
        for (int k = 0; k < d; ++k) {
            int fpc = -1;
            for (int s = 0; s < 256; ++s) {
                if (std::abs(V[k * 256 + s]) > 1e-10) {
                    int pc = __builtin_popcount(s);
                    if (fpc < 0) fpc = pc; else assert(fpc == pc);
                }
            }
            assert(fpc >= 0); sz[k] = fpc - 4; st_idx_pc[fpc].push_back(k);
        }
        for (int pc = 0; pc <= 8; ++pc) {
            int nr = static_cast<int>(st_idx_pc[pc].size()), nc = static_cast<int>(pt8.states_by_pc[pc].size());
            V_pc[pc].assign(nr * nc, 0.0);
            for (int r = 0; r < nr; ++r)
                for (int c = 0; c < nc; ++c)
                    V_pc[pc][r * nc + c] = V[st_idx_pc[pc][r] * 256 + pt8.states_by_pc[pc][c]];
        }
        std::array<std::vector<double>, NQ> Pfull;
        for (int q = 0; q < NQ; ++q) Pfull[q].assign(256 * 256, 0.0);
        for (int S = 0; S < 5; ++S) {
            int q = (S == 0) ? 0 : (S == 1 ? 1 : 2);
            int mult = proj8.mults[S], nM = 2 * S + 1, rows = mult * nM, r0 = proj8.offsets[S];
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, rows, 1.0,
                        &proj8.U[r0 * 256], 256, &proj8.U[r0 * 256], 256, 1.0, Pfull[q].data(), 256);
        }
        int s_lo[3] = {0, 6, 18}, s_hi[3] = {6, 18, 23};
        for (int q = 0; q < NQ; ++q) {
            int nr = s_hi[q] - s_lo[q];
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, nr, -1.0,
                        &V[s_lo[q] * 256], 256, &V[s_lo[q] * 256], 256, 1.0, Pfull[q].data(), 256);
        }
        for (int pc = 0; pc <= 8; ++pc) {
            int n = static_cast<int>(pt8.states_by_pc[pc].size());
            for (int q = 0; q < NQ; ++q) {
                Q_pc[q][pc].assign(n * n, 0.0);
                double nrm = 0.0;
                for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) {
                    double v = Pfull[q][pt8.states_by_pc[pc][a] * 256 + pt8.states_by_pc[pc][b]];
                    Q_pc[q][pc][a * n + b] = v; nrm += v * v;
                }
                Q_nonzero[q][pc] = (nrm > 1e-12);
            }
        }
        for (int tp = 0; tp < 3; ++tp) {
            std::vector<double> St256(256 * 256, 0.0);
            for (int sp = 0; sp < 8; ++sp) { auto m = make_spin_256(sp, tp); for (int i = 0; i < 65536; ++i) St256[i] += m[i]; }
            std::vector<double> tmp(d * 256, 0.0); S_op[tp].assign(d * d, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, 256, 256, 1.0, V.data(), 256, St256.data(), 256, 0.0, tmp.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d, d, 256, 1.0, tmp.data(), 256, V.data(), 256, 0.0, S_op[tp].data(), d);
        }
        R90.assign(d * d, 0.0); R180.assign(d * d, 0.0);
        for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) {
            double s90 = 0.0, s180 = 0.0;
            for (int x = 0; x < 256; ++x) {
                s90 += V[a * 256 + proj8.r90[x]] * V[b * 256 + x];
                s180 += V[a * 256 + proj8.r180[x]] * V[b * 256 + x];
            }
            R90[a * d + b] = s90; R180[a * d + b] = s180;
        }
    }
};

struct SU2Proj1Body {
    static constexpr int d = Plaq4Basis23::d;
    std::array<int, 3> mults{};
    std::array<std::vector<std::vector<double>>, 3> U;
    void init(const Plaq4Basis23& pb) {
        std::vector<double> S2(d * d, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, d, d, 1.0, pb.S_op[2].data(), d, pb.S_op[1].data(), d, 0.0, S2.data(), d);
        for (int r = 0; r < d; ++r) S2[r * d + r] += pb.sz[r] * (pb.sz[r] + 1.0);
        for (int S = 0; S <= 2; ++S) {
            std::vector<int> hw_idx;
            for (int r = 0; r < d; ++r) if (pb.sz[r] == S) hw_idx.push_back(r);
            int nh = static_cast<int>(hw_idx.size());
            std::vector<double> A(nh * nh);
            for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) A[b * nh + a] = S2[hw_idx[a] * d + hw_idx[b]];
            std::vector<double> w(nh); char jz = 'V', ul = 'U'; __LAPACK_int N = nh, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), work.data(), &lw, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(d, 0.0); for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
                hw_vecs.push_back(std::move(v));
            }
            int mult = static_cast<int>(hw_vecs.size()); mults[S] = mult;
            U[S].resize(2 * S + 1); U[S][2 * S].assign(mult * d, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < d; ++c) U[S][2 * S][a * d + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U[S][M + S].assign(mult * d, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, d, d, 1.0 / denom, pb.S_op[2].data(), d,
                                &U[S][M + 1 + S][a * d], 1, 0.0, &U[S][M + S][a * d], 1);
            }
        }
    }
    void project(std::vector<double>& M) const {
        std::vector<double> B(d * d);
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) B[r * d + c] = 0.5 * (M[r * d + c] + M[c * d + r]);
        M.assign(d * d, 0.0); std::vector<double> tmp, OS;
        for (int S = 0; S <= 2; ++S) {
            int mult = mults[S], nM = 2 * S + 1; OS.assign(mult * mult, 0.0); tmp.resize(mult * d);
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, d, 1.0, Usm, d, B.data(), d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d, 1.0 / nM, tmp.data(), d, Usm, d, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, mult, 1.0, OS.data(), mult, Usm, d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, mult, 1.0, Usm, d, tmp.data(), d, 1.0, M.data(), d);
            }
        }
    }
};

struct SU2Proj2Body {
    static constexpr int d = Plaq4Basis23::d, d2 = d * d;
    std::array<int, 5> mults{};
    std::array<std::vector<std::vector<double>>, 5> U;
    std::vector<double> SwapR180;
    void init(const Plaq4Basis23& pb) {
        std::vector<int> szt(d2);
        for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) szt[i * d + j] = pb.sz[i] + pb.sz[j];
        std::vector<double> Sp(d2 * d2, 0.0), Sm(d2 * d2, 0.0), S2(d2 * d2, 0.0);
        for (int i1 = 0; i1 < d; ++i1) for (int j1 = 0; j1 < d; ++j1) {
            int r = i1 * d + j1;
            for (int i2 = 0; i2 < d; ++i2) {
                int c = i2 * d + j1; Sp[r * d2 + c] += pb.S_op[1][i1 * d + i2]; Sm[r * d2 + c] += pb.S_op[2][i1 * d + i2];
            }
            for (int j2 = 0; j2 < d; ++j2) {
                int c = i1 * d + j2; Sp[r * d2 + c] += pb.S_op[1][j1 * d + j2]; Sm[r * d2 + c] += pb.S_op[2][j1 * d + j2];
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, Sm.data(), d2, Sp.data(), d2, 0.0, S2.data(), d2);
        for (int r = 0; r < d2; ++r) S2[r * d2 + r] += szt[r] * (szt[r] + 1.0);
        for (int S = 0; S <= 4; ++S) {
            std::vector<int> hw_idx;
            for (int r = 0; r < d2; ++r) if (szt[r] == S) hw_idx.push_back(r);
            int nh = static_cast<int>(hw_idx.size());
            std::vector<double> A(nh * nh);
            for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) A[b * nh + a] = S2[hw_idx[a] * d2 + hw_idx[b]];
            std::vector<double> w(nh); char jz = 'V', ul = 'U'; __LAPACK_int N = nh, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), work.data(), &lw, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(d2, 0.0); for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
                hw_vecs.push_back(std::move(v));
            }
            int mult = static_cast<int>(hw_vecs.size()); mults[S] = mult;
            if (S == 0) {
                std::vector<std::vector<double>> gs;
                std::vector<double> e0(d2, 0.0); e0[0] = 1.0; gs.push_back(e0);
                for (auto v : hw_vecs) {
                    for (const auto& u : gs) { double c = cblas_ddot(d2, u.data(), 1, v.data(), 1); cblas_daxpy(d2, -c, u.data(), 1, v.data(), 1); }
                    double nrm = std::sqrt(cblas_ddot(d2, v.data(), 1, v.data(), 1));
                    if (nrm > 1e-6) { cblas_dscal(d2, 1.0 / nrm, v.data(), 1); gs.push_back(v); }
                }
                hw_vecs = std::move(gs);
            }
            U[S].resize(2 * S + 1); U[S][2 * S].assign(mult * d2, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < d2; ++c) U[S][2 * S][a * d2 + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U[S][M + S].assign(mult * d2, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, d2, d2, 1.0 / denom, Sm.data(), d2,
                                &U[S][M + 1 + S][a * d2], 1, 0.0, &U[S][M + S][a * d2], 1);
            }
        }
        SwapR180.assign(d2 * d2, 0.0);
        for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j)
            for (int k = 0; k < d; ++k) for (int l = 0; l < d; ++l)
                SwapR180[(i * d + j) * d2 + (k * d + l)] = pb.R180[i * d + l] * pb.R180[j * d + k];
    }
    void project(std::vector<double>& M) const {
        std::vector<double> tmp(d2 * d2, 0.0), sw(d2 * d2, 0.0), B(d2 * d2, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, SwapR180.data(), d2, M.data(), d2, 0.0, tmp.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d2, d2, d2, 1.0, tmp.data(), d2, SwapR180.data(), d2, 0.0, sw.data(), d2);
        for (int r = 0; r < d2; ++r) for (int c = 0; c < d2; ++c)
            B[r * d2 + c] = 0.25 * (M[r * d2 + c] + M[c * d2 + r] + sw[r * d2 + c] + sw[c * d2 + r]);
        M.assign(d2 * d2, 0.0); std::vector<double> OS;
        for (int S = 0; S <= 4; ++S) {
            int mult = mults[S]; if (mult == 0) continue;
            int nM = 2 * S + 1; OS.assign(mult * mult, 0.0); tmp.resize(mult * d2);
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d2, d2, 1.0, Usm, d2, B.data(), d2, 0.0, tmp.data(), d2);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d2, 1.0 / nM, tmp.data(), d2, Usm, d2, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d2, mult, 1.0, OS.data(), mult, Usm, d2, 0.0, tmp.data(), d2);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d2, d2, mult, 1.0, Usm, d2, tmp.data(), d2, 1.0, M.data(), d2);
            }
        }
    }
};

// SU(2) + Swap projector on sub6^2 (36x36) and SU(2) projector on sub6 (6x6)
struct Sub6Proj2 {
    static constexpr int ds = 6, ds2 = ds * ds;
    static constexpr std::array<int, ds> sub_idx = {0, 1, 2, 6, 7, 8};
    std::array<int, ds> sz6{};
    std::array<double, ds> r90_sgn{};
    std::array<int, 3> mults2{};
    std::array<std::vector<std::vector<double>>, 3> U2;
    void init(const Plaq4Basis23& pb) {
        constexpr int d = Plaq4Basis23::d;
        std::array<std::vector<double>, 3> Sp6;
        for (int tp = 0; tp < 3; ++tp) {
            Sp6[tp].assign(ds * ds, 0.0);
            for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
                Sp6[tp][a * ds + b] = pb.S_op[tp][sub_idx[a] * d + sub_idx[b]];
        }
        for (int a = 0; a < ds; ++a) {
            sz6[a] = pb.sz[sub_idx[a]];
            r90_sgn[a] = pb.R90[sub_idx[a] * d + sub_idx[a]];
            assert(std::abs(std::abs(r90_sgn[a]) - 1.0) < 1e-8);
        }
        std::vector<int> szt(ds2);
        for (int i = 0; i < ds; ++i) for (int j = 0; j < ds; ++j) szt[i * ds + j] = sz6[i] + sz6[j];
        std::vector<double> Sp(ds2 * ds2, 0.0), Sm(ds2 * ds2, 0.0), S2(ds2 * ds2, 0.0);
        for (int i1 = 0; i1 < ds; ++i1) for (int j1 = 0; j1 < ds; ++j1) {
            int r = i1 * ds + j1;
            for (int i2 = 0; i2 < ds; ++i2) {
                int c = i2 * ds + j1; Sp[r * ds2 + c] += Sp6[1][i1 * ds + i2]; Sm[r * ds2 + c] += Sp6[2][i1 * ds + i2];
            }
            for (int j2 = 0; j2 < ds; ++j2) {
                int c = i1 * ds + j2; Sp[r * ds2 + c] += Sp6[1][j1 * ds + j2]; Sm[r * ds2 + c] += Sp6[2][j1 * ds + j2];
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ds2, ds2, ds2, 1.0, Sm.data(), ds2, Sp.data(), ds2, 0.0, S2.data(), ds2);
        for (int r = 0; r < ds2; ++r) S2[r * ds2 + r] += szt[r] * (szt[r] + 1.0);
        for (int S = 0; S <= 2; ++S) {
            std::vector<int> hw_idx;
            for (int r = 0; r < ds2; ++r) if (szt[r] == S) hw_idx.push_back(r);
            int nh = static_cast<int>(hw_idx.size());
            std::vector<double> A(nh * nh);
            for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) A[b * nh + a] = S2[hw_idx[a] * ds2 + hw_idx[b]];
            std::vector<double> w(nh); char jz = 'V', ul = 'U'; __LAPACK_int N = nh, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), work.data(), &lw, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(ds2, 0.0); for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
                hw_vecs.push_back(std::move(v));
            }
            if (S == 0) {
                std::vector<std::vector<double>> gs;
                std::vector<double> e0(ds2, 0.0); e0[0] = 1.0; gs.push_back(e0);
                for (auto v : hw_vecs) {
                    for (const auto& u : gs) { double c = cblas_ddot(ds2, u.data(), 1, v.data(), 1); cblas_daxpy(ds2, -c, u.data(), 1, v.data(), 1); }
                    double nrm = std::sqrt(cblas_ddot(ds2, v.data(), 1, v.data(), 1));
                    if (nrm > 1e-6) { cblas_dscal(ds2, 1.0 / nrm, v.data(), 1); gs.push_back(v); }
                }
                hw_vecs = std::move(gs);
            }
            int mult = static_cast<int>(hw_vecs.size()); mults2[S] = mult;
            U2[S].resize(2 * S + 1); U2[S][2 * S].assign(mult * ds2, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < ds2; ++c) U2[S][2 * S][a * ds2 + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U2[S][M + S].assign(mult * ds2, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, ds2, ds2, 1.0 / denom, Sm.data(), ds2,
                                &U2[S][M + 1 + S][a * ds2], 1, 0.0, &U2[S][M + S][a * ds2], 1);
            }
        }
    }
    void project_2body(std::vector<double>& M) const {
        // Symmetrize Hermitian + Swap (since R180 = I_6 on sub6)
        std::vector<double> B(ds2 * ds2, 0.0);
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
        for (int c = 0; c < ds; ++c) for (int e = 0; e < ds; ++e) {
            int r = a * ds + b, col = c * ds + e;
            int rs = b * ds + a, cs = e * ds + c;
            B[r * ds2 + col] = 0.25 * (M[r * ds2 + col] + M[col * ds2 + r] + M[rs * ds2 + cs] + M[cs * ds2 + rs]);
        }
        M.assign(ds2 * ds2, 0.0);
        std::vector<double> tmp, OS;
        for (int S = 0; S <= 2; ++S) {
            int mult = mults2[S], nM = 2 * S + 1;
            OS.assign(mult * mult, 0.0); tmp.resize(mult * ds2);
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U2[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, ds2, ds2, 1.0, Usm, ds2, B.data(), ds2, 0.0, tmp.data(), ds2);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, ds2, 1.0 / nM, tmp.data(), ds2, Usm, ds2, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b) OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            if (S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
            for (int Mz = -S; Mz <= S; ++Mz) {
                const double* Usm = U2[S][Mz + S].data();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, ds2, mult, 1.0, OS.data(), mult, Usm, ds2, 0.0, tmp.data(), ds2);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, ds2, ds2, mult, 1.0, Usm, ds2, tmp.data(), ds2, 1.0, M.data(), ds2);
            }
        }
    }
    void project_1body(std::vector<double>& M) const {
        // sub6 = {0,1,2} (S=0) + {3,4,5} (S=1 triplet, M=-1,0,+1)
        std::vector<double> out(ds * ds, 0.0);
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) out[a * ds + b] = 0.5 * (M[a * ds + b] + M[b * ds + a]);
        double t = (M[3 * ds + 3] + M[4 * ds + 4] + M[5 * ds + 5]) / 3.0;
        out[3 * ds + 3] = out[4 * ds + 4] = out[5 * ds + 5] = t;
        M = std::move(out);
    }
    std::vector<double> rot90_2body(const std::vector<double>& M) const {
        std::vector<double> out(ds2 * ds2, 0.0);
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b) {
            double sr = r90_sgn[a] * r90_sgn[b];
            int r = a * ds + b;
            for (int c = 0; c < ds; ++c) for (int e = 0; e < ds; ++e) {
                double sc = r90_sgn[c] * r90_sgn[e];
                out[r * ds2 + c * ds + e] = sr * sc * M[r * ds2 + c * ds + e];
            }
        }
        return out;
    }
    std::vector<double> rot90_1body(const std::vector<double>& M) const {
        std::vector<double> out(ds * ds, 0.0);
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
            out[a * ds + b] = r90_sgn[a] * r90_sgn[b] * M[a * ds + b];
        return out;
    }
};

struct Sub6Space4 {
    static constexpr int ds = 6, ds4 = ds * ds * ds * ds;
    static constexpr std::array<int, ds> sub_idx = {0, 1, 2, 6, 7, 8};
    std::array<int, ds> sz6{};
    std::array<double, ds * ds> R90_6{};
    std::array<std::vector<int>, 9> st_by_sz;
    std::array<int, ds4> pos_in_sz{};
    std::array<int, 5> mults{};
    std::array<std::vector<std::vector<double>>, 5> U;
    std::array<std::vector<double>, 5> R90_S, R180_S, R270_S;
    size_t n_w4_params = 0;
    std::array<size_t, 5> w4_off{};

    void init(const Plaq4Basis23& pb) {
        constexpr int d = Plaq4Basis23::d;
        std::array<std::vector<double>, 3> Sp6;
        for (int tp = 0; tp < 3; ++tp) {
            Sp6[tp].assign(ds * ds, 0.0);
            for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
                Sp6[tp][a * ds + b] = pb.S_op[tp][sub_idx[a] * d + sub_idx[b]];
        }
        for (int a = 0; a < ds; ++a) {
            sz6[a] = pb.sz[sub_idx[a]];
            for (int b = 0; b < ds; ++b) R90_6[a * ds + b] = pb.R90[sub_idx[a] * d + sub_idx[b]];
        }
        for (int b0 = 0; b0 < ds; ++b0) for (int b1 = 0; b1 < ds; ++b1)
        for (int b2 = 0; b2 < ds; ++b2) for (int b3 = 0; b3 < ds; ++b3) {
            int code = ((b0 * ds + b1) * ds + b2) * ds + b3;
            int s = sz6[b0] + sz6[b1] + sz6[b2] + sz6[b3];
            pos_in_sz[code] = static_cast<int>(st_by_sz[s + 4].size());
            st_by_sz[s + 4].push_back(code);
        }
        auto decode = [&](int code, int b[4]) {
            b[3] = code % ds; code /= ds; b[2] = code % ds; code /= ds;
            b[1] = code % ds; code /= ds; b[0] = code;
        };
        std::array<std::vector<double>, 8> Sm_blk, Sp_blk;
        for (int m = -4; m <= 3; ++m) {
            int d_lo = static_cast<int>(st_by_sz[m + 4].size());
            int d_hi = static_cast<int>(st_by_sz[m + 5].size());
            Sm_blk[m + 4].assign(d_lo * d_hi, 0.0); Sp_blk[m + 4].assign(d_hi * d_lo, 0.0);
            for (int c = 0; c < d_hi; ++c) {
                int b[4]; decode(st_by_sz[m + 5][c], b);
                for (int site = 0; site < 4; ++site) {
                    int orig = b[site];
                    for (int nb = 0; nb < ds; ++nb) {
                        double val = Sp6[2][nb * ds + orig];
                        if (std::abs(val) < 1e-12) continue;
                        b[site] = nb;
                        int ncode = ((b[0] * ds + b[1]) * ds + b[2]) * ds + b[3];
                        int r = pos_in_sz[ncode];
                        Sm_blk[m + 4][r * d_hi + c] += val; Sp_blk[m + 4][c * d_lo + r] += val;
                    }
                    b[site] = orig;
                }
            }
        }
        n_w4_params = 0;
        for (int S = 0; S <= 4; ++S) {
            int dimM = static_cast<int>(st_by_sz[S + 4].size());
            std::vector<double> S2(dimM * dimM, 0.0);
            if (S < 4) {
                int dimP = static_cast<int>(st_by_sz[S + 5].size());
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dimM, dimM, dimP, 1.0,
                            Sm_blk[S + 4].data(), dimP, Sp_blk[S + 4].data(), dimM, 0.0, S2.data(), dimM);
            }
            for (int i = 0; i < dimM; ++i) S2[i * dimM + i] += S * (S + 1.0);
            std::vector<double> A(dimM * dimM);
            for (int r = 0; r < dimM; ++r) for (int c = 0; c < dimM; ++c) A[c * dimM + r] = S2[r * dimM + c];
            std::vector<double> w(dimM); char jz = 'V', ul = 'U'; __LAPACK_int N = dimM, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, A.data(), &N, w.data(), work.data(), &lw, &info);
            std::vector<std::vector<double>> hw_vecs;
            for (int k = 0; k < dimM; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
                std::vector<double> v(dimM); for (int r = 0; r < dimM; ++r) v[r] = A[k * dimM + r];
                hw_vecs.push_back(std::move(v));
            }
            if (S == 0) {
                int zpos = pos_in_sz[0];
                std::vector<std::vector<double>> gs;
                std::vector<double> e0(dimM, 0.0); e0[zpos] = 1.0; gs.push_back(e0);
                for (auto v : hw_vecs) {
                    for (const auto& u : gs) { double c = cblas_ddot(dimM, u.data(), 1, v.data(), 1); cblas_daxpy(dimM, -c, u.data(), 1, v.data(), 1); }
                    double nrm = std::sqrt(cblas_ddot(dimM, v.data(), 1, v.data(), 1));
                    if (nrm > 1e-6) { cblas_dscal(dimM, 1.0 / nrm, v.data(), 1); gs.push_back(v); }
                }
                hw_vecs = std::move(gs);
            }
            int mult = static_cast<int>(hw_vecs.size()); mults[S] = mult;
            w4_off[S] = n_w4_params; n_w4_params += static_cast<size_t>(mult) * mult;
            U[S].resize(2 * S + 1); U[S][2 * S].assign(mult * dimM, 0.0);
            for (int a = 0; a < mult; ++a) for (int c = 0; c < dimM; ++c) U[S][2 * S][a * dimM + c] = hw_vecs[a][c];
            for (int M = S - 1; M >= -S; --M) {
                int d_lo = static_cast<int>(st_by_sz[M + 4].size()), d_hi = static_cast<int>(st_by_sz[M + 5].size());
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (M + 1) * M));
                U[S][M + S].assign(mult * d_lo, 0.0);
                for (int a = 0; a < mult; ++a)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, d_lo, d_hi, 1.0 / denom, Sm_blk[M + 4].data(), d_hi,
                                &U[S][M + 1 + S][a * d_hi], 1, 0.0, &U[S][M + S][a * d_lo], 1);
            }
            std::vector<double> R90_sz(dimM * dimM, 0.0);
            for (int r = 0; r < dimM; ++r) {
                int br[4]; decode(st_by_sz[S + 4][r], br);
                for (int c = 0; c < dimM; ++c) {
                    int bc[4]; decode(st_by_sz[S + 4][c], bc);
                    double v = R90_6[br[0] * ds + bc[1]] * R90_6[br[1] * ds + bc[3]]
                             * R90_6[br[2] * ds + bc[0]] * R90_6[br[3] * ds + bc[2]];
                    if (std::abs(v) > 1e-12) R90_sz[r * dimM + c] = v;
                }
            }
            std::vector<double> tmp(mult * dimM, 0.0); R90_S[S].assign(mult * mult, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dimM, dimM, 1.0, U[S][2 * S].data(), dimM, R90_sz.data(), dimM, 0.0, tmp.data(), dimM);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, dimM, 1.0, tmp.data(), dimM, U[S][2 * S].data(), dimM, 0.0, R90_S[S].data(), mult);
            R180_S[S].assign(mult * mult, 0.0); R270_S[S].assign(mult * mult, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, mult, mult, 1.0, R90_S[S].data(), mult, R90_S[S].data(), mult, 0.0, R180_S[S].data(), mult);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, mult, mult, 1.0, R180_S[S].data(), mult, R90_S[S].data(), mult, 0.0, R270_S[S].data(), mult);
        }
    }

    void project_w4(std::vector<double>& W4_S) const {
        std::vector<double> tmp;
        for (int S = 0; S <= 4; ++S) {
            int m = mults[S]; double* B = &W4_S[w4_off[S]];
            for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) {
                double v = 0.5 * (B[i * m + j] + B[j * m + i]); B[i * m + j] = B[j * m + i] = v;
            }
            if (S == 0) for (int i = 0; i < m; ++i) B[i] = B[i * m] = 0.0;
            std::vector<double> acc(m * m, 0.0);
            for (int i = 0; i < m * m; ++i) acc[i] = 0.25 * B[i];
            const std::array<const std::vector<double>*, 3> Rs = {&R90_S[S], &R180_S[S], &R270_S[S]};
            tmp.resize(m * m);
            for (const auto* R : Rs) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, m, m, 1.0, R->data(), m, B, m, 0.0, tmp.data(), m);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, m, m, 0.25, tmp.data(), m, R->data(), m, 1.0, acc.data(), m);
            }
            for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) {
                double v = 0.5 * (acc[i * m + j] + acc[j * m + i]); acc[i * m + j] = acc[j * m + i] = v;
            }
            if (S == 0) for (int i = 0; i < m; ++i) acc[i] = acc[i * m] = 0.0;
            std::copy(acc.begin(), acc.end(), B);
        }
    }

    std::array<std::vector<double>, 9> expand_sz(const std::vector<double>& W4_S) const {
        std::array<std::vector<double>, 9> Wsz;
        for (int M = -2; M <= 2; ++M) {
            int dm = static_cast<int>(st_by_sz[M + 4].size());
            Wsz[M + 4].assign(dm * dm, 0.0);
            for (int S = std::abs(M); S <= 4; ++S) {
                int mult = mults[S];
                const double* Usm = U[S][M + S].data();
                const double* Ws = &W4_S[w4_off[S]];
                std::vector<double> tmp(mult * dm, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dm, mult, 1.0, Ws, mult, Usm, dm, 0.0, tmp.data(), dm);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dm, dm, mult, 1.0, Usm, dm, tmp.data(), dm, 1.0, Wsz[M + 4].data(), dm);
            }
        }
        return Wsz;
    }

    void pullback_sz(const std::array<std::vector<double>, 9>& Gsz, std::vector<double>& G_W4_S) const {
        G_W4_S.assign(n_w4_params, 0.0);
        for (int M = -2; M <= 2; ++M) {
            if (Gsz[M + 4].empty()) continue;
            int dm = static_cast<int>(st_by_sz[M + 4].size());
            for (int S = std::abs(M); S <= 4; ++S) {
                int mult = mults[S];
                const double* Usm = U[S][M + S].data();
                std::vector<double> tmp(mult * dm, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dm, dm, 1.0, Usm, dm, Gsz[M + 4].data(), dm, 0.0, tmp.data(), dm);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, dm, 1.0, tmp.data(), dm, Usm, dm, 1.0, &G_W4_S[w4_off[S]], mult);
            }
        }
        project_w4(G_W4_S);
    }
};

static std::vector<double> solve_simplex_qp(const std::vector<double>& Q, const std::vector<double>& e, double mu) {
    int B = static_cast<int>(e.size());
    std::vector<double> a(B, 0.0);
    int best0 = static_cast<int>(std::min_element(e.begin(), e.end()) - e.begin());
    a[best0] = 1.0;
    if (B == 1) return a;
    double inv_mu = 1.0 / mu;
    std::vector<double> grad(B);
    for (int i = 0; i < B; ++i) grad[i] = e[i] + inv_mu * Q[i * B + best0];
    for (int it = 0; it < 5000; ++it) {
        int i_min = 0, j_max = -1;
        double g_min = grad[0], g_max = -1e300;
        for (int k = 0; k < B; ++k) {
            if (grad[k] < g_min) { g_min = grad[k]; i_min = k; }
            if (a[k] > 1e-14 && grad[k] > g_max) { g_max = grad[k]; j_max = k; }
        }
        if (j_max < 0 || g_max - g_min < 1e-12) break;
        double denom = inv_mu * (Q[i_min * B + i_min] + Q[j_max * B + j_max] - 2.0 * Q[i_min * B + j_max]);
        double delta = (denom > 1e-18) ? std::min(a[j_max], (g_max - g_min) / denom) : a[j_max];
        if (delta <= 1e-15) break;
        a[i_min] += delta; a[j_max] -= delta;
        for (int k = 0; k < B; ++k) grad[k] += delta * inv_mu * (Q[k * B + i_min] - Q[k * B + j_max]);
    }
    double s = std::accumulate(a.begin(), a.end(), 0.0);
    for (double& v : a) v /= s;
    return a;
}

struct Cut { double c = 0.0; std::vector<double> g; };

// Helper: Sz=0 space on n copies of sub6 (n = 1..6)
struct Sub6ProdSpace {
    static constexpr int ds = 6;
    int n = 0, dim = 0;
    std::vector<std::array<int, 6>> cfgs;
    std::vector<int> code_to_idx;
    void init(int n_sites, const std::array<int, 6>& sz6) {
        n = n_sites;
        int tot = 1; for (int i = 0; i < n; ++i) tot *= ds;
        code_to_idx.assign(tot, -1);
        for (int code = 0; code < tot; ++code) {
            std::array<int, 6> c{}; int tmp = code, s = 0;
            for (int i = n - 1; i >= 0; --i) { c[i] = tmp % ds; tmp /= ds; s += sz6[c[i]]; }
            if (s == 0) {
                code_to_idx[code] = static_cast<int>(cfgs.size());
                cfgs.push_back(c);
            }
        }
        dim = static_cast<int>(cfgs.size());
    }
    int encode(const std::array<int, 6>& c) const {
        int code = 0; for (int i = 0; i < n; ++i) code = code * ds + c[i]; return code;
    }
};

// Generic dense small-cluster Hamiltonian builder on sub6^n (n = 1..4) for L4_2D k >= 2 sectors!
// 2x3 plaquette graph: sites 0,1,2 (top row), 3,4,5 (bottom row)
// 7 edges: horiz {0-1, 1-2, 3-4, 4-5} (type 0), vert {0-3, 1-4, 2-5} (type 1)
static constexpr int L4_EU[7] = {0, 1, 3, 4, 0, 1, 2};
static constexpr int L4_EV[7] = {1, 2, 4, 5, 3, 4, 5};
static constexpr int L4_ET[7] = {0, 0, 0, 0, 1, 1, 1};
static constexpr double U2_W = 1.0 / 7.0;

int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    double g_test = 0.6551;
    int max_iters = 80;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--g" && i + 1 < argc) g_test = std::stod(argv[++i]);
        else if (std::string(argv[i]) == "--iters" && i + 1 < argc) max_iters = std::stoi(argv[++i]);
    }

    constexpr int d = Plaq4Basis23::d, d2 = Plaq4Basis23::d2, d4 = Plaq4Basis23::d4, NQ = Plaq4Basis23::NQ;
    constexpr int ds = Sub6Space4::ds, ds2 = ds * ds, ds4 = ds2 * ds2;

    PopTable pt12(12), pt8(8), pt6(6), pt4(4);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);
    Sz0Space sp16(16), sp18(18);
    Plaq4Basis23 pb; pb.init("rdm23_basis.bin", pt8, proj8);
    SU2Proj1Body proj1; proj1.init(pb);
    SU2Proj2Body proj2; proj2.init(pb);
    Sub6Space4 sub6; sub6.init(pb);
    Sub6Proj2 proj6_2; proj6_2.init(pb);

    std::array<int, d> rdm23_to_sub6; rdm23_to_sub6.fill(-1);
    for (int i = 0; i < ds; ++i) rdm23_to_sub6[Sub6Space4::sub_idx[i]] = i;

    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
    r2x4_A.init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    r2x4_B.init({{{4,0}, {5,0}, {6,0}, {7,0}}});
    r2x4_mid.init({{{4,1}, {1,0}, {2,1}, {7,0}}});

    std::array<Rect6Map18, 4> rects18;
    rects18[0].init(sp18, pt12, pt6, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
    rects18[1].init(sp18, pt12, pt6, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
    rects18[2].init(sp18, pt12, pt6, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
    rects18[3].init(sp18, pt12, pt6, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);

    std::array<Rect6Map16, 2> rects2_w6;
    rects2_w6[0].init(sp16, pt12, pt4, {{{1,0},{4,0},{5,0},{2,0},{7,0},{6,0}}});
    rects2_w6[1].init(sp16, pt12, pt4, {{{7,1},{2,1},{3,1},{4,1},{1,1},{0,1}}});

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
            for (int b = 0; b < r2x4_nB[pcA]; ++b)
                r2x4_tab[pcA][a * r2x4_nB[pcA] + b] = sp16.state_to_idx[sA | (pt8.states_by_pc[pcB][b] << 8)];
        }
    }

    // Warm-start from test2d_6551_best.bin!
    Mat256 O4_ev = mat256_zero(), O4_od = mat256_zero(), W_P = mat256_zero(), W_B = mat256_zero(), O4_R = mat256_zero();
    Op12 O6, W6; O6.init(pt12); W6.init(pt12);
    std::vector<double> M_PP(d4, 0.0);
    std::array<std::vector<double>, NQ> M_PQ; for (int q = 0; q < NQ; ++q) M_PQ[q].assign(d2, 0.0);
    std::array<double, 6> m_QQ{}; m_QQ.fill(0.0);
    std::vector<double> W4_S(sub6.n_w4_params, 0.0);
    std::vector<double> U_PP(ds4, 0.0);
    std::array<std::vector<double>, NQ> U_PQ; for (int q = 0; q < NQ; ++q) U_PQ[q].assign(ds2, 0.0);
    std::array<double, 6> u_QQ{}; u_QQ.fill(0.0);
    {
        std::ifstream fin("test2d_6551_best.bin", std::ios::binary); assert(fin.good());
        double gs = 0, hs = 0;
        fin.read(reinterpret_cast<char*>(&gs), 8);
        fin.read(reinterpret_cast<char*>(&hs), 8);
        std::vector<double> dummyV(d * 256); fin.read(reinterpret_cast<char*>(dummyV.data()), d * 256 * 8);
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4_ev[i].data()), 256 * 8);
        O4_od = O4_ev;
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_P[i].data()), 256 * 8);
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_B[i].data()), 256 * 8);
        Mat256 dummyWC; for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(dummyWC[i].data()), 256 * 8);
        fin.read(reinterpret_cast<char*>(M_PP.data()), d4 * 8);
        for (int q = 0; q < NQ; ++q) fin.read(reinterpret_cast<char*>(M_PQ[q].data()), d2 * 8);
        fin.read(reinterpret_cast<char*>(m_QQ.data()), 6 * 8);
        for (int pc = 0; pc <= 12; ++pc) fin.read(reinterpret_cast<char*>(O6.blk[pc].data()), O6.blk[pc].size() * 8);
        for (int pc = 0; pc <= 12; ++pc) fin.read(reinterpret_cast<char*>(W6.blk[pc].data()), W6.blk[pc].size() * 8);
        std::cout << "Loaded warm-start from test2d_6551_best.bin (g=" << gs << ")" << std::endl;
    }

    std::vector<double> R90_2(d4, 0.0);
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k) for (int l = 0; l < d; ++l)
            R90_2[(i * d + j) * d2 + (k * d + l)] = pb.R90[i * d + k] * pb.R90[j * d + l];

    std::vector<int> map4(d4, -1); int dim4 = 0;
    std::vector<int> sub6_to_dim4(sub6.st_by_sz[4].size(), -1);
    for (int b0 = 0; b0 < d; ++b0) for (int b1 = 0; b1 < d; ++b1)
    for (int b2 = 0; b2 < d; ++b2) for (int b3 = 0; b3 < d; ++b3)
        if (pb.sz[b0] + pb.sz[b1] + pb.sz[b2] + pb.sz[b3] == 0) {
            int idx = dim4++;
            map4[(((b0 * d + b1) * d + b2) * d + b3)] = idx;
            if (rdm23_to_sub6[b0] >= 0 && rdm23_to_sub6[b1] >= 0 && rdm23_to_sub6[b2] >= 0 && rdm23_to_sub6[b3] >= 0) {
                int code6 = ((rdm23_to_sub6[b0] * ds + rdm23_to_sub6[b1]) * ds + rdm23_to_sub6[b2]) * ds + rdm23_to_sub6[b3];
                sub6_to_dim4[sub6.pos_in_sz[code6]] = idx;
            }
        }
    int zero4 = map4[0];

    const int edge_u[4] = {0, 2, 0, 1}, edge_v[4] = {1, 3, 2, 3}, edge_tp[4] = {0, 0, 1, 1};
    struct EdgeMap4 { std::array<std::vector<int>, 9> idx_tab, pair_codes; std::array<int, 9> n_act{}, n_env{}; };
    std::array<EdgeMap4, 4> emaps4;
    for (int e = 0; e < 4; ++e) {
        int u = edge_u[e], v = edge_v[e]; std::array<int, 2> ep_pos{}; int ep = 0;
        for (int p = 0; p < 4; ++p) if (p != u && p != v) ep_pos[ep++] = p;
        for (int sp = -4; sp <= 4; ++sp) {
            int sidx = sp + 4; std::vector<std::pair<int, int>> act, env;
            for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) {
                if (pb.sz[a] + pb.sz[b] == sp) act.emplace_back(a, b);
                if (pb.sz[a] + pb.sz[b] == -sp) env.emplace_back(a, b);
            }
            emaps4[e].n_act[sidx] = static_cast<int>(act.size()); emaps4[e].n_env[sidx] = static_cast<int>(env.size());
            emaps4[e].pair_codes[sidx].resize(act.size());
            for (size_t a = 0; a < act.size(); ++a) emaps4[e].pair_codes[sidx][a] = act[a].first * d + act[a].second;
            emaps4[e].idx_tab[sidx].resize(act.size() * env.size());
            for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                int cfg[4]; cfg[u] = act[a].first; cfg[v] = act[a].second; cfg[ep_pos[0]] = env[b].first; cfg[ep_pos[1]] = env[b].second;
                emaps4[e].idx_tab[sidx][a * env.size() + b] = map4[(((cfg[0]*d+cfg[1])*d+cfg[2])*d+cfg[3])];
            }
        }
    }

    std::vector<int> map3(d * d * d, -1); int dim3 = 0;
    for (int b0 = 0; b0 < d; ++b0) for (int b1 = 0; b1 < d; ++b1) for (int b2 = 0; b2 < d; ++b2)
        if (pb.sz[b0] + pb.sz[b1] + pb.sz[b2] == 0) map3[(b0 * d + b1) * d + b2] = dim3++;
    struct EdgeMap3 { std::array<std::vector<int>, 5> idx_tab, pair_codes; std::array<int, 5> n_act{}, n_env{}; };
    std::array<EdgeMap3, 2> emaps3; const int e3_u[2] = {0, 0}, e3_v[2] = {1, 2}, e3_env[2] = {2, 1};
    for (int e = 0; e < 2; ++e) for (int sp = -2; sp <= 2; ++sp) {
        int sidx = sp + 2; std::vector<std::pair<int, int>> act; std::vector<int> env;
        for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) if (pb.sz[a] + pb.sz[b] == sp) act.emplace_back(a, b);
        for (int c = 0; c < d; ++c) if (pb.sz[c] == -sp) env.push_back(c);
        emaps3[e].n_act[sidx] = static_cast<int>(act.size()); emaps3[e].n_env[sidx] = static_cast<int>(env.size());
        emaps3[e].pair_codes[sidx].resize(act.size());
        for (size_t a = 0; a < act.size(); ++a) emaps3[e].pair_codes[sidx][a] = act[a].first * d + act[a].second;
        emaps3[e].idx_tab[sidx].resize(act.size() * env.size());
        for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
            int cfg[3]; cfg[e3_u[e]] = act[a].first; cfg[e3_v[e]] = act[a].second; cfg[e3_env[e]] = env[b];
            emaps3[e].idx_tab[sidx][a * env.size() + b] = map3[(cfg[0] * d + cfg[1]) * d + cfg[2]];
        }
    }
    struct SiteMap3 { std::array<std::vector<int>, 5> idx_tab, act_codes; std::array<int, 5> n_act{}, n_env{}; };
    std::array<SiteMap3, 2> smaps3; const int s3_pos[2] = {2, 1};
    for (int ip = 0; ip < 2; ++ip) {
        int pos = s3_pos[ip], o0 = 0, o1 = (pos == 2 ? 1 : 2);
        for (int sp = -2; sp <= 2; ++sp) {
            int sidx = sp + 2; std::vector<int> act; std::vector<std::pair<int, int>> env;
            for (int a = 0; a < d; ++a) if (pb.sz[a] == sp) act.push_back(a);
            for (int c0 = 0; c0 < d; ++c0) for (int c1 = 0; c1 < d; ++c1) if (pb.sz[c0] + pb.sz[c1] == -sp) env.emplace_back(c0, c1);
            smaps3[ip].n_act[sidx] = static_cast<int>(act.size()); smaps3[ip].n_env[sidx] = static_cast<int>(env.size());
            smaps3[ip].act_codes[sidx] = act; smaps3[ip].idx_tab[sidx].resize(act.size() * env.size());
            for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                int cfg[3]; cfg[pos] = act[a]; cfg[o0] = env[b].first; cfg[o1] = env[b].second;
                smaps3[ip].idx_tab[sidx][a * env.size() + b] = map3[(cfg[0] * d + cfg[1]) * d + cfg[2]];
            }
        }
    }

    // Sub6 product spaces for L4_2D: n = 1..6
    std::array<Sub6ProdSpace, 7> sp6;
    for (int n = 1; n <= 6; ++n) sp6[n].init(n, sub6.sz6);
    int dim6 = sp6[6].dim, zero6 = sp6[6].code_to_idx[0];
    int dim5 = sp6[5].dim;

    // L4_2D k=0: 2 W4 patches + 7 U2 edges
    struct PatchMap6 { struct Slice { int M, na, ne; std::vector<int> tab; }; std::vector<Slice> slices; };
    std::array<PatchMap6, 2> pmaps6;
    const int p6_act[2][4] = {{0, 1, 3, 4}, {1, 2, 4, 5}};
    const int p6_env[2][2] = {{2, 5}, {0, 3}};
    for (int side = 0; side < 2; ++side) {
        for (int M = -2; M <= 2; ++M) {
            std::vector<std::pair<int, int>> env;
            for (int e0 = 0; e0 < ds; ++e0) for (int e1 = 0; e1 < ds; ++e1)
                if (sub6.sz6[e0] + sub6.sz6[e1] == -M) env.emplace_back(e0, e1);
            int na = static_cast<int>(sub6.st_by_sz[M + 4].size()), ne = static_cast<int>(env.size());
            if (na == 0 || ne == 0) continue;
            PatchMap6::Slice sl; sl.M = M; sl.na = na; sl.ne = ne; sl.tab.resize(na * ne);
            for (int a = 0; a < na; ++a) {
                int code = sub6.st_by_sz[M + 4][a];
                int ba[4]; ba[3]=code%ds; code/=ds; ba[2]=code%ds; code/=ds; ba[1]=code%ds; code/=ds; ba[0]=code;
                for (int e = 0; e < ne; ++e) {
                    std::array<int, 6> cfg{};
                    for (int k = 0; k < 4; ++k) cfg[p6_act[side][k]] = ba[k];
                    cfg[p6_env[side][0]] = env[e].first; cfg[p6_env[side][1]] = env[e].second;
                    sl.tab[a * ne + e] = sp6[6].code_to_idx[sp6[6].encode(cfg)];
                }
            }
            pmaps6[side].slices.push_back(std::move(sl));
        }
    }
    struct EdgeMap6 { struct Slice { int sp, na, ne; std::vector<int> pair_codes, tab; }; std::vector<Slice> slices; };
    std::array<EdgeMap6, 7> emaps6;
    for (int e = 0; e < 7; ++e) {
        int u = L4_EU[e], v = L4_EV[e];
        std::array<int, 4> ep_pos{}; int ep = 0;
        for (int p = 0; p < 6; ++p) if (p != u && p != v) ep_pos[ep++] = p;
        for (int sp = -2; sp <= 2; ++sp) {
            std::vector<std::pair<int, int>> act;
            for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b) if (sub6.sz6[a] + sub6.sz6[b] == sp) act.emplace_back(a, b);
            int na = static_cast<int>(act.size()), ne = static_cast<int>(sub6.st_by_sz[-sp + 4].size());
            if (na == 0 || ne == 0) continue;
            EdgeMap6::Slice sl; sl.sp = sp; sl.na = na; sl.ne = ne;
            sl.pair_codes.resize(na); for (int a = 0; a < na; ++a) sl.pair_codes[a] = act[a].first * ds + act[a].second;
            sl.tab.resize(na * ne);
            for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b) {
                int code = sub6.st_by_sz[-sp + 4][b];
                int be[4]; be[3]=code%ds; code/=ds; be[2]=code%ds; code/=ds; be[1]=code%ds; code/=ds; be[0]=code;
                std::array<int, 6> cfg{}; cfg[u] = act[a].first; cfg[v] = act[a].second;
                for (int k = 0; k < 4; ++k) cfg[ep_pos[k]] = be[k];
                sl.tab[a * ne + b] = sp6[6].code_to_idx[sp6[6].encode(cfg)];
            }
            emaps6[e].slices.push_back(std::move(sl));
        }
    }

    // L4_2D k=1: two patterns: pos_out = 0 (corner, 5 active sites {1,2,3,4,5}, W4 on {1,2,4,5} -> local {0,1,3,4})
    //                        and pos_out = 1 (middle, 5 active sites {0,2,3,4,5}, no W4)
    // Precompute maps for sub6^5 (dim5 = 2,586)
    struct L4K1Maps {
        int out_site;
        std::array<int, 5> act_sites{};
        bool has_w4 = false;
        std::array<int, 4> w4_local{}; // local indices in 0..4
        std::vector<std::tuple<int, int, int>> int_edges; // (loc_u, loc_v, etype)
        std::vector<std::pair<int, int>> bnd_sites;       // (loc_u, etype)
        PatchMap6 w4_map;
        std::vector<EdgeMap6> edge_maps;
        struct SiteSlice { int sz_val, na, ne; std::vector<int> act_codes, tab; };
        std::vector<std::vector<SiteSlice>> site_maps;
    };
    std::array<L4K1Maps, 2> k1_maps;
    const int k1_out[2] = {0, 1};
    for (int ip = 0; ip < 2; ++ip) {
        auto& km = k1_maps[ip];
        km.out_site = k1_out[ip];
        int loc_of[6]; int cnt = 0;
        for (int s = 0; s < 6; ++s) {
            if (s == km.out_site) loc_of[s] = -1;
            else { loc_of[s] = cnt; km.act_sites[cnt++] = s; }
        }
        if (km.out_site == 0) {
            km.has_w4 = true;
            km.w4_local = {loc_of[1], loc_of[2], loc_of[4], loc_of[5]};
            int env_loc = loc_of[3];
            for (int M = -1; M <= 1; ++M) {
                std::vector<int> env;
                for (int e0 = 0; e0 < ds; ++e0) if (sub6.sz6[e0] == -M) env.push_back(e0);
                int na = static_cast<int>(sub6.st_by_sz[M + 4].size()), ne = static_cast<int>(env.size());
                if (na == 0 || ne == 0) continue;
                PatchMap6::Slice sl; sl.M = M; sl.na = na; sl.ne = ne; sl.tab.resize(na * ne);
                for (int a = 0; a < na; ++a) {
                    int code = sub6.st_by_sz[M + 4][a];
                    int ba[4]; ba[3]=code%ds; code/=ds; ba[2]=code%ds; code/=ds; ba[1]=code%ds; code/=ds; ba[0]=code;
                    for (int e = 0; e < ne; ++e) {
                        std::array<int, 6> cfg{};
                        for (int k = 0; k < 4; ++k) cfg[km.w4_local[k]] = ba[k];
                        cfg[env_loc] = env[e];
                        sl.tab[a * ne + e] = sp6[5].code_to_idx[sp6[5].encode(cfg)];
                    }
                }
                km.w4_map.slices.push_back(std::move(sl));
            }
        }
        for (int e = 0; e < 7; ++e) {
            int u = L4_EU[e], v = L4_EV[e], tp = L4_ET[e];
            if (u != km.out_site && v != km.out_site) km.int_edges.emplace_back(loc_of[u], loc_of[v], tp);
            else if (u == km.out_site) km.bnd_sites.emplace_back(loc_of[v], tp);
            else km.bnd_sites.emplace_back(loc_of[u], tp);
        }
        km.edge_maps.resize(km.int_edges.size());
        for (size_t ie = 0; ie < km.int_edges.size(); ++ie) {
            auto [lu, lv, tp] = km.int_edges[ie];
            std::array<int, 3> ep_pos{}; int ep = 0;
            for (int p = 0; p < 5; ++p) if (p != lu && p != lv) ep_pos[ep++] = p;
            for (int sp = -2; sp <= 2; ++sp) {
                std::vector<std::pair<int, int>> act;
                for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b) if (sub6.sz6[a] + sub6.sz6[b] == sp) act.emplace_back(a, b);
                std::vector<std::array<int, 3>> env;
                for (int c0 = 0; c0 < ds; ++c0) for (int c1 = 0; c1 < ds; ++c1) for (int c2 = 0; c2 < ds; ++c2)
                    if (sub6.sz6[c0] + sub6.sz6[c1] + sub6.sz6[c2] == -sp) env.push_back({c0, c1, c2});
                int na = static_cast<int>(act.size()), ne = static_cast<int>(env.size());
                if (na == 0 || ne == 0) continue;
                EdgeMap6::Slice sl; sl.sp = sp; sl.na = na; sl.ne = ne;
                sl.pair_codes.resize(na); for (int a = 0; a < na; ++a) sl.pair_codes[a] = act[a].first * ds + act[a].second;
                sl.tab.resize(na * ne);
                for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b) {
                    std::array<int, 6> cfg{}; cfg[lu] = act[a].first; cfg[lv] = act[a].second;
                    for (int k = 0; k < 3; ++k) cfg[ep_pos[k]] = env[b][k];
                    sl.tab[a * ne + b] = sp6[5].code_to_idx[sp6[5].encode(cfg)];
                }
                km.edge_maps[ie].slices.push_back(std::move(sl));
            }
        }
        km.site_maps.resize(km.bnd_sites.size());
        for (size_t ib = 0; ib < km.bnd_sites.size(); ++ib) {
            int lu = km.bnd_sites[ib].first;
            std::array<int, 4> ep_pos{}; int ep = 0;
            for (int p = 0; p < 5; ++p) if (p != lu) ep_pos[ep++] = p;
            for (int szv = -1; szv <= 1; ++szv) {
                std::vector<int> act;
                for (int a = 0; a < ds; ++a) if (sub6.sz6[a] == szv) act.push_back(a);
                int na = static_cast<int>(act.size()), ne = static_cast<int>(sub6.st_by_sz[-szv + 4].size());
                if (na == 0 || ne == 0) continue;
                L4K1Maps::SiteSlice sl; sl.sz_val = szv; sl.na = na; sl.ne = ne; sl.act_codes = act;
                sl.tab.resize(na * ne);
                for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b) {
                    int code = sub6.st_by_sz[-szv + 4][b];
                    int be[4]; be[3]=code%ds; code/=ds; be[2]=code%ds; code/=ds; be[1]=code%ds; code/=ds; be[0]=code;
                    std::array<int, 6> cfg{}; cfg[lu] = act[a];
                    for (int k = 0; k < 4; ++k) cfg[ep_pos[k]] = be[k];
                    sl.tab[a * ne + b] = sp6[5].code_to_idx[sp6[5].encode(cfg)];
                }
                km.site_maps[ib].push_back(std::move(sl));
            }
        }
    }

    // Enumerate ALL D_2-inequivalent k = 2, 3, 4, 5, 6 patterns on 2x3 (mask of sites in Q6)
    auto d2_canon = [](int mask) {
        const int perm[4][6] = {{0,1,2,3,4,5}, {2,1,0,5,4,3}, {3,4,5,0,1,2}, {5,4,3,2,1,0}};
        int best = 64;
        for (int p = 0; p < 4; ++p) {
            int m = 0;
            for (int s = 0; s < 6; ++s) if ((mask >> s) & 1) m |= (1 << perm[p][s]);
            best = std::min(best, m);
        }
        return best;
    };
    std::vector<int> kge2_masks;
    {
        std::array<bool, 64> seen{}; seen.fill(false);
        for (int m = 0; m < 64; ++m) {
            int k = __builtin_popcount(m);
            if (k < 2) continue;
            int cm = d2_canon(m);
            if (!seen[cm]) { seen[cm] = true; kge2_masks.push_back(cm); }
        }
    }
    std::cout << "L4_2D D_2-inequivalent k>=2 masks: " << kge2_masks.size() << std::endl;

    std::vector<std::pair<int, int>> pp_sz0;
    for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) if (pb.sz[a] + pb.sz[b] == 0) pp_sz0.emplace_back(a, b);
    int n_pp0 = static_cast<int>(pp_sz0.size());
    std::array<std::vector<int>, 9> pp_slot_of_ab;
    for (int pcA = 0; pcA <= 8; ++pcA) {
        int pcB = 8 - pcA, na = static_cast<int>(pb.st_idx_pc[pcA].size()), nb = static_cast<int>(pb.st_idx_pc[pcB].size());
        pp_slot_of_ab[pcA].resize(na * nb);
        for (int ia = 0; ia < na; ++ia) for (int ib = 0; ib < nb; ++ib)
            for (int k = 0; k < n_pp0; ++k)
                if (pp_sz0[k].first == pb.st_idx_pc[pcA][ia] && pp_sz0[k].second == pb.st_idx_pc[pcB][ib])
                    pp_slot_of_ab[pcA][ia * nb + ib] = k;
    }

    static std::array<std::vector<int>, 9> pop8;
    for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p);

    // Parameter layout: O4_ev, O4_od, W_P, W_B, O4_R, M_PP(d4), M_PQ[3](d2), m_QQ[6], O6, W6, W4_S, U_PP(ds4), U_PQ[3](ds2), u_QQ[6]
    constexpr double W4_SCALE = 3.0, U2_SCALE = 2.0;
    size_t op12_sz = 0; std::array<size_t, 13> op12_off{};
    for (int pc = 0; pc <= 12; ++pc) { op12_off[pc] = op12_sz; size_t dp = pt12.states_by_pc[pc].size(); op12_sz += dp * dp; }
    const size_t off_O4ev = 0, off_O4od = 65536, off_WP = 131072, off_WB = 196608, off_O4R = 262144, off_MPP = 327680;
    const size_t off_MPQ = off_MPP + d4, off_mQQ = off_MPQ + NQ * d2;
    const size_t off_O6 = off_mQQ + 6, off_W6 = off_O6 + op12_sz;
    const size_t off_W4S = off_W6 + op12_sz;
    const size_t off_UPP = off_W4S + sub6.n_w4_params;
    const size_t off_UPQ = off_UPP + ds4;
    const size_t off_uQQ = off_UPQ + NQ * ds2;
    const size_t N_P = off_uQQ + 6;
    auto qq_idx = [](int a, int b) { if (a > b) std::swap(a, b); return a == 0 ? b : (a == 1 ? 2 + b : 5); };

    auto pack = [&](const Mat256& O4ev, const Mat256& O4od, const Mat256& W_P, const Mat256& W_B, const Mat256& O4_R,
                    const std::vector<double>& M_PP, const std::array<std::vector<double>, NQ>& M_PQ,
                    const std::array<double, 6>& m_QQ, const Op12& O6, const Op12& W6,
                    const std::vector<double>& W4_S, const std::vector<double>& U_PP,
                    const std::array<std::vector<double>, NQ>& U_PQ, const std::array<double, 6>& u_QQ) {
        std::vector<double> x(N_P, 0.0);
        for (int i = 0; i < 256; ++i) {
            std::copy(O4ev[i].begin(), O4ev[i].end(), x.begin() + off_O4ev + i * 256);
            std::copy(O4od[i].begin(), O4od[i].end(), x.begin() + off_O4od + i * 256);
            std::copy(W_P[i].begin(), W_P[i].end(), x.begin() + off_WP + i * 256);
            std::copy(W_B[i].begin(), W_B[i].end(), x.begin() + off_WB + i * 256);
            std::copy(O4_R[i].begin(), O4_R[i].end(), x.begin() + off_O4R + i * 256);
        }
        std::copy(M_PP.begin(), M_PP.end(), x.begin() + off_MPP);
        for (int q = 0; q < NQ; ++q) std::copy(M_PQ[q].begin(), M_PQ[q].end(), x.begin() + off_MPQ + q * d2);
        std::copy(m_QQ.begin(), m_QQ.end(), x.begin() + off_mQQ);
        for (int pc = 0; pc <= 12; ++pc) {
            std::copy(O6.blk[pc].begin(), O6.blk[pc].end(), x.begin() + off_O6 + op12_off[pc]);
            std::copy(W6.blk[pc].begin(), W6.blk[pc].end(), x.begin() + off_W6 + op12_off[pc]);
        }
        for (size_t i = 0; i < W4_S.size(); ++i) x[off_W4S + i] = W4_S[i] / W4_SCALE;
        for (size_t i = 0; i < U_PP.size(); ++i) x[off_UPP + i] = U_PP[i] / U2_SCALE;
        for (int q = 0; q < NQ; ++q) for (int i = 0; i < ds2; ++i) x[off_UPQ + q * ds2 + i] = U_PQ[q][i] / U2_SCALE;
        for (int i = 0; i < 6; ++i) x[off_uQQ + i] = u_QQ[i] / U2_SCALE;
        return x;
    };
    auto pack_grad = [&](const Mat256& O4ev, const Mat256& O4od, const Mat256& W_P, const Mat256& W_B, const Mat256& O4_R,
                         const std::vector<double>& M_PP, const std::array<std::vector<double>, NQ>& M_PQ,
                         const std::array<double, 6>& m_QQ, const Op12& O6, const Op12& W6,
                         const std::vector<double>& W4_S, const std::vector<double>& U_PP,
                         const std::array<std::vector<double>, NQ>& U_PQ, const std::array<double, 6>& u_QQ) {
        std::vector<double> g(N_P, 0.0);
        for (int i = 0; i < 256; ++i) {
            std::copy(O4ev[i].begin(), O4ev[i].end(), g.begin() + off_O4ev + i * 256);
            std::copy(O4od[i].begin(), O4od[i].end(), g.begin() + off_O4od + i * 256);
            std::copy(W_P[i].begin(), W_P[i].end(), g.begin() + off_WP + i * 256);
            std::copy(W_B[i].begin(), W_B[i].end(), g.begin() + off_WB + i * 256);
            std::copy(O4_R[i].begin(), O4_R[i].end(), g.begin() + off_O4R + i * 256);
        }
        std::copy(M_PP.begin(), M_PP.end(), g.begin() + off_MPP);
        for (int q = 0; q < NQ; ++q) std::copy(M_PQ[q].begin(), M_PQ[q].end(), g.begin() + off_MPQ + q * d2);
        std::copy(m_QQ.begin(), m_QQ.end(), g.begin() + off_mQQ);
        for (int pc = 0; pc <= 12; ++pc) {
            std::copy(O6.blk[pc].begin(), O6.blk[pc].end(), g.begin() + off_O6 + op12_off[pc]);
            std::copy(W6.blk[pc].begin(), W6.blk[pc].end(), g.begin() + off_W6 + op12_off[pc]);
        }
        for (size_t i = 0; i < W4_S.size(); ++i) g[off_W4S + i] = W4_S[i] * W4_SCALE;
        for (size_t i = 0; i < U_PP.size(); ++i) g[off_UPP + i] = U_PP[i] * U2_SCALE;
        for (int q = 0; q < NQ; ++q) for (int i = 0; i < ds2; ++i) g[off_UPQ + q * ds2 + i] = U_PQ[q][i] * U2_SCALE;
        for (int i = 0; i < 6; ++i) g[off_uQQ + i] = u_QQ[i] * U2_SCALE;
        return g;
    };
    auto unpack = [&](const std::vector<double>& x, Mat256& O4ev, Mat256& O4od, Mat256& W_P, Mat256& W_B, Mat256& O4_R,
                      std::vector<double>& M_PP, std::array<std::vector<double>, NQ>& M_PQ,
                      std::array<double, 6>& m_QQ, Op12& O6, Op12& W6,
                      std::vector<double>& W4_S, std::vector<double>& U_PP,
                      std::array<std::vector<double>, NQ>& U_PQ, std::array<double, 6>& u_QQ) {
        for (int i = 0; i < 256; ++i) {
            std::copy(x.begin() + off_O4ev + i * 256, x.begin() + off_O4ev + (i+1) * 256, O4ev[i].begin());
            std::copy(x.begin() + off_O4od + i * 256, x.begin() + off_O4od + (i+1) * 256, O4od[i].begin());
            std::copy(x.begin() + off_WP + i * 256, x.begin() + off_WP + (i+1) * 256, W_P[i].begin());
            std::copy(x.begin() + off_WB + i * 256, x.begin() + off_WB + (i+1) * 256, W_B[i].begin());
            std::copy(x.begin() + off_O4R + i * 256, x.begin() + off_O4R + (i+1) * 256, O4_R[i].begin());
        }
        M_PP.assign(x.begin() + off_MPP, x.begin() + off_MPP + d4);
        for (int q = 0; q < NQ; ++q) M_PQ[q].assign(x.begin() + off_MPQ + q * d2, x.begin() + off_MPQ + (q+1) * d2);
        std::copy(x.begin() + off_mQQ, x.begin() + off_mQQ + 6, m_QQ.begin());
        for (int pc = 0; pc <= 12; ++pc) {
            size_t sz = O6.blk[pc].size();
            std::copy(x.begin() + off_O6 + op12_off[pc], x.begin() + off_O6 + op12_off[pc] + sz, O6.blk[pc].begin());
            std::copy(x.begin() + off_W6 + op12_off[pc], x.begin() + off_W6 + op12_off[pc] + sz, W6.blk[pc].begin());
        }
        W4_S.resize(sub6.n_w4_params);
        for (size_t i = 0; i < W4_S.size(); ++i) W4_S[i] = W4_SCALE * x[off_W4S + i];
        U_PP.resize(ds4);
        for (int i = 0; i < ds4; ++i) U_PP[i] = U2_SCALE * x[off_UPP + i];
        for (int q = 0; q < NQ; ++q) {
            U_PQ[q].resize(ds2);
            for (int i = 0; i < ds2; ++i) U_PQ[q][i] = U2_SCALE * x[off_UPQ + q * ds2 + i];
        }
        for (int i = 0; i < 6; ++i) u_QQ[i] = U2_SCALE * x[off_uQQ + i];
    };
    auto conj_d = [&](const std::vector<double>& R, const std::vector<double>& M, bool trans_R) {
        std::vector<double> t(d2, 0.0), out(d2, 0.0);
        cblas_dgemm(CblasRowMajor, trans_R ? CblasTrans : CblasNoTrans, CblasNoTrans, d, d, d, 1.0, R.data(), d, M.data(), d, 0.0, t.data(), d);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, trans_R ? CblasNoTrans : CblasTrans, d, d, d, 1.0, t.data(), d, R.data(), d, 0.0, out.data(), d);
        return out;
    };

    // Embed U_2 into (eff_MPP, eff_MPQ, eff_mQQ) for L2_H!
    auto add_U2_to_M = [&](const std::vector<double>& lUPP, const std::array<std::vector<double>, NQ>& lUPQ,
                           const std::array<double, 6>& luQQ,
                           std::vector<double>& eMPP, std::array<std::vector<double>, NQ>& eMPQ,
                           std::array<double, 6>& emQQ) {
        // 1. U_PP on sub6 x sub6
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b) {
            int r23 = Sub6Space4::sub_idx[a] * d + Sub6Space4::sub_idx[b];
            int r6 = a * ds + b;
            for (int c = 0; c < ds; ++c) for (int e = 0; e < ds; ++e) {
                int c23 = Sub6Space4::sub_idx[c] * d + Sub6Space4::sub_idx[e];
                eMPP[r23 * d2 + c23] += lUPP[r6 * ds2 + c * ds + e];
            }
        }
        // 2. U_PQ on sub6 x R_q and R_q x sub6 (note: R180 = +I_6 on sub6!)
        for (int a = 0; a < ds; ++a) for (int c = 0; c < ds; ++c) {
            int a23 = Sub6Space4::sub_idx[a], c23 = Sub6Space4::sub_idx[c];
            for (int b23 = 0; b23 < d; ++b23) if (rdm23_to_sub6[b23] < 0) {
                int qb = pb.spin_q[b23];
                double val = lUPQ[qb][a * ds + c];
                eMPP[(a23 * d + b23) * d2 + (c23 * d + b23)] += val;
                eMPP[(b23 * d + a23) * d2 + (b23 * d + c23)] += val;
            }
        }
        // 3. u_QQ on R_{q1} x R_{q2}
        for (int a23 = 0; a23 < d; ++a23) if (rdm23_to_sub6[a23] < 0) {
            int qa = pb.spin_q[a23];
            for (int b23 = 0; b23 < d; ++b23) if (rdm23_to_sub6[b23] < 0) {
                int qb = pb.spin_q[b23];
                int idx = a23 * d + b23;
                eMPP[idx * d2 + idx] += luQQ[qq_idx(qa, qb)];
            }
        }
        // 4. eMPQ[q]: sub6 gets U_PQ[q], R_{q'} gets u_QQ[q', q]
        for (int q = 0; q < NQ; ++q) {
            for (int a = 0; a < ds; ++a) for (int c = 0; c < ds; ++c)
                eMPQ[q][Sub6Space4::sub_idx[a] * d + Sub6Space4::sub_idx[c]] += lUPQ[q][a * ds + c];
            for (int a23 = 0; a23 < d; ++a23) if (rdm23_to_sub6[a23] < 0)
                eMPQ[q][a23 * d + a23] += luQQ[qq_idx(pb.spin_q[a23], q)];
        }
        // 5. emQQ
        for (int i = 0; i < 6; ++i) emQQ[i] += luQQ[i];
    };

    // Exact adjoint pullback of L2_H raw (GMPP_raw, GMPQ_raw, GmQQ_raw) to U_2!
    auto pullback_M_to_U2 = [&](const std::vector<double>& GMPP_raw,
                                const std::array<std::vector<double>, NQ>& GMPQ_raw,
                                const std::array<double, 6>& GmQQ_raw,
                                std::vector<double>& GUPP,
                                std::array<std::vector<double>, NQ>& GUPQ,
                                std::array<double, 6>& GuQQ) {
        GUPP.assign(ds4, 0.0);
        for (int q = 0; q < NQ; ++q) GUPQ[q].assign(ds2, 0.0);
        GuQQ = GmQQ_raw;
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b) {
            int r23 = Sub6Space4::sub_idx[a] * d + Sub6Space4::sub_idx[b];
            int r6 = a * ds + b;
            for (int c = 0; c < ds; ++c) for (int e = 0; e < ds; ++e) {
                int c23 = Sub6Space4::sub_idx[c] * d + Sub6Space4::sub_idx[e];
                GUPP[r6 * ds2 + c * ds + e] = GMPP_raw[r23 * d2 + c23];
            }
        }
        for (int a = 0; a < ds; ++a) for (int c = 0; c < ds; ++c) {
            int a23 = Sub6Space4::sub_idx[a], c23 = Sub6Space4::sub_idx[c];
            for (int b23 = 0; b23 < d; ++b23) if (rdm23_to_sub6[b23] < 0) {
                int qb = pb.spin_q[b23];
                GUPQ[qb][a * ds + c] += GMPP_raw[(a23 * d + b23) * d2 + (c23 * d + b23)]
                                      + GMPP_raw[(b23 * d + a23) * d2 + (b23 * d + c23)];
            }
            for (int q = 0; q < NQ; ++q) GUPQ[q][a * ds + c] += GMPQ_raw[q][a23 * d + c23];
        }
        for (int a23 = 0; a23 < d; ++a23) if (rdm23_to_sub6[a23] < 0) {
            int qa = pb.spin_q[a23];
            for (int b23 = 0; b23 < d; ++b23) if (rdm23_to_sub6[b23] < 0) {
                int qb = pb.spin_q[b23];
                int idx = a23 * d + b23;
                GuQQ[qq_idx(qa, qb)] += GMPP_raw[idx * d2 + idx];
            }
            for (int q = 0; q < NQ; ++q) GuQQ[qq_idx(qa, q)] += GMPQ_raw[q][a23 * d + a23];
        }
        proj6_2.project_2body(GUPP);
        for (int q = 0; q < NQ; ++q) proj6_2.project_1body(GUPQ[q]);
    };

    auto save_ckpt = [&](const std::string& path, const std::vector<double>& x, double fc_val) {
        std::ofstream fout(path, std::ios::binary);
        uint64_t np = N_P;
        fout.write(reinterpret_cast<const char*>(&g_test), 8);
        fout.write(reinterpret_cast<const char*>(&fc_val), 8);
        fout.write(reinterpret_cast<const char*>(&np), 8);
        fout.write(reinterpret_cast<const char*>(x.data()), N_P * 8);
    };

    O4_ev = proj8.project_c4_traceless(O4_ev); O4_od = proj8.project_c4_traceless(O4_od);
    W_P = proj8.project_c4_sym(W_P); W_B = proj8.project_c2_sym(W_B);
    O4_R = proj8.project_c4_traceless(O4_R);
    proj12.project_su2(O6); proj12.project_su2(W6); sub6.project_w4(W4_S);
    proj6_2.project_2body(U_PP); for (int q = 0; q < NQ; ++q) proj6_2.project_1body(U_PQ[q]);
    std::vector<double> theta_c = pack(O4_ev, O4_od, W_P, W_B, O4_R, M_PP, M_PQ, m_QQ, O6, W6, W4_S, U_PP, U_PQ, u_QQ);

    auto grad_L1_D9 = [&](const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GMPP(d4, 0.0), GW4S(sub6.n_w4_params, 0.0), GUPP(ds4, 0.0), Vbuf, Gtmp;
        std::array<std::vector<double>, NQ> GMPQ, GUPQ;
        for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GUPQ[q].assign(ds2, 0.0); }
        std::array<double, 6> GmQQ{}, GuQQ{}; GmQQ.fill(0.0); GuQQ.fill(0.0);
        for (int q = 0; q < 4; ++q) {
            double s_o6 = rects18[q].sign;
            for (const auto& sl : rects18[q].slices) {
                Vbuf.resize(sl.na * sl.ne); Gtmp.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 1.0, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gtmp.data(), sl.na);
                for (int i = 0; i < sl.na * sl.na; ++i) {
                    G6.blk[sl.pc][i] += s_o6 * Gtmp[i];
                    GW6.blk[sl.pc][i] -= 0.25 * Gtmp[i];
                }
            }
        }
        const int dim1 = static_cast<int>(sp18.states.size());
        int nt = 10; std::vector<Mat256> lev(nt, mat256_zero()), lod(nt, mat256_zero()), lWP(nt, mat256_zero()), lWB(nt, mat256_zero());
        std::vector<std::thread> ts; int ch = (dim1 + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            int lo = t * ch, hi = std::min(dim1, lo + ch); if (lo >= hi) break;
            ts.emplace_back([&, t, lo, hi]() {
                auto& Rev = lev[t]; auto& Rod = lod[t]; auto& RWP = lWP[t]; auto& RWB = lWB[t];
                for (int k = lo; k < hi; ++k) {
                    double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                    uint32_t s = sp18.states[k];
                    for (int q = 0; q < 4; ++q) {
                        int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                        uint32_t base = s & sqs[q].mask_clear;
                        for (int p2 : pop8[pc]) {
                            double val = vk * v[sp18.state_to_idx[base | sqs[q].scatter[p2]]];
                            if (q == 0 || q == 1) { Rev[p][p2] += val; RWP[p][p2] -= 0.125 * val; }
                            else { Rod[p][p2] += val; RWB[p][p2] -= 0.25 * val; }
                        }
                    }
                }
            });
        }
        for (auto& th : ts) th.join();
        for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            G4ev[i][j] += lev[t][i][j]; G4od[i][j] += lod[t][i][j]; GWP[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
        }
        G4ev = proj8.project_c4_traceless(G4ev); G4od = proj8.project_c4_traceless(G4od);
        GWP = proj8.project_c4_sym(GWP); GWB = proj8.project_c2_sym(GWB);
        proj12.project_su2(G6); proj12.project_su2(GW6);
        return pack_grad(G4ev, G4od, GWP, GWB, GO4R, GMPP, GMPQ, GmQQ, G6, GW6, GW4S, GUPP, GUPQ, GuQQ);
    };

    auto grad_L2 = [&](const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GMPP(d4, 0.0), GW4S(sub6.n_w4_params, 0.0), GUPP(ds4, 0.0), Vbuf;
        std::array<std::vector<double>, NQ> GMPQ, GMQP, GUPQ;
        for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GMQP[q].assign(d2, 0.0); GUPQ[q].assign(ds2, 0.0); }
        std::array<double, 6> GmQQ{}, GuQQ{}; GmQQ.fill(0.0); GuQQ.fill(0.0);
        for (int q = 0; q < 2; ++q) for (const auto& sl : rects2_w6[q].slices) {
            Vbuf.resize(sl.na * sl.ne);
            for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 1.0, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, GW6.blk[sl.pc].data(), sl.na);
        }
        const int dim2 = static_cast<int>(sp16.states.size());
        int nt = 8; std::vector<Mat256> lWP(nt, mat256_zero()), lWB(nt, mat256_zero()), lRA(nt, mat256_zero()), lRB(nt, mat256_zero());
        std::vector<std::thread> ts; int ch = (dim2 + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            int lo = t * ch, hi = std::min(dim2, lo + ch); if (lo >= hi) break;
            ts.emplace_back([&, t, lo, hi]() {
                auto& RWP = lWP[t]; auto& RWB = lWB[t]; auto& RRA = lRA[t]; auto& RRB = lRB[t];
                for (int k = lo; k < hi; ++k) {
                    double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                    uint32_t s = sp16.states[k];
                    { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                      for (int p2 : pop8[pc]) { double val = vk * v[sp16.state_to_idx[base | r2x4_A.scatter[p2]]]; RWP[p][p2] += 0.25 * val; RRA[p][p2] += val; } }
                    { int p = r2x4_B.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                      for (int p2 : pop8[pc]) { double val = vk * v[sp16.state_to_idx[base | r2x4_B.scatter[p2]]]; RWP[p][p2] += 0.25 * val; RRB[p][p2] += val; } }
                    { int p = r2x4_mid.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_mid.mask_clear;
                      for (int p2 : pop8[pc]) RWB[p][p2] += vk * v[sp16.state_to_idx[base | r2x4_mid.scatter[p2]]]; }
                }
            });
        }
        for (auto& th : ts) th.join();
        for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            GWP[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j];
            GO4R[i][j] += lRA[t][i][j] + lRB[t][proj8.r180[i]][proj8.r180[j]];
        }
        std::vector<double> v_pp0(n_pp0, 0.0);
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
            std::vector<double> X(nA * nB);
            for (int i = 0; i < nA * nB; ++i) X[i] = v[r2x4_tab[pcA][i]];
            if (dA > 0 && dB > 0) {
                std::vector<double> VX(dA * nB, 0.0), Xpp(dA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, X.data(), nB, 0.0, VX.data(), nB);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nB, 1.0, VX.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, Xpp.data(), dB);
                for (int i = 0; i < dA * dB; ++i) v_pp0[pp_slot_of_ab[pcA][i]] = Xpp[i];
            }
            if (dA > 0) {
                std::vector<double> VX(dA * nB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, X.data(), nB, 0.0, VX.data(), nB);
                for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcB]) {
                    std::vector<double> VXQ(dA * nB, 0.0), Gp(dA * dA, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nB, 1.0, VX.data(), nB, pb.Q_pc[q][pcB].data(), nB, 0.0, VXQ.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dA, nB, -1.0, VXQ.data(), nB, VX.data(), nB, 0.0, Gp.data(), dA);
                    for (int a = 0; a < dA; ++a) for (int b = 0; b < dA; ++b)
                        GMPQ[q][pb.st_idx_pc[pcA][a] * d + pb.st_idx_pc[pcA][b]] += Gp[a * dA + b];
                }
            }
            if (dB > 0) {
                std::vector<double> XV(nA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, X.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, XV.data(), dB);
                for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcA]) {
                    std::vector<double> QXV(nA * dB, 0.0), Gp(dB * dB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, dB, nA, 1.0, pb.Q_pc[q][pcA].data(), nA, XV.data(), dB, 0.0, QXV.data(), dB);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dB, dB, nA, -1.0, QXV.data(), dB, XV.data(), dB, 0.0, Gp.data(), dB);
                    for (int a = 0; a < dB; ++a) for (int b = 0; b < dB; ++b)
                        GMQP[q][pb.st_idx_pc[pcB][a] * d + pb.st_idx_pc[pcB][b]] += Gp[a * dB + b];
                }
            }
            for (int qA = 0; qA < NQ; ++qA) if (pb.Q_nonzero[qA][pcA]) {
                std::vector<double> QX(nA * nB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 1.0, pb.Q_pc[qA][pcA].data(), nA, X.data(), nB, 0.0, QX.data(), nB);
                for (int qB = 0; qB < NQ; ++qB) if (pb.Q_nonzero[qB][pcB]) {
                    std::vector<double> QXQ(nA * nB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nB, 1.0, QX.data(), nB, pb.Q_pc[qB][pcB].data(), nB, 0.0, QXQ.data(), nB);
                    GmQQ[qq_idx(qA, qB)] -= cblas_ddot(nA * nB, QX.data(), 1, QXQ.data(), 1);
                }
            }
        }
        for (int a = 0; a < n_pp0; ++a) for (int b = 0; b < n_pp0; ++b)
            GMPP[(pp_sz0[a].first * d + pp_sz0[a].second) * d2 + (pp_sz0[b].first * d + pp_sz0[b].second)] -= v_pp0[a] * v_pp0[b];
        for (int q = 0; q < NQ; ++q) {
            auto cqp = conj_d(pb.R180, GMQP[q], true);
            for (int i = 0; i < d2; ++i) GMPQ[q][i] += cqp[i];
        }
        // Pull back to U_2 BEFORE projecting GMPP/GMPQ (exact linear adjoint!)
        pullback_M_to_U2(GMPP, GMPQ, GmQQ, GUPP, GUPQ, GuQQ);
        for (int q = 0; q < NQ; ++q) proj1.project(GMPQ[q]);
        GWP = proj8.project_c4_sym(GWP); GWB = proj8.project_c2_sym(GWB); GO4R = proj8.project_c4_traceless(GO4R);
        proj12.project_su2(GW6); proj2.project(GMPP);
        return pack_grad(G4ev, G4od, GWP, GWB, GO4R, GMPP, GMPQ, GmQQ, G6, GW6, GW4S, GUPP, GUPQ, GuQQ);
    };

    auto grad_L3_kQ0 = [&](const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GMH(d4, 0.0), GMV(d4, 0.0), tmpR(d4, 0.0), GW4S(sub6.n_w4_params, 0.0), GUPP(ds4, 0.0), Vbuf, Gblk;
        std::array<std::vector<double>, NQ> GMPQ, GUPQ;
        for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GUPQ[q].assign(ds2, 0.0); }
        std::array<double, 6> GmQQ{}, GuQQ{}; GmQQ.fill(0.0); GuQQ.fill(0.0);
        for (int e = 0; e < 4; ++e) {
            auto& Gdst = (edge_tp[e] == 0) ? GMH : GMV;
            for (int sidx = 0; sidx < 9; ++sidx) {
                int na = emaps4[e].n_act[sidx], ne = emaps4[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps4[e].idx_tab[sidx]; const auto& pc = emaps4[e].pair_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * d2 + pc[b]] += Gblk[a * na + b];
            }
        }
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d2, d2, d2, 1.0, R90_2.data(), d2, GMV.data(), d2, 0.0, tmpR.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, tmpR.data(), d2, R90_2.data(), d2, 1.0, GMH.data(), d2);
        proj2.project(GMH);
        int dm0 = static_cast<int>(sub6_to_dim4.size());
        std::array<std::vector<double>, 9> Gsz;
        Gsz[4].assign(dm0 * dm0, 0.0);
        for (int a = 0; a < dm0; ++a) {
            double va = v[sub6_to_dim4[a]];
            for (int b = 0; b < dm0; ++b) Gsz[4][a * dm0 + b] = -va * v[sub6_to_dim4[b]];
        }
        sub6.pullback_sz(Gsz, GW4S);
        return pack_grad(G4ev, G4od, GWP, GWB, GO4R, GMH, GMPQ, GmQQ, G6, GW6, GW4S, GUPP, GUPQ, GuQQ);
    };

    auto grad_L3_kQ1 = [&](int qs, const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        std::vector<double> GMH(d4, 0.0), GMV(d4, 0.0), tmpR(d4, 0.0), GW4S(sub6.n_w4_params, 0.0), GUPP(ds4, 0.0), Vbuf, Gblk;
        std::array<std::vector<double>, NQ> GMPQ, GUPQ;
        for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GUPQ[q].assign(ds2, 0.0); }
        std::vector<double> GMPQ_V(d2, 0.0);
        std::array<double, 6> GmQQ{}, GuQQ{}; GmQQ.fill(0.0); GuQQ.fill(0.0);
        for (int e = 0; e < 2; ++e) {
            auto& Gdst = (e == 0) ? GMH : GMV;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = emaps3[e].n_act[sidx], ne = emaps3[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps3[e].idx_tab[sidx]; const auto& pc = emaps3[e].pair_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * d2 + pc[b]] += Gblk[a * na + b];
            }
        }
        for (int ip = 0; ip < 2; ++ip) {
            auto& Gdst = (ip == 0) ? GMPQ[qs] : GMPQ_V;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = smaps3[ip].n_act[sidx], ne = smaps3[ip].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = smaps3[ip].idx_tab[sidx]; const auto& ac = smaps3[ip].act_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[ac[a] * d + ac[b]] += Gblk[a * na + b];
            }
        }
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d2, d2, d2, 1.0, R90_2.data(), d2, GMV.data(), d2, 0.0, tmpR.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, tmpR.data(), d2, R90_2.data(), d2, 1.0, GMH.data(), d2);
        auto gv_rot = conj_d(pb.R90, GMPQ_V, true);
        for (int i = 0; i < d2; ++i) GMPQ[qs][i] += gv_rot[i];
        proj2.project(GMH); proj1.project(GMPQ[qs]);
        return pack_grad(G4ev, G4od, GWP, GWB, GO4R, GMH, GMPQ, GmQQ, G6, GW6, GW4S, GUPP, GUPQ, GuQQ);
    };

    auto grad_L4_k0 = [&](const std::vector<double>& v) {
        std::array<std::vector<double>, 9> Gsz;
        for (int M = -2; M <= 2; ++M) {
            int dm = static_cast<int>(sub6.st_by_sz[M + 4].size());
            Gsz[M + 4].assign(dm * dm, 0.0);
        }
        std::vector<double> Vbuf, Gblk;
        for (int side = 0; side < 2; ++side) {
            for (const auto& sl : pmaps6[side].slices) {
                Vbuf.resize(sl.na * sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 0.25,
                            Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, Gsz[sl.M + 4].data(), sl.na);
            }
        }
        std::vector<double> GW4S; sub6.pullback_sz(Gsz, GW4S);
        std::vector<double> GUH(ds4, 0.0), GUV(ds4, 0.0);
        for (int e = 0; e < 7; ++e) {
            auto& Gdst = (L4_ET[e] == 0) ? GUH : GUV;
            for (const auto& sl : emaps6[e].slices) {
                Vbuf.resize(sl.na * sl.ne); Gblk.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, U2_W,
                            Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gblk.data(), sl.na);
                for (int a = 0; a < sl.na; ++a) for (int b = 0; b < sl.na; ++b)
                    Gdst[sl.pair_codes[a] * ds2 + sl.pair_codes[b]] += Gblk[a * sl.na + b];
            }
        }
        auto GUV_rot = proj6_2.rot90_2body(GUV);
        for (int i = 0; i < ds4; ++i) GUH[i] += GUV_rot[i];
        proj6_2.project_2body(GUH);
        std::vector<double> g(N_P, 0.0);
        for (size_t i = 0; i < GW4S.size(); ++i) g[off_W4S + i] = W4_SCALE * GW4S[i];
        for (int i = 0; i < ds4; ++i) g[off_UPP + i] = U2_SCALE * GUH[i];
        return g;
    };

    auto grad_L4_k1 = [&](int ip, int qs, const std::vector<double>& v) {
        const auto& km = k1_maps[ip];
        std::vector<double> GW4S(sub6.n_w4_params, 0.0), Vbuf, Gblk;
        if (km.has_w4) {
            std::array<std::vector<double>, 9> Gsz;
            for (int M = -1; M <= 1; ++M) {
                int dm = static_cast<int>(sub6.st_by_sz[M + 4].size());
                Gsz[M + 4].assign(dm * dm, 0.0);
            }
            for (const auto& sl : km.w4_map.slices) {
                Vbuf.resize(sl.na * sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 0.25,
                            Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, Gsz[sl.M + 4].data(), sl.na);
            }
            sub6.pullback_sz(Gsz, GW4S);
        }
        std::vector<double> GUH(ds4, 0.0), GUV(ds4, 0.0), GQH(ds2, 0.0), GQV(ds2, 0.0);
        for (size_t ie = 0; ie < km.int_edges.size(); ++ie) {
            int tp = std::get<2>(km.int_edges[ie]);
            auto& Gdst = (tp == 0) ? GUH : GUV;
            for (const auto& sl : km.edge_maps[ie].slices) {
                Vbuf.resize(sl.na * sl.ne); Gblk.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, U2_W,
                            Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gblk.data(), sl.na);
                for (int a = 0; a < sl.na; ++a) for (int b = 0; b < sl.na; ++b)
                    Gdst[sl.pair_codes[a] * ds2 + sl.pair_codes[b]] += Gblk[a * sl.na + b];
            }
        }
        for (size_t ib = 0; ib < km.bnd_sites.size(); ++ib) {
            int tp = km.bnd_sites[ib].second;
            auto& Gdst = (tp == 0) ? GQH : GQV;
            for (const auto& sl : km.site_maps[ib]) {
                Vbuf.resize(sl.na * sl.ne); Gblk.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, U2_W,
                            Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gblk.data(), sl.na);
                for (int a = 0; a < sl.na; ++a) for (int b = 0; b < sl.na; ++b)
                    Gdst[sl.act_codes[a] * ds + sl.act_codes[b]] += Gblk[a * sl.na + b];
            }
        }
        auto GUV_rot = proj6_2.rot90_2body(GUV);
        for (int i = 0; i < ds4; ++i) GUH[i] += GUV_rot[i];
        proj6_2.project_2body(GUH);
        auto GQV_rot = proj6_2.rot90_1body(GQV);
        for (int i = 0; i < ds2; ++i) GQH[i] += GQV_rot[i];
        proj6_2.project_1body(GQH);
        std::vector<double> g(N_P, 0.0);
        for (size_t i = 0; i < GW4S.size(); ++i) g[off_W4S + i] = W4_SCALE * GW4S[i];
        for (int i = 0; i < ds4; ++i) g[off_UPP + i] = U2_SCALE * GUH[i];
        for (int i = 0; i < ds2; ++i) g[off_UPQ + qs * ds2 + i] = U2_SCALE * GQH[i];
        return g;
    };

    struct SmallCut { double eval; std::vector<double> g; };
    auto eval_small_sectors = [&](const std::vector<double>& lMPP, const std::array<std::vector<double>, NQ>& lMPQ,
                                  const std::array<double, 6>& lmQQ, const std::vector<double>& lW4S,
                                  const std::vector<double>& lUPP, const std::array<std::vector<double>, NQ>& lUPQ,
                                  const std::array<double, 6>& luQQ) {
        std::array<std::vector<double>, NQ> MPQ_V, MQP_H, MQP_V;
        for (int q = 0; q < NQ; ++q) {
            MPQ_V[q] = conj_d(pb.R90, lMPQ[q], false);
            MQP_H[q] = conj_d(pb.R180, lMPQ[q], false);
            MQP_V[q] = conj_d(pb.R90, MQP_H[q], false);
        }
        std::vector<SmallCut> worsts; double min_ge2 = 1e30;
        // 1. L3 kQ=2 adjacent
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = s2; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * lmQQ[qq_idx(s2, s3)];
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * lMPP[(a1 * d + b1) * d2 + (a2 * d + b2)];
                    if (b1 == b2) val += 0.5 * MPQ_V[s2][a1 * d + a2];
                    if (a1 == a2) val += 0.5 * MPQ_V[s3][b1 * d + b2];
                    if (r == c) val += shift;
                    H[c * n_pp0 + r] = val;
                }
            }
            std::vector<double> ev(n_pp0); char jz = 'V', ul = 'U'; __LAPACK_int N = n_pp0, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), work.data(), &lw, &info);
            min_ge2 = std::min(min_ge2, ev[0]);
            if (ev[0] < 0.02) {
                std::vector<double> GMH(d4, 0.0);
                std::array<std::vector<double>, NQ> GMPQ, GMV1;
                for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GMV1[q].assign(d2, 0.0); }
                std::array<double, 6> GmQQ{}; GmQQ.fill(0.0);
                const double* v = &H[0];
                for (int r = 0; r < n_pp0; ++r) {
                    int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second; double vr = v[r];
                    for (int c = 0; c < n_pp0; ++c) {
                        int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second; double w = vr * v[c];
                        GMH[(a1 * d + b1) * d2 + (a2 * d + b2)] += 0.5 * w;
                        if (b1 == b2) GMV1[s2][a1 * d + a2] += 0.5 * w;
                        if (a1 == a2) GMV1[s3][b1 * d + b2] += 0.5 * w;
                    }
                }
                GmQQ[qq_idx(s2, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) { GMPQ[q] = conj_d(pb.R90, GMV1[q], true); proj1.project(GMPQ[q]); }
                proj2.project(GMH);
                std::vector<double> g(N_P, 0.0);
                std::copy(GMH.begin(), GMH.end(), g.begin() + off_MPP);
                for (int q = 0; q < NQ; ++q) std::copy(GMPQ[q].begin(), GMPQ[q].end(), g.begin() + off_MPQ + q * d2);
                std::copy(GmQQ.begin(), GmQQ.end(), g.begin() + off_mQQ);
                worsts.push_back({ev[0], std::move(g)});
            }
        }
        // 2. L3 kQ=2 diagonal
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = s1; s2 < NQ; ++s2) {
            std::vector<double> H0(d2), H3(d2);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                H0[c * d + r] = 0.5 * (lMPQ[s1][r * d + c] + MPQ_V[s2][r * d + c]);
                H3[c * d + r] = 0.5 * (MQP_H[s2][r * d + c] + MQP_V[s1][r * d + c]);
            }
            std::vector<double> ev0(d), ev3(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            dsyev_(&jz, &ul, &N, H3.data(), &N, ev3.data(), work.data(), &lw, &info);
            double tot = ev0[0] + ev3[0]; min_ge2 = std::min(min_ge2, tot);
            if (tot < 0.02) {
                std::array<std::vector<double>, NQ> GMPQ, GMV1, GQH, GQV;
                for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GMV1[q].assign(d2, 0.0); GQH[q].assign(d2, 0.0); GQV[q].assign(d2, 0.0); }
                for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                    double w0 = 0.5 * H0[r] * H0[c], w3 = 0.5 * H3[r] * H3[c];
                    GMPQ[s1][r * d + c] += w0; GMV1[s2][r * d + c] += w0;
                    GQH[s2][r * d + c] += w3;  GQV[s1][r * d + c] += w3;
                }
                std::vector<double> g(N_P, 0.0);
                for (int q = 0; q < NQ; ++q) {
                    auto t1 = conj_d(pb.R90, GMV1[q], true);
                    auto t2 = conj_d(pb.R180, GQH[q], true);
                    auto t3 = conj_d(pb.R180, conj_d(pb.R90, GQV[q], true), true);
                    for (int i = 0; i < d2; ++i) GMPQ[q][i] += t1[i] + t2[i] + t3[i];
                    proj1.project(GMPQ[q]);
                    std::copy(GMPQ[q].begin(), GMPQ[q].end(), g.begin() + off_MPQ + q * d2);
                }
                worsts.push_back({tot, std::move(g)});
            }
        }
        // 3. L3 kQ=3
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H0(d2); double shift = 0.5 * (lmQQ[qq_idx(s2, s3)] + lmQQ[qq_idx(s1, s3)]);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c)
                H0[c * d + r] = 0.5 * (lMPQ[s1][r * d + c] + MPQ_V[s2][r * d + c]) + (r == c ? shift : 0.0);
            std::vector<double> ev0(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            min_ge2 = std::min(min_ge2, ev0[0]);
            if (ev0[0] < 0.02) {
                std::array<std::vector<double>, NQ> GMPQ, GMV1;
                for (int q = 0; q < NQ; ++q) { GMPQ[q].assign(d2, 0.0); GMV1[q].assign(d2, 0.0); }
                for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                    double w0 = 0.5 * H0[r] * H0[c]; GMPQ[s1][r * d + c] += w0; GMV1[s2][r * d + c] += w0;
                }
                std::vector<double> g(N_P, 0.0);
                for (int q = 0; q < NQ; ++q) {
                    auto t1 = conj_d(pb.R90, GMV1[q], true);
                    for (int i = 0; i < d2; ++i) GMPQ[q][i] += t1[i];
                    proj1.project(GMPQ[q]);
                    std::copy(GMPQ[q].begin(), GMPQ[q].end(), g.begin() + off_MPQ + q * d2);
                }
                g[off_mQQ + qq_idx(s2, s3)] += 0.5; g[off_mQQ + qq_idx(s1, s3)] += 0.5;
                worsts.push_back({ev0[0], std::move(g)});
            }
        }
        // 4. L3 kQ=4
        for (int s0 = 0; s0 < NQ; ++s0) for (int s1 = 0; s1 < NQ; ++s1)
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            double val = 0.5 * (lmQQ[qq_idx(s0,s1)] + lmQQ[qq_idx(s2,s3)] + lmQQ[qq_idx(s0,s2)] + lmQQ[qq_idx(s1,s3)]);
            min_ge2 = std::min(min_ge2, val);
            if (val < 0.02) {
                std::vector<double> g(N_P, 0.0);
                g[off_mQQ + qq_idx(s0,s1)] += 0.5; g[off_mQQ + qq_idx(s2,s3)] += 0.5;
                g[off_mQQ + qq_idx(s0,s2)] += 0.5; g[off_mQQ + qq_idx(s1,s3)] += 0.5;
                worsts.push_back({val, std::move(g)});
            }
        }
        // 5. L4_2D ALL exact k >= 2 sectors (k = 2..6)!
        auto lUPP_V = proj6_2.rot90_2body(lUPP);
        std::array<std::vector<double>, NQ> lUPQ_V;
        for (int q = 0; q < NQ; ++q) lUPQ_V[q] = proj6_2.rot90_1body(lUPQ[q]);
        auto W4_sz = sub6.expand_sz(lW4S);
        const auto& W4_m0 = W4_sz[4]; // dim = 480

        for (int mask : kge2_masks) {
            int k = __builtin_popcount(mask);
            int n_act = 6 - k;
            std::vector<int> out_sites, act_sites;
            int loc_of[6];
            for (int s = 0; s < 6; ++s) {
                if ((mask >> s) & 1) { loc_of[s] = -1; out_sites.push_back(s); }
                else { loc_of[s] = static_cast<int>(act_sites.size()); act_sites.push_back(s); }
            }
            bool has_w4_left = ((mask & ((1<<0)|(1<<1)|(1<<3)|(1<<4))) == 0);
            bool has_w4_right = ((mask & ((1<<1)|(1<<2)|(1<<4)|(1<<5))) == 0);
            int n_qcomb = 1; for (int i = 0; i < k; ++i) n_qcomb *= NQ;

            // Precompute base H_int (independent of q assignment!) for n_act >= 2
            int dimA = (n_act == 0) ? 1 : sp6[n_act].dim;
            std::vector<double> H_base(dimA * dimA, 0.0);
            if (n_act > 0) {
                const auto& spA = sp6[n_act];
                // W4 on left or right 2x2 (only possible when n_act == 4!)
                if (has_w4_left || has_w4_right) {
                    assert(n_act == 4 && dimA == static_cast<int>(sub6.st_by_sz[4].size()));
                    for (int r = 0; r < dimA; ++r) for (int c = 0; c < dimA; ++c)
                        H_base[c * dimA + r] += 0.25 * W4_m0[r * dimA + c];
                }
                // Internal U_PP edges
                for (int e = 0; e < 7; ++e) {
                    int u = L4_EU[e], v = L4_EV[e], tp = L4_ET[e];
                    if (loc_of[u] < 0 || loc_of[v] < 0) continue;
                    int lu = loc_of[u], lv = loc_of[v];
                    const auto& Uref = (tp == 0) ? lUPP : lUPP_V;
                    for (int r = 0; r < dimA; ++r) {
                        const auto& cr = spA.cfgs[r];
                        int pr = cr[lu] * ds + cr[lv];
                        std::array<int, 6> cc = cr;
                        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b) {
                            if (sub6.sz6[a] + sub6.sz6[b] != sub6.sz6[cr[lu]] + sub6.sz6[cr[lv]]) continue;
                            double val = U2_W * Uref[pr * ds2 + a * ds + b];
                            if (std::abs(val) < 1e-15) continue;
                            cc[lu] = a; cc[lv] = b;
                            int cidx = spA.code_to_idx[spA.encode(cc)];
                            H_base[cidx * dimA + r] += val;
                        }
                    }
                }
            }

            // Loop over q assignments for out_sites
            for (int qc = 0; qc < n_qcomb; ++qc) {
                int q_at[6] = {-1,-1,-1,-1,-1,-1};
                int tmp = qc;
                for (int i = 0; i < k; ++i) { q_at[out_sites[i]] = tmp % NQ; tmp /= NQ; }
                // Skip trivial duplicate permutations for symmetric masks (e.g. k=6: require sorted)
                if (k == 6 && !(q_at[0] <= q_at[1] && q_at[1] <= q_at[2] && q_at[3] <= q_at[4] && q_at[4] <= q_at[5])) continue;

                double shift = 0.0;
                for (int e = 0; e < 7; ++e) {
                    int u = L4_EU[e], v = L4_EV[e];
                    if (loc_of[u] < 0 && loc_of[v] < 0) shift += U2_W * luQQ[qq_idx(q_at[u], q_at[v])];
                }
                if (n_act == 0) {
                    min_ge2 = std::min(min_ge2, shift);
                    if (shift < 0.02) {
                        std::vector<double> g(N_P, 0.0);
                        for (int e = 0; e < 7; ++e) g[off_uQQ + qq_idx(q_at[L4_EU[e]], q_at[L4_EV[e]])] += U2_SCALE * U2_W;
                        worsts.push_back({shift, std::move(g)});
                    }
                    continue;
                }
                std::vector<double> H = H_base;
                for (int r = 0; r < dimA; ++r) H[r * dimA + r] += shift;
                const auto& spA = sp6[n_act];
                for (int e = 0; e < 7; ++e) {
                    int u = L4_EU[e], v = L4_EV[e], tp = L4_ET[e];
                    if ((loc_of[u] < 0) == (loc_of[v] < 0)) continue;
                    int la = (loc_of[u] >= 0) ? loc_of[u] : loc_of[v];
                    int qo = (loc_of[u] < 0) ? q_at[u] : q_at[v];
                    const auto& Uq = (tp == 0) ? lUPQ[qo] : lUPQ_V[qo];
                    for (int r = 0; r < dimA; ++r) {
                        const auto& cr = spA.cfgs[r];
                        int a0 = cr[la];
                        std::array<int, 6> cc = cr;
                        for (int b0 = 0; b0 < ds; ++b0) {
                            if (sub6.sz6[b0] != sub6.sz6[a0]) continue;
                            double val = U2_W * Uq[a0 * ds + b0];
                            if (std::abs(val) < 1e-15) continue;
                            cc[la] = b0;
                            int cidx = spA.code_to_idx[spA.encode(cc)];
                            H[cidx * dimA + r] += val;
                        }
                    }
                }
                std::vector<double> ev(dimA); char jz = 'V', ul = 'U'; __LAPACK_int N = dimA, lw = -1, info = 0; double wk = 0;
                dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), &wk, &lw, &info);
                lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
                dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), work.data(), &lw, &info);
                min_ge2 = std::min(min_ge2, ev[0]);
                if (ev[0] < 0.02) {
                    const double* v = &H[0];
                    std::vector<double> GW4S(sub6.n_w4_params, 0.0), GUH(ds4, 0.0), GUV(ds4, 0.0);
                    std::array<std::vector<double>, NQ> GQH, GQV;
                    for (int q = 0; q < NQ; ++q) { GQH[q].assign(ds2, 0.0); GQV[q].assign(ds2, 0.0); }
                    std::array<double, 6> GuQQ{}; GuQQ.fill(0.0);
                    if (has_w4_left || has_w4_right) {
                        std::array<std::vector<double>, 9> Gsz;
                        Gsz[4].assign(dimA * dimA, 0.0);
                        for (int r = 0; r < dimA; ++r) for (int c = 0; c < dimA; ++c) Gsz[4][r * dimA + c] = 0.25 * v[r] * v[c];
                        sub6.pullback_sz(Gsz, GW4S);
                    }
                    for (int e = 0; e < 7; ++e) {
                        int u = L4_EU[e], v_s = L4_EV[e], tp = L4_ET[e];
                        if (loc_of[u] < 0 && loc_of[v_s] < 0) {
                            GuQQ[qq_idx(q_at[u], q_at[v_s])] += U2_W;
                        } else if (loc_of[u] >= 0 && loc_of[v_s] >= 0) {
                            int lu = loc_of[u], lv = loc_of[v_s];
                            auto& Gdst = (tp == 0) ? GUH : GUV;
                            for (int r = 0; r < dimA; ++r) {
                                double vr = v[r]; if (std::abs(vr) < 1e-14) continue;
                                const auto& cr = spA.cfgs[r]; int pr = cr[lu] * ds + cr[lv];
                                std::array<int, 6> cc = cr;
                                for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b) {
                                    if (sub6.sz6[a] + sub6.sz6[b] != sub6.sz6[cr[lu]] + sub6.sz6[cr[lv]]) continue;
                                    cc[lu] = a; cc[lv] = b;
                                    int cidx = spA.code_to_idx[spA.encode(cc)];
                                    Gdst[pr * ds2 + a * ds + b] += U2_W * vr * v[cidx];
                                }
                            }
                        } else {
                            int la = (loc_of[u] >= 0) ? loc_of[u] : loc_of[v_s];
                            int qo = (loc_of[u] < 0) ? q_at[u] : q_at[v_s];
                            auto& Gdst = (tp == 0) ? GQH[qo] : GQV[qo];
                            for (int r = 0; r < dimA; ++r) {
                                double vr = v[r]; if (std::abs(vr) < 1e-14) continue;
                                const auto& cr = spA.cfgs[r]; int a0 = cr[la];
                                std::array<int, 6> cc = cr;
                                for (int b0 = 0; b0 < ds; ++b0) {
                                    if (sub6.sz6[b0] != sub6.sz6[a0]) continue;
                                    cc[la] = b0;
                                    int cidx = spA.code_to_idx[spA.encode(cc)];
                                    Gdst[a0 * ds + b0] += U2_W * vr * v[cidx];
                                }
                            }
                        }
                    }
                    auto GUV_rot = proj6_2.rot90_2body(GUV);
                    for (int i = 0; i < ds4; ++i) GUH[i] += GUV_rot[i];
                    proj6_2.project_2body(GUH);
                    std::vector<double> g(N_P, 0.0);
                    for (size_t i = 0; i < GW4S.size(); ++i) g[off_W4S + i] = W4_SCALE * GW4S[i];
                    for (int i = 0; i < ds4; ++i) g[off_UPP + i] = U2_SCALE * GUH[i];
                    for (int q = 0; q < NQ; ++q) {
                        auto GQV_rot = proj6_2.rot90_1body(GQV[q]);
                        for (int i = 0; i < ds2; ++i) GQH[q][i] += GQV_rot[i];
                        proj6_2.project_1body(GQH[q]);
                        for (int i = 0; i < ds2; ++i) g[off_UPQ + q * ds2 + i] = U2_SCALE * GQH[q][i];
                    }
                    for (int i = 0; i < 6; ++i) g[off_uQQ + i] = U2_SCALE * GuQQ[i];
                    worsts.push_back({ev[0], std::move(g)});
                }
            }
        }
        std::sort(worsts.begin(), worsts.end(), [](const SmallCut& a, const SmallCut& b) { return a.eval < b.eval; });
        if (worsts.size() > 14) worsts.resize(14);
        return std::make_pair(min_ge2, std::move(worsts));
    };

    // 13 Ritz blocks: 0=D9, 1=L2, 2=L3_Q0, 3..5=L3_Q1(0..2), 6=L4_k0, 7..9=L4_k1_corner(0..2), 10..12=L4_k1_mid(0..2)
    static constexpr int NR = 13;
    struct OracleOut {
        std::array<RitzResult, NR> ritz;
        double min_ge2;
        std::vector<SmallCut> ge2_cuts;
        double f_min() const {
            double m = min_ge2;
            for (int k = 0; k < NR; ++k) m = std::min(m, ritz[k].lam_min);
            return m;
        }
    };

    auto eval_oracle = [&](const std::vector<double>& x, std::array<std::vector<double>, NR>& wv,
                           int max_it, int n_keep, uint64_t seed) {
        Mat256 lO4ev, lO4od, lWP, lWB, lO4R; Op12 lO6, lW6; lO6.init(pt12); lW6.init(pt12);
        std::vector<double> lMPP, lW4S, lUPP;
        std::array<std::vector<double>, NQ> lMPQ, lUPQ;
        std::array<double, 6> lmQQ, luQQ;
        unpack(x, lO4ev, lO4od, lWP, lWB, lO4R, lMPP, lMPQ, lmQQ, lO6, lW6, lW4S, lUPP, lUPQ, luQQ);
        auto W4_sz = sub6.expand_sz(lW4S);
        auto lUPP_V = proj6_2.rot90_2body(lUPP);
        std::array<std::vector<double>, NQ> lUPQ_V;
        for (int q = 0; q < NQ; ++q) lUPQ_V[q] = proj6_2.rot90_1body(lUPQ[q]);

        // Effective M = M_2D + U_2 for L2_H!
        std::vector<double> eMPP = lMPP;
        std::array<std::vector<double>, NQ> eMPQ = lMPQ;
        std::array<double, 6> emQQ = lmQQ;
        add_U2_to_M(lUPP, lUPQ, luQQ, eMPP, eMPQ, emQQ);

        // L1: Diamond9
        Mat256 M_sq[4];
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            double base = H_pt_sq[i][j] + g_test * H_tri_sq[i][j];
            M_sq[0][i][j] = M_sq[1][i][j] = base + lO4ev[i][j] - 0.125 * lWP[i][j];
            M_sq[2][i][j] = M_sq[3][i][j] = base + lO4od[i][j] - 0.25 * lWB[i][j];
        }
        SparseMat256 sm_sq[4]; for (int q = 0; q < 4; ++q) sm_sq[q] = SparseMat256::from_dense(M_sq[q]);
        Op12 R1_0 = lO6, R1_2 = lO6;
        for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < lO6.blk[pc].size(); ++i) {
            R1_0.blk[pc][i] = +lO6.blk[pc][i] - 0.25 * lW6.blk[pc][i];
            R1_2.blk[pc][i] = -lO6.blk[pc][i] - 0.25 * lW6.blk[pc][i];
        }
        auto mv1 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            const int dim = static_cast<int>(sp18.states.size()); vy.assign(dim, 0.0);
            int nt = 10; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, lo, hi]() {
                    for (int k = lo; k < hi; ++k) {
                        uint32_t s = sp18.states[k]; double acc = 0.0;
                        for (int q = 0; q < 4; ++q) {
                            int p = sqs[q].extract(s); uint32_t base = s & sqs[q].mask_clear;
                            for (const auto& [col, val] : sm_sq[q].rows[p])
                                acc += val * vx[sp18.state_to_idx[base | sqs[q].scatter[col]]];
                        }
                        vy[k] = acc;
                    }
                });
            }
            for (auto& th : ts) th.join();
            std::vector<double> Xbuf, Ybuf;
            for (int r = 0; r < 4; ++r) {
                const Op12& op = (r < 2) ? R1_0 : R1_2;
                for (const auto& sl : rects18[r].slices) {
                    Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0,
                                op.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                }
            }
        };

        // L2: Rect2x4 (using eMPP, eMPQ, emQQ!)
        Mat256 M_rA = mat256_zero(), M_rB = mat256_zero();
        Mat256 lO4R_180 = proj8.apply_r180(lO4R);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            M_rA[i][j] = 0.25 * lWP[i][j] + lO4R[i][j];
            M_rB[i][j] = 0.25 * lWP[i][j] + lO4R_180[i][j];
        }
        SparseMat256 sm_rA = SparseMat256::from_dense(M_rA), sm_rB = SparseMat256::from_dense(M_rB), sm_WB = SparseMat256::from_dense(lWB);
        std::vector<double> M_PP0(n_pp0 * n_pp0, 0.0);
        for (int r = 0; r < n_pp0; ++r) for (int c = 0; c < n_pp0; ++c)
            M_PP0[r * n_pp0 + c] = eMPP[(pp_sz0[r].first * d + pp_sz0[r].second) * d2 + (pp_sz0[c].first * d + pp_sz0[c].second)];
        std::array<std::vector<double>, NQ> eMQP;
        for (int q = 0; q < NQ; ++q) eMQP[q] = conj_d(pb.R180, eMPQ[q], false);
        std::array<std::array<std::vector<double>, 9>, NQ> MPQ_pc, MQP_pc;
        for (int q = 0; q < NQ; ++q) for (int pc = 0; pc <= 8; ++pc) {
            int na = static_cast<int>(pb.st_idx_pc[pc].size());
            MPQ_pc[q][pc].assign(na * na, 0.0); MQP_pc[q][pc].assign(na * na, 0.0);
            for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) {
                MPQ_pc[q][pc][r * na + c] = eMPQ[q][pb.st_idx_pc[pc][r] * d + pb.st_idx_pc[pc][c]];
                MQP_pc[q][pc][r * na + c] = eMQP[q][pb.st_idx_pc[pc][r] * d + pb.st_idx_pc[pc][c]];
            }
        }
        auto mv2 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            const int dim = static_cast<int>(sp16.states.size()); vy.assign(dim, 0.0);
            int nt = 8; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, lo, hi]() {
                    for (int k = lo; k < hi; ++k) {
                        uint32_t s = sp16.states[k]; double acc = 0.0;
                        { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                          for (const auto& [col, val] : sm_rA.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                        { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                          for (const auto& [col, val] : sm_rB.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                        { int p = r2x4_mid.extract(s); uint32_t base = s & r2x4_mid.mask_clear;
                          for (const auto& [col, val] : sm_WB.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_mid.scatter[col]]]; }
                        vy[k] = acc;
                    }
                });
            }
            for (auto& th : ts) th.join();
            std::vector<double> Xbuf, Ybuf;
            for (int r = 0; r < 2; ++r) for (const auto& sl : rects2_w6[r].slices) {
                Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, lW6.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
            }
            std::vector<double> x_pp0(n_pp0, 0.0), y_pp0(n_pp0, 0.0);
            std::array<std::vector<double>, 9> Xblk, VX_arr, XV_arr;
            for (int pcA = 0; pcA <= 8; ++pcA) {
                int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
                int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
                Xblk[pcA].resize(nA * nB);
                for (int i = 0; i < nA * nB; ++i) Xblk[pcA][i] = vx[r2x4_tab[pcA][i]];
                if (dA > 0) { VX_arr[pcA].assign(dA * nB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, pb.V_pc[pcA].data(), nA, Xblk[pcA].data(), nB, 0.0, VX_arr[pcA].data(), nB); }
                if (dB > 0) { XV_arr[pcA].assign(nA * dB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, Xblk[pcA].data(), nB, pb.V_pc[pcB].data(), nB, 0.0, XV_arr[pcA].data(), dB); }
                if (dA > 0 && dB > 0) {
                    std::vector<double> Xpp(dA * dB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nB, 1.0, VX_arr[pcA].data(), nB, pb.V_pc[pcB].data(), nB, 0.0, Xpp.data(), dB);
                    for (int i = 0; i < dA * dB; ++i) x_pp0[pp_slot_of_ab[pcA][i]] = Xpp[i];
                }
            }
            cblas_dgemv(CblasRowMajor, CblasNoTrans, n_pp0, n_pp0, 1.0, M_PP0.data(), n_pp0, x_pp0.data(), 1, 0.0, y_pp0.data(), 1);
            for (int pcA = 0; pcA <= 8; ++pcA) {
                int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
                int dA = static_cast<int>(pb.st_idx_pc[pcA].size()), dB = static_cast<int>(pb.st_idx_pc[pcB].size());
                std::vector<double> Yblk(nA * nB, 0.0);
                if (dA > 0 && dB > 0) {
                    std::vector<double> Ypp(dA * dB), t(dA * nB, 0.0);
                    for (int i = 0; i < dA * dB; ++i) Ypp[i] = y_pp0[pp_slot_of_ab[pcA][i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, 1.0, Ypp.data(), dB, pb.V_pc[pcB].data(), nB, 0.0, t.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, 1.0, pb.V_pc[pcA].data(), nA, t.data(), nB, 1.0, Yblk.data(), nB);
                }
                if (dA > 0) {
                    std::vector<double> Ypq(dA * nB, 0.0);
                    for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcB]) {
                        std::vector<double> t(dA * nB, 0.0);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dA, 1.0, MPQ_pc[q][pcA].data(), dA, VX_arr[pcA].data(), nB, 0.0, t.data(), nB);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nB, 1.0, t.data(), nB, pb.Q_pc[q][pcB].data(), nB, 1.0, Ypq.data(), nB);
                    }
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, 1.0, pb.V_pc[pcA].data(), nA, Ypq.data(), nB, 1.0, Yblk.data(), nB);
                }
                if (dB > 0) {
                    std::vector<double> Yqp(nA * dB, 0.0);
                    for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcA]) {
                        std::vector<double> t(nA * dB, 0.0);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, dB, 1.0, XV_arr[pcA].data(), dB, MQP_pc[q][pcB].data(), dB, 0.0, t.data(), dB);
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, dB, nA, 1.0, pb.Q_pc[q][pcA].data(), nA, t.data(), dB, 1.0, Yqp.data(), dB);
                    }
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, dB, 1.0, Yqp.data(), dB, pb.V_pc[pcB].data(), nB, 1.0, Yblk.data(), nB);
                }
                for (int qA = 0; qA < NQ; ++qA) if (pb.Q_nonzero[qA][pcA]) {
                    bool any_qB = false;
                    for (int qB = 0; qB < NQ; ++qB) if (pb.Q_nonzero[qB][pcB] && std::abs(emQQ[qq_idx(qA, qB)]) > 1e-14) any_qB = true;
                    if (!any_qB) continue;
                    std::vector<double> QX(nA * nB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 1.0, pb.Q_pc[qA][pcA].data(), nA, Xblk[pcA].data(), nB, 0.0, QX.data(), nB);
                    for (int qB = 0; qB < NQ; ++qB) if (pb.Q_nonzero[qB][pcB]) {
                        double c = emQQ[qq_idx(qA, qB)];
                        if (std::abs(c) > 1e-14)
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nB, c, QX.data(), nB, pb.Q_pc[qB][pcB].data(), nB, 1.0, Yblk.data(), nB);
                    }
                }
                for (int i = 0; i < nA * nB; ++i) vy[r2x4_tab[pcA][i]] -= Yblk[i];
            }
        };

        // L3 k_Q=0 & k_Q=1
        std::vector<double> tmpR(d4, 0.0), M_PP_V(d4, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, R90_2.data(), d2, lMPP.data(), d2, 0.0, tmpR.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d2, d2, d2, 1.0, tmpR.data(), d2, R90_2.data(), d2, 0.0, M_PP_V.data(), d2);
        std::array<std::array<std::vector<double>, 9>, 4> M4_blk;
        for (int e = 0; e < 4; ++e) {
            const auto& Mref = (edge_tp[e] == 0) ? lMPP : M_PP_V;
            for (int sidx = 0; sidx < 9; ++sidx) {
                int na = emaps4[e].n_act[sidx]; M4_blk[e][sidx].resize(na * na);
                const auto& pc = emaps4[e].pair_codes[sidx];
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) M4_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * d2 + pc[c]];
            }
        }
        auto mv3_kQ0 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            std::array<std::vector<double>, 4> y_e; std::vector<std::thread> ts;
            for (int e = 0; e < 4; ++e) {
                y_e[e].assign(dim4, 0.0);
                ts.emplace_back([&, e]() {
                    std::vector<double> Xbuf, Ybuf;
                    for (int sidx = 0; sidx < 9; ++sidx) {
                        int na = emaps4[e].n_act[sidx], ne = emaps4[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                        const auto& tab = emaps4[e].idx_tab[sidx]; Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                        for (int i = 0; i < na * ne; ++i) Xbuf[i] = vx[tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, M4_blk[e][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                        for (int i = 0; i < na * ne; ++i) y_e[e][tab[i]] += Ybuf[i];
                    }
                });
            }
            for (auto& th : ts) th.join();
            vy = std::move(y_e[0]);
            for (int e = 1; e < 4; ++e) cblas_daxpy(dim4, 1.0, y_e[e].data(), 1, vy.data(), 1);
            int dm0 = static_cast<int>(sub6_to_dim4.size());
            std::vector<double> xs(dm0), ys(dm0, 0.0);
            for (int i = 0; i < dm0; ++i) xs[i] = vx[sub6_to_dim4[i]];
            cblas_dgemv(CblasRowMajor, CblasNoTrans, dm0, dm0, -1.0, W4_sz[4].data(), dm0, xs.data(), 1, 0.0, ys.data(), 1);
            for (int i = 0; i < dm0; ++i) vy[sub6_to_dim4[i]] += ys[i];
        };

        std::array<std::array<std::vector<double>, 5>, 2> M3_blk;
        for (int e = 0; e < 2; ++e) {
            const auto& Mref = (e == 0) ? lMPP : M_PP_V;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = emaps3[e].n_act[sidx]; M3_blk[e][sidx].resize(na * na);
                const auto& pc = emaps3[e].pair_codes[sidx];
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) M3_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * d2 + pc[c]];
            }
        }
        std::array<std::vector<double>, NQ> MPQ_V;
        for (int q = 0; q < NQ; ++q) MPQ_V[q] = conj_d(pb.R90, lMPQ[q], false);
        auto make_mv3_kQ1 = [&](int qs) {
            std::array<std::array<std::vector<double>, 5>, 2> S3_blk;
            for (int ip = 0; ip < 2; ++ip) {
                const auto& Sref = (ip == 0) ? lMPQ[qs] : MPQ_V[qs];
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = smaps3[ip].n_act[sidx]; S3_blk[ip][sidx].resize(na * na);
                    const auto& ac = smaps3[ip].act_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) S3_blk[ip][sidx][r * na + c] = 0.5 * Sref[ac[r] * d + ac[c]];
                }
            }
            return [&, S3_blk](const std::vector<double>& vx, std::vector<double>& vy) {
                vy.assign(dim3, 0.0); std::vector<double> Xbuf, Ybuf;
                for (int e = 0; e < 2; ++e) for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps3[e].n_act[sidx], ne = emaps3[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                    const auto& tab = emaps3[e].idx_tab[sidx]; Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                    for (int i = 0; i < na * ne; ++i) Xbuf[i] = vx[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, M3_blk[e][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                    for (int i = 0; i < na * ne; ++i) vy[tab[i]] += Ybuf[i];
                }
                for (int ip = 0; ip < 2; ++ip) for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = smaps3[ip].n_act[sidx], ne = smaps3[ip].n_env[sidx]; if (na == 0 || ne == 0) continue;
                    const auto& tab = smaps3[ip].idx_tab[sidx]; Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                    for (int i = 0; i < na * ne; ++i) Xbuf[i] = vx[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, S3_blk[ip][sidx].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                    for (int i = 0; i < na * ne; ++i) vy[tab[i]] += Ybuf[i];
                }
            };
        };

        // L4_2D k=0 (sub6^6)
        std::array<std::vector<std::vector<double>>, 7> U6_blk;
        for (int e = 0; e < 7; ++e) {
            const auto& Uref = (L4_ET[e] == 0) ? lUPP : lUPP_V;
            U6_blk[e].resize(emaps6[e].slices.size());
            for (size_t s = 0; s < emaps6[e].slices.size(); ++s) {
                int na = emaps6[e].slices[s].na;
                U6_blk[e][s].resize(na * na);
                const auto& pc = emaps6[e].slices[s].pair_codes;
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) U6_blk[e][s][r * na + c] = U2_W * Uref[pc[r] * ds2 + pc[c]];
            }
        }
        auto mv4_k0 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            vy.assign(dim6, 0.0); std::vector<double> Xbuf, Ybuf;
            for (int side = 0; side < 2; ++side) {
                for (const auto& sl : pmaps6[side].slices) {
                    Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 0.25,
                                W4_sz[sl.M + 4].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                }
            }
            for (int e = 0; e < 7; ++e) {
                for (size_t s = 0; s < emaps6[e].slices.size(); ++s) {
                    const auto& sl = emaps6[e].slices[s];
                    Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0,
                                U6_blk[e][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                }
            }
        };

        // L4_2D k=1 (sub6^5)
        auto make_mv4_k1 = [&](int ip, int qs) {
            const auto& km = k1_maps[ip];
            std::vector<std::vector<std::vector<double>>> U5_blk(km.int_edges.size());
            for (size_t ie = 0; ie < km.int_edges.size(); ++ie) {
                int tp = std::get<2>(km.int_edges[ie]);
                const auto& Uref = (tp == 0) ? lUPP : lUPP_V;
                U5_blk[ie].resize(km.edge_maps[ie].slices.size());
                for (size_t s = 0; s < km.edge_maps[ie].slices.size(); ++s) {
                    int na = km.edge_maps[ie].slices[s].na;
                    U5_blk[ie][s].resize(na * na);
                    const auto& pc = km.edge_maps[ie].slices[s].pair_codes;
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) U5_blk[ie][s][r * na + c] = U2_W * Uref[pc[r] * ds2 + pc[c]];
                }
            }
            std::vector<std::vector<std::vector<double>>> S5_blk(km.bnd_sites.size());
            for (size_t ib = 0; ib < km.bnd_sites.size(); ++ib) {
                int tp = km.bnd_sites[ib].second;
                const auto& Sref = (tp == 0) ? lUPQ[qs] : lUPQ_V[qs];
                S5_blk[ib].resize(km.site_maps[ib].size());
                for (size_t s = 0; s < km.site_maps[ib].size(); ++s) {
                    int na = km.site_maps[ib][s].na;
                    S5_blk[ib][s].resize(na * na);
                    const auto& ac = km.site_maps[ib][s].act_codes;
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) S5_blk[ib][s][r * na + c] = U2_W * Sref[ac[r] * ds + ac[c]];
                }
            }
            return [&, ip, U5_blk, S5_blk](const std::vector<double>& vx, std::vector<double>& vy) {
                const auto& km2 = k1_maps[ip];
                vy.assign(dim5, 0.0); std::vector<double> Xbuf, Ybuf;
                if (km2.has_w4) {
                    for (const auto& sl : km2.w4_map.slices) {
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 0.25,
                                    W4_sz[sl.M + 4].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                    }
                }
                for (size_t ie = 0; ie < km2.int_edges.size(); ++ie) {
                    for (size_t s = 0; s < km2.edge_maps[ie].slices.size(); ++s) {
                        const auto& sl = km2.edge_maps[ie].slices[s];
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0,
                                    U5_blk[ie][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                    }
                }
                for (size_t ib = 0; ib < km2.bnd_sites.size(); ++ib) {
                    for (size_t s = 0; s < km2.site_maps[ib].size(); ++s) {
                        const auto& sl = km2.site_maps[ib][s];
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0,
                                    S5_blk[ib][s].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                    }
                }
            };
        };

        OracleOut out;
        out.ritz[0] = lanczos_vec(static_cast<int>(sp18.states.size()), &sp18.phi_d, -1, mv1, max_it, n_keep, wv[0].empty() ? nullptr : &wv[0], seed + 1);
        out.ritz[1] = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv2, max_it, n_keep, wv[1].empty() ? nullptr : &wv[1], seed + 2);
        std::vector<std::thread> par;
        par.emplace_back([&]() {
            out.ritz[2] = lanczos_vec(dim4, nullptr, zero4, mv3_kQ0, max_it, n_keep, wv[2].empty() ? nullptr : &wv[2], seed + 3);
        });
        for (int q = 0; q < NQ; ++q) {
            par.emplace_back([&, q]() {
                auto mvq = make_mv3_kQ1(q);
                out.ritz[3 + q] = lanczos_vec(dim3, nullptr, -1, mvq, std::min(max_it, 55), 2, wv[3 + q].empty() ? nullptr : &wv[3 + q], seed + 4 + q);
            });
        }
        par.emplace_back([&]() {
            out.ritz[6] = lanczos_vec(dim6, nullptr, zero6, mv4_k0, max_it, n_keep, wv[6].empty() ? nullptr : &wv[6], seed + 7);
        });
        for (int ip = 0; ip < 2; ++ip) {
            for (int q = 0; q < NQ; ++q) {
                int slot = 7 + ip * 3 + q;
                par.emplace_back([&, ip, q, slot]() {
                    auto mvk = make_mv4_k1(ip, q);
                    out.ritz[slot] = lanczos_vec(dim5, nullptr, -1, mvk, std::min(max_it, 50), 2, wv[slot].empty() ? nullptr : &wv[slot], seed + 10 + slot);
                });
            }
        }
        {
            auto [mge2, cuts] = eval_small_sectors(lMPP, lMPQ, lmQQ, lW4S, lUPP, lUPQ, luQQ);
            out.min_ge2 = mge2; out.ge2_cuts = std::move(cuts);
        }
        for (auto& th : par) th.join();
        return out;
    };

    std::cout << "\n=== PHASE 48: 2D UNSTRANGLED L4_2D (U_2 edge mediator + W4_PPPP, NO wv/wq, g=" << g_test << ", N_P=" << N_P << ") ===" << std::endl;
    std::array<std::vector<double>, NR> wv;
    auto res0 = eval_oracle(theta_c, wv, 70, 4, 31415926535ULL);
    for (int k = 0; k < NR; ++k) wv[k] = res0.ritz[k].vecs[0];
    double f_c = res0.f_min();
    double best_fc = f_c;
    double l4k1_min0 = 1e30; for (int k = 7; k < 13; ++k) l4k1_min0 = std::min(l4k1_min0, res0.ritz[k].lam_min);
    std::cout << "  init: D9=" << std::scientific << std::setprecision(3) << res0.ritz[0].lam_min
              << " L2=" << res0.ritz[1].lam_min << " Q0=" << res0.ritz[2].lam_min
              << " Q1=" << std::min({res0.ritz[3].lam_min, res0.ritz[4].lam_min, res0.ritz[5].lam_min})
              << " L4_0=" << res0.ritz[6].lam_min << " L4_1=" << l4k1_min0 << " sm=" << res0.min_ge2
              << " f_c=" << f_c << std::endl;

    std::vector<Cut> bundle;
    auto add_cuts_from = [&](const std::vector<double>& x_eval, const OracleOut& res, double ref_min) {
        for (int k = 0; k < NR; ++k) {
            for (size_t r = 0; r < res.ritz[k].evals.size(); ++r) {
                if (r == 0 || res.ritz[k].evals[r] < ref_min + 0.015) {
                    if (r > 0 && bundle.size() > 96) continue;
                    Cut ct;
                    if (k == 0) ct.g = grad_L1_D9(res.ritz[k].vecs[r]);
                    else if (k == 1) ct.g = grad_L2(res.ritz[k].vecs[r]);
                    else if (k == 2) ct.g = grad_L3_kQ0(res.ritz[k].vecs[r]);
                    else if (k < 6) ct.g = grad_L3_kQ1(k - 3, res.ritz[k].vecs[r]);
                    else if (k == 6) ct.g = grad_L4_k0(res.ritz[k].vecs[r]);
                    else ct.g = grad_L4_k1((k - 7) / 3, (k - 7) % 3, res.ritz[k].vecs[r]);
                    double gx = cblas_ddot(static_cast<int>(N_P), ct.g.data(), 1, x_eval.data(), 1);
                    ct.c = res.ritz[k].evals[r] - gx;
                    bundle.push_back(std::move(ct));
                }
            }
        }
        for (const auto& sc : res.ge2_cuts) {
            if (sc.eval < ref_min + 0.015) {
                Cut ct; ct.g = sc.g;
                double gx = cblas_ddot(static_cast<int>(N_P), ct.g.data(), 1, x_eval.data(), 1);
                ct.c = sc.eval - gx;
                bundle.push_back(std::move(ct));
            }
        }
    };
    add_cuts_from(theta_c, res0, f_c);

    double mu = 8.0;
    int consec_null = 0;
    std::vector<double> Q_cache;
    int Q_cached_B = 0;
    for (int it = 1; it <= max_iters; ++it) {
        int B = static_cast<int>(bundle.size());
        std::vector<double> val_at_c(B, 0.0);
        {
            int nt = std::min(10, B);
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&, t, nt]() {
                    for (int i = t; i < B; i += nt)
                        val_at_c[i] = bundle[i].c + cblas_ddot(static_cast<int>(N_P), bundle[i].g.data(), 1, theta_c.data(), 1);
                });
            }
            for (auto& th : ts) th.join();
        }
        for (int i = 0; i < B; ++i) {
            if (val_at_c[i] < f_c - 1e-12) { f_c = val_at_c[i]; mu = std::min(mu, 15.0); consec_null = 0; }
        }
        std::vector<double> Q(B * B, 0.0), e(B, 0.0);
        for (int i = 0; i < B; ++i) e[i] = std::max(0.0, val_at_c[i] - f_c);
        for (int i = 0; i < Q_cached_B; ++i)
            for (int j = 0; j < Q_cached_B; ++j)
                Q[i * B + j] = Q_cache[i * Q_cached_B + j];
        if (B > Q_cached_B) {
            std::vector<std::pair<int, int>> pairs;
            pairs.reserve(static_cast<size_t>(B - Q_cached_B) * B);
            for (int j = Q_cached_B; j < B; ++j)
                for (int i = 0; i <= j; ++i)
                    pairs.emplace_back(i, j);
            int nt = std::min(10, static_cast<int>(pairs.size()));
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                ts.emplace_back([&, t, nt]() {
                    for (size_t k = t; k < pairs.size(); k += nt) {
                        int i = pairs[k].first, j = pairs[k].second;
                        double qij = cblas_ddot(static_cast<int>(N_P), bundle[i].g.data(), 1, bundle[j].g.data(), 1);
                        Q[i * B + j] = Q[j * B + i] = qij;
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
        Q_cache = Q;
        Q_cached_B = B;
        auto alpha_qp = solve_simplex_qp(Q, e, mu);

        std::vector<double> g_agg(N_P, 0.0);
        double c_agg = 0.0, e_agg = 0.0;
        for (int i = 0; i < B; ++i) if (alpha_qp[i] > 1e-14) {
            cblas_daxpy(static_cast<int>(N_P), alpha_qp[i], bundle[i].g.data(), 1, g_agg.data(), 1);
            c_agg += alpha_qp[i] * bundle[i].c;
            e_agg += alpha_qp[i] * e[i];
        }
        double q_agg = cblas_ddot(static_cast<int>(N_P), g_agg.data(), 1, g_agg.data(), 1);
        double delta_model = e_agg + q_agg / mu;

        if (delta_model < 2e-6 && mu < 250.0) {
            std::cout << "  [CONVERGED] it=" << it << " f_c=" << std::scientific << f_c << " dm=" << delta_model << std::fixed << std::endl;
            break;
        }

        std::vector<double> theta_cand = theta_c;
        cblas_daxpy(static_cast<int>(N_P), 1.0 / mu, g_agg.data(), 1, theta_cand.data(), 1);
        uint64_t seed_it = 31415926535ULL + 1000003ULL * it;
        auto res = eval_oracle(theta_cand, wv, 70, 4, seed_it);
        double f_new = res.f_min();
        double gain = f_new - f_c;
        bool serious = (gain >= 0.10 * delta_model);

        if (serious) {
            theta_c = std::move(theta_cand);
            f_c = f_new;
            for (int k = 0; k < NR; ++k) wv[k] = res.ritz[k].vecs[0];
            consec_null = 0;
            if (gain > 0.35 * delta_model) mu = std::max(0.5, mu * 0.72);
            if (f_c > best_fc) {
                best_fc = f_c;
                save_ckpt("phase48_2d_u2_best.bin", theta_c, best_fc);
            }
        } else {
            consec_null++;
            if (consec_null >= 3) { mu = std::min(300.0, mu * 1.5); consec_null = 0; }
        }

        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double q1_min = std::min({res.ritz[3].lam_min, res.ritz[4].lam_min, res.ritz[5].lam_min});
        double l4k1_min = 1e30; for (int k = 7; k < 13; ++k) l4k1_min = std::min(l4k1_min, res.ritz[k].lam_min);
        std::cout << "  it " << std::setw(3) << it << (serious ? " [SER]" : " [nul]")
                  << " D9=" << std::scientific << std::setprecision(3) << res.ritz[0].lam_min
                  << " L2=" << res.ritz[1].lam_min << " Q0=" << res.ritz[2].lam_min
                  << " Q1=" << q1_min << " L4_0=" << res.ritz[6].lam_min << " L4_1=" << l4k1_min
                  << " sm=" << res.min_ge2 << " f_c=" << f_c << " dm=" << delta_model
                  << " mu=" << std::fixed << std::setprecision(1) << mu << " (t=" << el << "s)" << std::endl;

        if (it % 10 == 0) {
            Mat256 t_ev, t_od, t_wp, t_wb, t_o4r; Op12 t_o6, t_w6; t_o6.init(pt12); t_w6.init(pt12);
            std::vector<double> t_mpp, t_w4s, t_upp; std::array<std::vector<double>, NQ> t_mpq, t_upq; std::array<double, 6> t_mqq, t_uqq;
            unpack(theta_c, t_ev, t_od, t_wp, t_wb, t_o4r, t_mpp, t_mpq, t_mqq, t_o6, t_w6, t_w4s, t_upp, t_upq, t_uqq);
            double nw4 = std::sqrt(cblas_ddot(static_cast<int>(t_w4s.size()), t_w4s.data(), 1, t_w4s.data(), 1));
            double nupp = std::sqrt(cblas_ddot(ds4, t_upp.data(), 1, t_upp.data(), 1));
            std::cout << "    [norms] ||W4_S||=" << std::fixed << std::setprecision(4) << nw4
                      << " ||U_PP||=" << nupp << " u_QQ[0,3]=" << t_uqq[0] << "," << t_uqq[3] << std::endl;
        }

        if (bundle.size() >= 100) {
            std::vector<int> ord(B); std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int i, int j) {
                bool ai = alpha_qp[i] > 1e-6, aj = alpha_qp[j] > 1e-6;
                if (ai != aj) return ai > aj;
                return e[i] < e[j];
            });
            std::vector<Cut> nb; nb.reserve(60);
            nb.push_back({c_agg, std::move(g_agg)});
            for (int k = 0; k < std::min(B, 52); ++k) nb.push_back(std::move(bundle[ord[k]]));
            bundle = std::move(nb);
            Q_cache.clear();
            Q_cached_B = 0;
        }
        add_cuts_from(serious ? theta_c : theta_cand, res, f_new);

        if (f_c > 5.0e-4) {
            std::cout << "  >>> PHASE 48 CROSSED ZERO AT g=" << g_test << "!! (f_c=" << std::scientific << f_c << ") <<<" << std::endl;
            break;
        }
    }
    std::cout << "  [FINAL] phase48 best f_c=" << std::scientific << best_fc << std::endl;
    return 0;
}
