#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using Mat256 = std::array<std::array<double, 256>, 256>;
static Mat256 mat256_zero() { Mat256 M{}; for (auto& r : M) r.fill(0.0); return M; }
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
    Mat256 project_su2_impl(const Mat256& Min, bool zero_vac) const {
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
            if (zero_vac && S == 0) for (int a = 0; a < mult; ++a) OS[a] = OS[a * mult] = 0.0;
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
    Mat256 project_su2(const Mat256& Min) const { return project_su2_impl(Min, true); }
    Mat256 project_su2_keep_vac(const Mat256& Min) const { return project_su2_impl(Min, false); }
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
    Mat256 apply_rot(int r, const Mat256& M) const {
        if (r == 0) return M;
        const auto& perm = (r == 1) ? r90 : ((r == 2) ? r180 : r270);
        Mat256 out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) out[i][j] = M[perm[i]][perm[j]];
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
    std::array<std::vector<int>, 13> mx_perm;
    void load(const std::string& path, const PopTable& pt12) {
        const int perm6[6] = {2, 1, 0, 5, 4, 3}, flip6[6] = {0, 1, 0, 1, 0, 1};
        std::vector<int> s2i(4096, -1);
        for (int pc = 0; pc <= 12; ++pc) {
            dim_pc[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
            for (int k = 0; k < dim_pc[pc]; ++k) s2i[pt12.states_by_pc[pc][k]] = k;
            mx_perm[pc].resize(dim_pc[pc]);
            for (int k = 0; k < dim_pc[pc]; ++k) {
                int st = pt12.states_by_pc[pc][k], nst = 0;
                for (int d = 0; d < 6; ++d) {
                    int od = perm6[d], b0 = (st >> (2*od)) & 1, b1 = (st >> (2*od+1)) & 1;
                    if (flip6[d]) std::swap(b0, b1);
                    if (b0) nst |= (1 << (2*d));
                    if (b1) nst |= (1 << (2*d+1));
                }
                mx_perm[pc][k] = s2i[nst]; assert(mx_perm[pc][k] >= 0);
            }
        }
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
    void project_su2_mx(Op12& op) const {
        for (int pc = 0; pc <= 12; ++pc) {
            int d = dim_pc[pc]; auto& B = op.blk[pc];
            std::vector<double> M(d * d, 0.0);
            for (int i = 0; i < d; ++i) {
                int mi = mx_perm[pc][i];
                for (int j = 0; j < d; ++j) M[i * d + j] = 0.5 * (B[i * d + j] + B[mi * d + mx_perm[pc][j]]);
            }
            B = std::move(M);
        }
        project_su2(op);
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

struct EnvSpace18 {
    int S_env;
    std::vector<int> m_offset;
    std::vector<std::vector<uint32_t>> states_m;
    std::vector<int> state_to_idx_18;
    int dim = 0;
    std::vector<double> phi_d;
    explicit EnvSpace18(int Se) : S_env(Se), m_offset(2 * Se + 2, 0), states_m(2 * Se + 1), state_to_idx_18(1u << 18, -1) {
        for (int im = 0; im <= 2 * Se; ++im) {
            int M_env = im - Se, pc18 = 9 - M_env;
            m_offset[im] = dim;
            for (uint32_t s = 0; s < (1u << 18); ++s) {
                if (__builtin_popcount(s) == pc18) {
                    state_to_idx_18[s] = static_cast<int>(states_m[im].size());
                    states_m[im].push_back(s);
                }
            }
            dim += static_cast<int>(states_m[im].size());
        }
        m_offset[2 * Se + 1] = dim;
        if (Se == 0) {
            phi_d.assign(dim, 0.0);
            double inv_norm = std::pow(2.0, -4.5);
            for (int k = 0; k < dim; ++k) {
                uint32_t s = states_m[0][k]; bool ok = true; int sgn = 1;
                for (int a = 0; a < 9; ++a) {
                    int b0 = (s >> (2*a)) & 1, b1 = (s >> (2*a+1)) & 1;
                    if (b0 == b1) { ok = false; break; }
                    if (b0 == 0) sgn = -sgn;
                }
                if (ok) phi_d[k] = sgn * inv_norm;
            }
        }
    }
};

struct Rect6MapEnv {
    double sign = 1.0;
    struct Slice { int im, pc, na, ne; std::vector<int> tab; };
    std::vector<Slice> slices;
    void init(const EnvSpace18& sp, const PopTable& pt12, const PopTable& pt6,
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
        for (int im = 0; im <= 2 * sp.S_env; ++im) {
            int pc18 = 9 - (im - sp.S_env), off = sp.m_offset[im];
            for (int pc = std::max(0, pc18 - 6); pc <= std::min(12, pc18); ++pc) {
                int epc = pc18 - pc;
                Slice sl; sl.im = im; sl.pc = pc;
                sl.na = static_cast<int>(pt12.states_by_pc[pc].size());
                sl.ne = static_cast<int>(pt6.states_by_pc[epc].size());
                sl.tab.resize(sl.na * sl.ne);
                for (int a = 0; a < sl.na; ++a) {
                    int as = pt12.states_by_pc[pc][a]; uint32_t base_a = 0;
                    for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                    for (int e = 0; e < sl.ne; ++e) {
                        int es = pt6.states_by_pc[epc][e]; uint32_t s18 = base_a;
                        for (int b = 0; b < 6; ++b) if ((es >> b) & 1) s18 |= (1u << env_bits[b]);
                        sl.tab[a * sl.ne + e] = off + sp.state_to_idx_18[s18];
                    }
                }
                slices.push_back(std::move(sl));
            }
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
    std::array<int, d> sz{}, spin_q{};
    std::array<std::vector<double>, 3> S_op;
    std::vector<double> R90, R180, R270;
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
        R90.assign(d * d, 0.0); R180.assign(d * d, 0.0); R270.assign(d * d, 0.0);
        for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b) {
            double s90 = 0.0, s180 = 0.0, s270 = 0.0;
            for (int x = 0; x < 256; ++x) {
                s90  += V[a * 256 + proj8.r90[x]]  * V[b * 256 + x];
                s180 += V[a * 256 + proj8.r180[x]] * V[b * 256 + x];
                s270 += V[a * 256 + proj8.r270[x]] * V[b * 256 + x];
            }
            R90[a * d + b] = s90; R180[a * d + b] = s180; R270[a * d + b] = s270;
        }
    }
};

struct SU2Proj1Body {
    static constexpr int d = Plaq4Basis23::d;
    std::array<int, 3> mults{};
    std::array<std::vector<std::vector<double>>, 3> U;
    std::vector<double> R90, R180, R270;
    void init(const Plaq4Basis23& pb) {
        R90 = pb.R90; R180 = pb.R180; R270 = pb.R270;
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
    void project(std::vector<double>& M, bool c4_sym = false) const {
        std::vector<double> B(d * d);
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) B[r * d + c] = 0.5 * (M[r * d + c] + M[c * d + r]);
        if (c4_sym) {
            std::vector<double> acc = B, t(d * d), c1(d * d);
            const std::vector<double>* Rs[3] = {&R90, &R180, &R270};
            for (int k = 0; k < 3; ++k) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, d, d, 1.0, Rs[k]->data(), d, B.data(), d, 0.0, t.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d, d, d, 1.0, t.data(), d, Rs[k]->data(), d, 0.0, c1.data(), d);
                for (int i = 0; i < d * d; ++i) acc[i] += c1[i];
            }
            for (int i = 0; i < d * d; ++i) B[i] = 0.25 * acc[i];
        }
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
    std::vector<double> SwapR180, SwapPlain, R90x270, R180x180, R270x90;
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
        SwapR180.assign(d2 * d2, 0.0); SwapPlain.assign(d2 * d2, 0.0);
        R90x270.assign(d2 * d2, 0.0); R180x180.assign(d2 * d2, 0.0); R270x90.assign(d2 * d2, 0.0);
        for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j)
            for (int k = 0; k < d; ++k) for (int l = 0; l < d; ++l) {
                int r = i * d + j, c = k * d + l;
                SwapR180[r * d2 + c] = pb.R180[i * d + l] * pb.R180[j * d + k];
                if (i == l && j == k) SwapPlain[r * d2 + c] = 1.0;
                R90x270[r * d2 + c]  = pb.R90[i * d + k]  * pb.R270[j * d + l];
                R180x180[r * d2 + c] = pb.R180[i * d + k] * pb.R180[j * d + l];
                R270x90[r * d2 + c]  = pb.R270[i * d + k] * pb.R90[j * d + l];
            }
    }
    void project_su2_core(std::vector<double>& M, const std::vector<double>& B) const {
        M.assign(d2 * d2, 0.0); std::vector<double> tmp, OS;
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
    void project_horiz(std::vector<double>& M) const {
        std::vector<double> tmp(d2 * d2, 0.0), sw(d2 * d2, 0.0), B(d2 * d2, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, SwapR180.data(), d2, M.data(), d2, 0.0, tmp.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d2, d2, d2, 1.0, tmp.data(), d2, SwapR180.data(), d2, 0.0, sw.data(), d2);
        for (int r = 0; r < d2; ++r) for (int c = 0; c < d2; ++c)
            B[r * d2 + c] = 0.25 * (M[r * d2 + c] + M[c * d2 + r] + sw[r * d2 + c] + sw[c * d2 + r]);
        project_su2_core(M, B);
    }
    void project_vert(std::vector<double>& M) const {
        std::vector<double> tmp(d2 * d2, 0.0), sw(d2 * d2, 0.0), B0(d2 * d2, 0.0), B(d2 * d2, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, SwapPlain.data(), d2, M.data(), d2, 0.0, tmp.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d2, d2, d2, 1.0, tmp.data(), d2, SwapPlain.data(), d2, 0.0, sw.data(), d2);
        for (int r = 0; r < d2; ++r) for (int c = 0; c < d2; ++c)
            B0[r * d2 + c] = 0.25 * (M[r * d2 + c] + M[c * d2 + r] + sw[r * d2 + c] + sw[c * d2 + r]);
        B = B0;
        const std::vector<double>* Rs[3] = {&R90x270, &R180x180, &R270x90};
        for (int k = 0; k < 3; ++k) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, Rs[k]->data(), d2, B0.data(), d2, 0.0, tmp.data(), d2);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d2, d2, d2, 1.0, tmp.data(), d2, Rs[k]->data(), d2, 1.0, B.data(), d2);
        }
        for (double& v : B) v *= 0.25;
        project_su2_core(M, B);
    }
};

// Generic R90-diagonal Subspace (works for BOTH sub6 = {0,1,2,6,7,8} and sub5 = {0,1,6,7,8}!)
template <int DS>
struct SubProj2 {
    static constexpr int ds = DS, ds2 = DS * DS;
    std::array<int, DS> sub_idx{};
    std::array<int, DS> sz{};
    std::array<double, DS> r90_sgn{};
    int n_singlet = 0; // first n_singlet entries are S=0, last 3 entries are S=1 triplet
    std::array<int, 3> mults2{};
    std::array<std::vector<std::vector<double>>, 3> U2;

    void init(const Plaq4Basis23& pb, const std::array<int, DS>& idx) {
        constexpr int d = Plaq4Basis23::d;
        sub_idx = idx;
        n_singlet = DS - 3;
        std::array<std::vector<double>, 3> Sp;
        for (int tp = 0; tp < 3; ++tp) {
            Sp[tp].assign(ds * ds, 0.0);
            for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
                Sp[tp][a * ds + b] = pb.S_op[tp][sub_idx[a] * d + sub_idx[b]];
        }
        for (int a = 0; a < ds; ++a) {
            sz[a] = pb.sz[sub_idx[a]];
            r90_sgn[a] = pb.R90[sub_idx[a] * d + sub_idx[a]];
            assert(std::abs(std::abs(r90_sgn[a]) - 1.0) < 1e-8);
        }
        std::vector<int> szt(ds2);
        for (int i = 0; i < ds; ++i) for (int j = 0; j < ds; ++j) szt[i * ds + j] = sz[i] + sz[j];
        std::vector<double> Splus(ds2 * ds2, 0.0), Sminus(ds2 * ds2, 0.0), S2(ds2 * ds2, 0.0);
        for (int i1 = 0; i1 < ds; ++i1) for (int j1 = 0; j1 < ds; ++j1) {
            int r = i1 * ds + j1;
            for (int i2 = 0; i2 < ds; ++i2) {
                int c = i2 * ds + j1; Splus[r * ds2 + c] += Sp[1][i1 * ds + i2]; Sminus[r * ds2 + c] += Sp[2][i1 * ds + i2];
            }
            for (int j2 = 0; j2 < ds; ++j2) {
                int c = i1 * ds + j2; Splus[r * ds2 + c] += Sp[1][j1 * ds + j2]; Sminus[r * ds2 + c] += Sp[2][j1 * ds + j2];
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ds2, ds2, ds2, 1.0, Sminus.data(), ds2, Splus.data(), ds2, 0.0, S2.data(), ds2);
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
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, ds2, ds2, 1.0 / denom, Sminus.data(), ds2,
                                &U2[S][M + 1 + S][a * ds2], 1, 0.0, &U2[S][M + S][a * ds2], 1);
            }
        }
    }
    std::vector<double> rot90_2body(const std::vector<double>& M) const {
        std::vector<double> out(ds2 * ds2, 0.0);
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b) {
            double sr = r90_sgn[a] * r90_sgn[b]; int r = a * ds + b;
            for (int c = 0; c < ds; ++c) for (int e = 0; e < ds; ++e)
                out[r * ds2 + c * ds + e] = sr * r90_sgn[c] * r90_sgn[e] * M[r * ds2 + c * ds + e];
        }
        return out;
    }
    std::vector<double> rot90_1body(const std::vector<double>& M) const {
        std::vector<double> out(ds * ds, 0.0);
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
            out[a * ds + b] = r90_sgn[a] * r90_sgn[b] * M[a * ds + b];
        return out;
    }
    void project_2body(std::vector<double>& M, bool c4_sym = false) const {
        std::vector<double> B(ds2 * ds2, 0.0);
        for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
        for (int c = 0; c < ds; ++c) for (int e = 0; e < ds; ++e) {
            int r = a * ds + b, col = c * ds + e, rs = b * ds + a, cs = e * ds + c;
            B[r * ds2 + col] = 0.25 * (M[r * ds2 + col] + M[col * ds2 + r] + M[rs * ds2 + cs] + M[cs * ds2 + rs]);
        }
        if (c4_sym) {
            auto B90 = rot90_2body(B);
            for (int i = 0; i < ds2 * ds2; ++i) B[i] = 0.5 * (B[i] + B90[i]);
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
    void project_1body(std::vector<double>& M, bool c4_sym = false) const {
        std::vector<double> out(ds * ds, 0.0);
        for (int a = 0; a < n_singlet; ++a) for (int b = 0; b < n_singlet; ++b)
            out[a * ds + b] = 0.5 * (M[a * ds + b] + M[b * ds + a]);
        double t = (M[n_singlet * ds + n_singlet] + M[(n_singlet+1) * ds + (n_singlet+1)] + M[(n_singlet+2) * ds + (n_singlet+2)]) / 3.0;
        for (int k = 0; k < 3; ++k) out[(n_singlet + k) * ds + (n_singlet + k)] = t;
        if (c4_sym) {
            auto r90 = rot90_1body(out);
            for (int i = 0; i < ds * ds; ++i) out[i] = 0.5 * (out[i] + r90[i]);
        }
        M = std::move(out);
    }
};

// Generic 4-site SU(2) space on sub^4 (works for BOTH sub6^4 and sub5^4!)
// Supports C4+Mx (D_4) projection for horizontal faces AND Mx+Pz (Z_2 x Z_2) projection for vertical faces!
template <int DS>
struct SubSpace4 {
    static constexpr int ds = DS, ds4 = DS * DS * DS * DS;
    std::array<int, DS> sub_idx{};
    std::array<int, DS> sz{};
    std::array<double, DS> r90_sgn{};
    std::array<std::vector<int>, 9> st_by_sz;
    std::array<std::vector<double>, 9> dr90_by_sz; // diagonal (-1)^{n_R90=-1} on st_by_sz[M+4]
    std::array<int, ds4> pos_in_sz{};
    std::array<int, 5> mults{};
    std::array<std::vector<std::vector<double>>, 5> U;
    std::array<std::vector<double>, 5> R90_S, R180_S, R270_S, Mx_S, Pz_S;
    size_t n_w4_params = 0;
    std::array<size_t, 5> w4_off{};

    void init(const Plaq4Basis23& pb, const std::array<int, DS>& idx) {
        constexpr int d = Plaq4Basis23::d;
        sub_idx = idx;
        std::array<std::vector<double>, 3> Sp;
        for (int tp = 0; tp < 3; ++tp) {
            Sp[tp].assign(ds * ds, 0.0);
            for (int a = 0; a < ds; ++a) for (int b = 0; b < ds; ++b)
                Sp[tp][a * ds + b] = pb.S_op[tp][sub_idx[a] * d + sub_idx[b]];
        }
        for (int a = 0; a < ds; ++a) {
            sz[a] = pb.sz[sub_idx[a]];
            r90_sgn[a] = pb.R90[sub_idx[a] * d + sub_idx[a]];
            assert(std::abs(std::abs(r90_sgn[a]) - 1.0) < 1e-8);
        }
        for (int b0 = 0; b0 < ds; ++b0) for (int b1 = 0; b1 < ds; ++b1)
        for (int b2 = 0; b2 < ds; ++b2) for (int b3 = 0; b3 < ds; ++b3) {
            int code = ((b0 * ds + b1) * ds + b2) * ds + b3;
            int s = sz[b0] + sz[b1] + sz[b2] + sz[b3];
            pos_in_sz[code] = static_cast<int>(st_by_sz[s + 4].size());
            st_by_sz[s + 4].push_back(code);
            dr90_by_sz[s + 4].push_back(r90_sgn[b0] * r90_sgn[b1] * r90_sgn[b2] * r90_sgn[b3]);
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
                        double val = Sp[2][nb * ds + orig];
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
            auto build_sym = [&](const int pmap[4], bool with_r90) {
                std::vector<double> Psz(dimM * dimM, 0.0);
                for (int r = 0; r < dimM; ++r) {
                    int br[4]; decode(st_by_sz[S + 4][r], br);
                    int bc[4] = {br[pmap[0]], br[pmap[1]], br[pmap[2]], br[pmap[3]]};
                    int c = pos_in_sz[((bc[0] * ds + bc[1]) * ds + bc[2]) * ds + bc[3]];
                    double sgn = with_r90 ? (r90_sgn[br[0]] * r90_sgn[br[1]] * r90_sgn[br[2]] * r90_sgn[br[3]]) : 1.0;
                    Psz[r * dimM + c] = sgn;
                }
                std::vector<double> tmp(mult * dimM, 0.0), PS(mult * mult, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, dimM, dimM, 1.0, U[S][2 * S].data(), dimM, Psz.data(), dimM, 0.0, tmp.data(), dimM);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, dimM, 1.0, tmp.data(), dimM, U[S][2 * S].data(), dimM, 0.0, PS.data(), mult);
                return PS;
            };
            const int p_r90[4] = {1, 3, 0, 2};
            const int p_mx[4]  = {1, 0, 3, 2};
            const int p_pz[4]  = {2, 3, 0, 1};
            R90_S[S] = build_sym(p_r90, true);
            Mx_S[S]  = build_sym(p_mx, false);
            Pz_S[S]  = build_sym(p_pz, true);
            R180_S[S].assign(mult * mult, 0.0); R270_S[S].assign(mult * mult, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, mult, mult, 1.0, R90_S[S].data(), mult, R90_S[S].data(), mult, 0.0, R180_S[S].data(), mult);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, mult, mult, 1.0, R180_S[S].data(), mult, R90_S[S].data(), mult, 0.0, R270_S[S].data(), mult);
        }
    }

    void sym_conj_avg(double* B, int m, const std::vector<double>& P) const {
        std::vector<double> tmp(m * m, 0.0), conj(m * m, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, m, m, 1.0, P.data(), m, B, m, 0.0, tmp.data(), m);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, m, m, 1.0, tmp.data(), m, P.data(), m, 0.0, conj.data(), m);
        for (int i = 0; i < m * m; ++i) B[i] = 0.5 * (B[i] + conj[i]);
    }

    // D_4 symmetry (C_4 + Mx) for horizontal faces (W4_2D, W4_H3D)
    void project_w4_horiz(std::vector<double>& W4_S) const {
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
            sym_conj_avg(acc.data(), m, Mx_S[S]);
            for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) {
                double v = 0.5 * (acc[i * m + j] + acc[j * m + i]); acc[i * m + j] = acc[j * m + i] = v;
            }
            if (S == 0) for (int i = 0; i < m; ++i) acc[i] = acc[i * m] = 0.0;
            std::copy(acc.begin(), acc.end(), B);
        }
    }

    // Z_2 x Z_2 symmetry (Mx + Pz) for vertical faces (W4_V3D)
    void project_w4_vert(std::vector<double>& W4_S) const {
        for (int S = 0; S <= 4; ++S) {
            int m = mults[S]; double* B = &W4_S[w4_off[S]];
            for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) {
                double v = 0.5 * (B[i * m + j] + B[j * m + i]); B[i * m + j] = B[j * m + i] = v;
            }
            if (S == 0) for (int i = 0; i < m; ++i) B[i] = B[i * m] = 0.0;
            sym_conj_avg(B, m, Mx_S[S]);
            sym_conj_avg(B, m, Pz_S[S]);
            for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) {
                double v = 0.5 * (B[i * m + j] + B[j * m + i]); B[i * m + j] = B[j * m + i] = v;
            }
            if (S == 0) for (int i = 0; i < m; ++i) B[i] = B[i * m] = 0.0;
        }
    }

    std::array<std::vector<double>, 9> expand_sz(const std::vector<double>& W4_S, int max_M = 4) const {
        std::array<std::vector<double>, 9> Wsz;
        for (int M = -max_M; M <= max_M; ++M) {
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

    std::array<std::vector<double>, 9> conj_dr90_sz(const std::array<std::vector<double>, 9>& Wsz, int max_M = 4) const {
        std::array<std::vector<double>, 9> out;
        for (int M = -max_M; M <= max_M; ++M) {
            if (Wsz[M + 4].empty()) continue;
            int dm = static_cast<int>(st_by_sz[M + 4].size());
            out[M + 4].resize(dm * dm);
            const auto& d90 = dr90_by_sz[M + 4];
            for (int r = 0; r < dm; ++r) {
                double sr = d90[r];
                for (int c = 0; c < dm; ++c) out[M + 4][r * dm + c] = sr * d90[c] * Wsz[M + 4][r * dm + c];
            }
        }
        return out;
    }

    void pullback_sz(const std::array<std::vector<double>, 9>& Gsz, std::vector<double>& G_W4_S, bool is_vert, int max_M = 4) const {
        G_W4_S.assign(n_w4_params, 0.0);
        for (int M = -max_M; M <= max_M; ++M) {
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
        if (is_vert) project_w4_vert(G_W4_S);
        else project_w4_horiz(G_W4_S);
    }
};
