// Problem 98 Phase 46: 100% Rigorous Exact Dense Block-Cholesky Certifier
// Certifies ALL 6 clusters of the exact 18/18 3D Koga zero-sum tiling at (g, h) = (63/100, 9/100):
//   - L2_V  (Cube8_3D with W_v_corner, c_t1, c_t2): 4 Z2xZ2 blocks, max dim 3,260
//   - L2_H  (Rect2x4): 4 Z2xZ2 blocks, max dim 3,260
//   - L4_2D (SuperRect4x6): SU(2) blocks (max dim 5,200) + all k_Q^(6) >= 1 exact blocks
//   - L3_2D (SuperPlaq4x4): SU(2)xZ2(R180) blocks (max dim 10,352) + k_Q=1 (2,679) + k_Q>=2
//   - L3_3D (SuperCube2x1x2): SU(2)xZ2(SwapR180) blocks (max dim 10,352) + k_Q=1 (2,679) + k_Q>=2
//   - L1    (Diamond11_3D, all 5 (Se, n_ud) sectors): exact SU(2)xD_2 blocks (max dim 11,461)
//
// Rigorous lower bound via LAPACK dpotrf_ + Higham (2002) Thm 10.3/10.5 & Rump (2006):
//   lambda_min(A) >= delta - (gamma_{n+1} / (1 - gamma_{n+1})) * tr(A - delta*I) - 0.5*n*max_asym
// where gamma_k = k*u / (1 - k*u), u = 2^-53 = 1.1102230246251565e-16.
// ZERO Lanczos-only proofs!
//
// Compile on macOS Apple Silicon:
//   clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 certify_phase46_exact.cpp -o certify_phase46_exact
// Usage:
//   ./certify_phase46_exact <ckpt.bin> [--only L2|L4|L3|L1|all] [--delta 5e-5]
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
#include <map>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

struct InlineThread { template<class F> explicit InlineThread(F&& f){ f(); } void join(){} };
static constexpr double UNIT_ROUNDOFF = 1.1102230246251565e-16; // 2^-53 (IEEE-754 binary64)

struct BlockCert {
    std::string name;
    int dim = 0;
    double delta_used = 0.0;
    double err_bound = 0.0;
    double lam_min_lower = -1e30;
    double max_asym = 0.0;
    bool passed = false;
};

static BlockCert certify_dense_spd(const std::string& name, const std::vector<double>& A, int n,
                                   double delta_try, bool find_exact_min = false) {
    BlockCert res;
    res.name = name;
    res.dim = n;
    if (n == 0) { res.passed = true; res.lam_min_lower = 1e30; return res; }
    double max_asym = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            max_asym = std::max(max_asym, std::abs(A[static_cast<size_t>(i) * n + j] - A[static_cast<size_t>(j) * n + i]));
    res.max_asym = max_asym;

    std::vector<double> M(static_cast<size_t>(n) * n);
    auto fill_M = [&](double shift) {
        double tr = 0.0;
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < n; ++r) {
                double v = 0.5 * (A[static_cast<size_t>(r) * n + c] + A[static_cast<size_t>(c) * n + r]);
                if (r == c) { v -= shift; tr += v; }
                M[static_cast<size_t>(c) * n + r] = v;
            }
        }
        return tr;
    };

    if (find_exact_min && n <= 1000) {
        fill_M(0.0);
        std::vector<double> ev(n);
        char jz = 'N', ul = 'U';
        __LAPACK_int N = n, lw = -1, info = 0; double wk = 0;
        dsyev_(&jz, &ul, &N, M.data(), &N, ev.data(), &wk, &lw, &info);
        lw = static_cast<__LAPACK_int>(wk);
        std::vector<double> work(lw);
        dsyev_(&jz, &ul, &N, M.data(), &N, ev.data(), work.data(), &lw, &info);
        if (ev[0] > 0) delta_try = ev[0] * 0.99;
    }

    if (n<=3500) { fill_M(0.0); std::vector<double> ev(n); char jz='N',ul='U'; __LAPACK_int N=n,lw=-1,info=0; double wk=0;
        dsyev_(&jz,&ul,&N,M.data(),&N,ev.data(),&wk,&lw,&info); lw=(__LAPACK_int)wk; std::vector<double> work(lw);
        dsyev_(&jz,&ul,&N,M.data(),&N,ev.data(),work.data(),&lw,&info);
        int c1=0,c3=0,c10=0,neg=0; for(double e:ev){ c1+=e<-3.7965e-3+1e-4; c3+=e<-3.7965e-3+3e-4; c10+=e<-3.7965e-3+1e-3; neg+=e<0; }
        std::cout<<"  EIG "<<name<<" n="<<n<<" min="<<std::scientific<<ev[0]<<" second="<<ev[1]<<" #within(1e-4,3e-4,1e-3 of -3.7965e-3)="<<c1<<","<<c3<<","<<c10<<" #negative="<<neg<<std::endl; return res; }
    std::vector<double> tries;
    if (delta_try > 0) tries.push_back(delta_try);
    for (double d : {delta_try * 0.5, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5, 5e-6, 2e-6, 1e-6, 5e-7})
        if (d > 0 && (tries.empty() || d < tries.back() * 0.99)) tries.push_back(d);

    for (double delta : tries) {
        double tr = fill_M(delta);
        if (tr <= 0.0) continue;
        char ul = 'U';
        __LAPACK_int N = n, info = 0;
        dpotrf_(&ul, &N, M.data(), &N, &info);
        if (info == 0) {
            double ku = static_cast<double>(n + 1) * UNIT_ROUNDOFF;
            double gamma = ku / (1.0 - ku);
            double err_chol = (gamma / (1.0 - gamma)) * tr;
            double err_tot = err_chol + 0.5 * n * max_asym;
            res.delta_used = delta;
            res.err_bound = err_tot;
            res.lam_min_lower = delta - err_tot;
            res.passed = (res.lam_min_lower > 0.0);
            return res;
        }
    }
    res.passed = false;
    return res;
}

static double fact_tbl(int n) {
    static double tbl[36] = {0};
    if (tbl[0] == 0) { tbl[0] = 1.0; for (int i = 1; i < 36; ++i) tbl[i] = tbl[i - 1] * i; }
    return tbl[n];
}
static double cg_coeff(int j1, int m1, int j2, int m2, int J, int M) {
    if (m1 + m2 != M) return 0.0;
    if (J < std::abs(j1 - j2) || J > j1 + j2) return 0.0;
    if (std::abs(m1) > j1 || std::abs(m2) > j2 || std::abs(M) > J) return 0.0;
    double pre = std::sqrt((2.0 * J + 1.0) * fact_tbl(J + j1 - j2) * fact_tbl(J - j1 + j2) * fact_tbl(j1 + j2 - J) / fact_tbl(j1 + j2 + J + 1));
    pre *= std::sqrt(fact_tbl(J + M) * fact_tbl(J - M) * fact_tbl(j1 + m1) * fact_tbl(j1 - m1) * fact_tbl(j2 + m2) * fact_tbl(j2 - m2));
    int kmin = std::max({0, j2 - J - m1, j1 - J + m2});
    int kmax = std::min({j1 + j2 - J, j1 - m1, j2 + m2});
    double sum = 0.0;
    for (int k = kmin; k <= kmax; ++k) {
        double term = 1.0 / (fact_tbl(k) * fact_tbl(j1 + j2 - J - k) * fact_tbl(j1 - m1 - k) * fact_tbl(j2 + m2 - k) * fact_tbl(J - j2 + m1 + k) * fact_tbl(J - j1 - m2 + k));
        sum += (k % 2 == 0) ? term : -term;
    }
    return pre * sum;
}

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
    Mat256 apply_rot(int r, const Mat256& M) const {
        if (r == 0) return M;
        const auto& perm = (r == 1) ? r90 : ((r == 2) ? r180 : r270);
        Mat256 out = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) out[i][j] = M[perm[i]][perm[j]];
        return out;
    }
    Mat256 apply_r180(const Mat256& M) const { return apply_rot(2, M); }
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
            if (std::abs(M[i][j]) > 1e-14) sm.rows[i].emplace_back(j, M[i][j]);
        return sm;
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

struct Plaq4Basis23 {
    static constexpr int d = 23, d2 = d * d, d4 = d2 * d2, NQ = 3;
    std::vector<double> V;
    std::array<int, d> sz{};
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

struct Sub6Space4 {
    static constexpr int ds = 6, ds4 = ds * ds * ds * ds;
    static constexpr std::array<int, ds> sub_idx = {0, 1, 2, 6, 7, 8};
    std::array<int, ds> sz6{};
    std::array<std::vector<int>, 9> st_by_sz;
    std::array<int, ds4> pos_in_sz{};
    std::array<int, 5> mults{};
    std::array<std::vector<std::vector<double>>, 5> U;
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
        for (int a = 0; a < ds; ++a) sz6[a] = pb.sz[sub_idx[a]];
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
            int d_lo = static_cast<int>(st_by_sz[m + 4].size()), d_hi = static_cast<int>(st_by_sz[m + 5].size());
            Sm_blk[m + 4].assign(d_lo * d_hi, 0.0); Sp_blk[m + 4].assign(d_hi * d_lo, 0.0);
            for (int c = 0; c < d_hi; ++c) {
                int b[4]; decode(st_by_sz[m + 5][c], b);
                for (int site = 0; site < 4; ++site) {
                    int orig = b[site];
                    for (int nb = 0; nb < ds; ++nb) {
                        double val = Sp6[2][nb * ds + orig];
                        if (std::abs(val) < 1e-12) continue;
                        b[site] = nb;
                        int r = pos_in_sz[((b[0] * ds + b[1]) * ds + b[2]) * ds + b[3]];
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
};

struct M2Data {
    static constexpr int d = Plaq4Basis23::d, d2 = d * d, d4 = d2 * d2, NQ = Plaq4Basis23::NQ;
    std::vector<double> PP;
    std::array<std::vector<double>, NQ> PQ;
    std::array<double, 6> QQ{};
    M2Data() : PP(d4, 0.0) { for (int q = 0; q < NQ; ++q) PQ[q].assign(d2, 0.0); QQ.fill(0.0); }
};

struct Z2xZ2Basis {
    struct Term { int idx; double coeff; };
    std::array<std::vector<std::vector<Term>>, 4> basis;
    void build(int dim, const std::vector<int>& p1, const std::vector<int>& p2) {
        std::vector<bool> vis(dim, false);
        const int sg1[4] = {1, 1, -1, -1}, sg2[4] = {1, -1, 1, -1};
        for (int i = 0; i < dim; ++i) {
            if (vis[i]) continue;
            int a = i, b = p1[i], c = p2[i], d = p1[p2[i]];
            std::vector<int> orb = {a, b, c, d};
            std::sort(orb.begin(), orb.end());
            orb.erase(std::unique(orb.begin(), orb.end()), orb.end());
            for (int x : orb) vis[x] = true;
            for (int sec = 0; sec < 4; ++sec) {
                std::map<int, double> acc;
                acc[a] += 1.0; acc[b] += sg1[sec]; acc[c] += sg2[sec]; acc[d] += sg1[sec] * sg2[sec];
                double n2 = 0.0;
                for (auto& [k, v] : acc) n2 += v * v;
                if (n2 > 1e-12) {
                    double inv = 1.0 / std::sqrt(n2);
                    std::vector<Term> row;
                    for (auto& [k, v] : acc) if (std::abs(v) > 1e-12) row.push_back({k, v * inv});
                    basis[sec].push_back(std::move(row));
                }
            }
        }
    }
};

template <typename MatVec>
static std::vector<double> assemble_z2z2_block(int dim, const std::vector<std::vector<Z2xZ2Basis::Term>>& B,
                                               MatVec&& mv, const std::vector<double>* phi_d_proj = nullptr) {
    int n = static_cast<int>(B.size());
    std::vector<double> H(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> phi_sec(n, 0.0); double phi_n2 = 0.0;
    if (phi_d_proj) {
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (const auto& t : B[i]) s += t.coeff * (*phi_d_proj)[t.idx];
            phi_sec[i] = s; phi_n2 += s * s;
        }
    }
    int nt = 8; std::vector<InlineThread> ts; int ch = (n + nt - 1) / nt;
    for (int th = 0; th < nt; ++th) {
        int lo = th * ch, hi = std::min(n, lo + ch);
        if (lo >= hi) break;
        ts.emplace_back([&, lo, hi]() {
            std::vector<double> vx(dim, 0.0), vy(dim, 0.0);
            for (int col = lo; col < hi; ++col) {
                std::fill(vx.begin(), vx.end(), 0.0);
                for (const auto& t : B[col]) vx[t.idx] = t.coeff;
                mv(vx, vy);
                for (int row = 0; row < n; ++row) {
                    double s = 0.0;
                    for (const auto& t : B[row]) s += t.coeff * vy[t.idx];
                    H[static_cast<size_t>(row) * n + col] = s;
                }
            }
        });
    }
    for (auto& th : ts) th.join();
    if (phi_n2 > 0.5) {
        for (int r = 0; r < n; ++r) for (int c = 0; c < n; ++c)
            H[static_cast<size_t>(r) * n + c] += phi_sec[r] * phi_sec[c];
    }
    return H;
}

// Sparse vector over integer indices
struct SpVec { std::vector<std::pair<int, double>> terms; };

// 1-body SU(2) x Z_2(R180) multiplets for RDM-23
struct Mult1 {
    int j = 0, eta = 1;
    std::vector<std::array<double, 23>> vecs; // index m + j
};
static std::vector<Mult1> build_rdm23_1body(const Plaq4Basis23& pb) {
    constexpr int d = 23;
    std::vector<double> S2(d * d, 0.0);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, d, d, 1.0, pb.S_op[2].data(), d, pb.S_op[1].data(), d, 0.0, S2.data(), d);
    for (int r = 0; r < d; ++r) S2[r * d + r] += pb.sz[r] * (pb.sz[r] + 1.0);
    std::vector<Mult1> out;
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
        std::vector<std::vector<double>> hw;
        for (int k = 0; k < nh; ++k) if (std::abs(w[k] - S * (S + 1.0)) < 1e-5) {
            std::vector<double> v(d, 0.0); for (int a = 0; a < nh; ++a) v[hw_idx[a]] = A[k * nh + a];
            hw.push_back(std::move(v));
        }
        int mult = static_cast<int>(hw.size());
        // Diagonalize R180 inside the mult x mult highest-weight space
        std::vector<double> Rblk(mult * mult, 0.0);
        for (int a = 0; a < mult; ++a) for (int b = 0; b < mult; ++b) {
            double s = 0.0;
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) s += hw[a][r] * pb.R180[r * d + c] * hw[b][c];
            Rblk[b * mult + a] = s;
        }
        std::vector<double> rw(mult); __LAPACK_int M = mult; lw = -1;
        dsyev_(&jz, &ul, &M, Rblk.data(), &M, rw.data(), &wk, &lw, &info);
        lw = static_cast<__LAPACK_int>(wk); work.resize(lw);
        dsyev_(&jz, &ul, &M, Rblk.data(), &M, rw.data(), work.data(), &lw, &info);
        for (int k = 0; k < mult; ++k) {
            assert(std::abs(std::abs(rw[k]) - 1.0) < 1e-8);
            Mult1 m1; m1.j = S; m1.eta = (rw[k] > 0) ? 1 : -1;
            m1.vecs.resize(2 * S + 1);
            m1.vecs[2 * S].fill(0.0);
            for (int a = 0; a < mult; ++a)
                for (int r = 0; r < d; ++r) m1.vecs[2 * S][r] += Rblk[k * mult + a] * hw[a][r];
            for (int Mz = S - 1; Mz >= -S; --Mz) {
                double denom = std::sqrt(static_cast<double>(S * (S + 1) - (Mz + 1) * Mz));
                m1.vecs[Mz + S].fill(0.0);
                cblas_dgemv(CblasRowMajor, CblasNoTrans, d, d, 1.0 / denom, pb.S_op[2].data(), d,
                            m1.vecs[Mz + 1 + S].data(), 1, 0.0, m1.vecs[Mz + S].data(), 1);
            }
            out.push_back(std::move(m1));
        }
    }
    return out;
}

// 2-body SU(2) x Z_2(SwapR180) pair multiplets on RDM-23^2
struct PairMult23 {
    int J = 0, par = 1;
    std::vector<SpVec> states; // index M + J, sparse over 0..528 (i*23+j)
};
static std::vector<PairMult23> build_rdm23_pairs(const std::vector<Mult1>& m1) {
    constexpr int d = 23;
    int nm = static_cast<int>(m1.size());
    const double inv_s2 = 1.0 / std::sqrt(2.0);
    std::vector<PairMult23> out;
    for (int a = 0; a < nm; ++a) for (int b = a; b < nm; ++b) {
        int ja = m1[a].j, jb = m1[b].j;
        for (int J = std::abs(ja - jb); J <= ja + jb; ++J) {
            int ph = (((ja + jb - J) % 2 == 0) ? 1 : -1) * m1[a].eta * m1[b].eta;
            auto make_raw = [&](int ia, int ib, int M) {
                int j1 = m1[ia].j, j2 = m1[ib].j;
                std::map<int, double> acc;
                for (int mA = -j1; mA <= j1; ++mA) {
                    int mB = M - mA; if (std::abs(mB) > j2) continue;
                    double c = cg_coeff(j1, mA, j2, mB, J, M); if (std::abs(c) < 1e-15) continue;
                    const auto& v1 = m1[ia].vecs[mA + j1]; const auto& v2 = m1[ib].vecs[mB + j2];
                    for (int i = 0; i < d; ++i) if (std::abs(v1[i]) > 1e-14)
                        for (int j = 0; j < d; ++j) if (std::abs(v2[j]) > 1e-14)
                            acc[i * d + j] += c * v1[i] * v2[j];
                }
                return acc;
            };
            if (a == b) {
                PairMult23 pm; pm.J = J; pm.par = ph; pm.states.resize(2 * J + 1);
                for (int M = -J; M <= J; ++M) {
                    auto acc = make_raw(a, b, M);
                    for (auto& [k, v] : acc) if (std::abs(v) > 1e-13) pm.states[M + J].terms.emplace_back(k, v);
                }
                out.push_back(std::move(pm));
            } else {
                for (int sgn : {1, -1}) {
                    PairMult23 pm; pm.J = J; pm.par = sgn * ph; pm.states.resize(2 * J + 1);
                    for (int M = -J; M <= J; ++M) {
                        auto a1 = make_raw(a, b, M), a2 = make_raw(b, a, M);
                        std::map<int, double> acc;
                        for (auto& [k, v] : a1) acc[k] += inv_s2 * v;
                        for (auto& [k, v] : a2) acc[k] += sgn * inv_s2 * v;
                        for (auto& [k, v] : acc) if (std::abs(v) > 1e-13) pm.states[M + J].terms.emplace_back(k, v);
                    }
                    out.push_back(std::move(pm));
                }
            }
        }
    }
    return out;
}

// Analytic SU(2) x D_2 coupling tree for 9 dimers (from verified test_su2_d2.cpp), supporting any M_9 in -2..+2
struct Dimer9Tree {
    struct SpVec32 { std::vector<std::pair<uint32_t, double>> terms; };
    struct QuadMult { int J, mx, my; std::vector<SpVec32> states; };
    struct Triplet9 { int J9, mx, my, idx_ab, idx_cd, j0, J8; };
    std::vector<QuadMult> AB, CD;
    // Grouped by (S_9, d2_sec) where d2_sec = (mx==1?0:2) + (my==1?0:1)
    std::array<std::array<std::vector<Triplet9>, 4>, 10> mults;

    static SpVec32 dimer_state(int j, int m) {
        const double s2 = 1.0 / std::sqrt(2.0);
        if (j == 0 && m == 0) return {{{1u, s2}, {2u, -s2}}};
        if (j == 1 && m == 1) return {{{3u, 1.0}}};
        if (j == 1 && m == 0) return {{{1u, s2}, {2u, s2}}};
        return {{{0u, 1.0}}};
    }
    static SpVec32 couple_2dimer(int ja, int jb, int J, int M) {
        std::map<uint32_t, double> acc;
        for (int ma = -ja; ma <= ja; ++ma) {
            int mb = M - ma; if (std::abs(mb) > jb) continue;
            double c = cg_coeff(ja, ma, jb, mb, J, M); if (std::abs(c) < 1e-15) continue;
            auto va = dimer_state(ja, ma), vb = dimer_state(jb, mb);
            for (auto [sa, ca] : va.terms) for (auto [sb, cb] : vb.terms) acc[sa | (sb << 2)] += c * ca * cb;
        }
        SpVec32 out; for (auto& [k, v] : acc) if (std::abs(v) > 1e-14) out.terms.emplace_back(k, v);
        return out;
    }
    static inline uint32_t embed_pair(uint32_t p4, int da, int db) {
        return ((p4 & 3u) << (2 * da)) | (((p4 >> 2) & 3u) << (2 * db));
    }

    void init() {
        struct PM { int J, sw, df; std::vector<SpVec32> states; };
        std::array<PM, 6> pm;
        const int Js[6] = {0, 0, 1, 1, 1, 2}, sws[6] = {1, 1, 1, -1, -1, 1}, dfs[6] = {1, 1, -1, -1, 1, 1};
        const double s2 = 1.0 / std::sqrt(2.0);
        for (int p = 0; p < 6; ++p) {
            pm[p].J = Js[p]; pm[p].sw = sws[p]; pm[p].df = dfs[p]; pm[p].states.resize(2 * Js[p] + 1);
            for (int M = -Js[p]; M <= Js[p]; ++M) {
                if (p == 0) pm[p].states[M + Js[p]] = couple_2dimer(0, 0, 0, M);
                else if (p == 1) pm[p].states[M + Js[p]] = couple_2dimer(1, 1, 0, M);
                else if (p == 4) pm[p].states[M + Js[p]] = couple_2dimer(1, 1, 1, M);
                else if (p == 5) pm[p].states[M + Js[p]] = couple_2dimer(1, 1, 2, M);
                else {
                    auto v1 = couple_2dimer(0, 1, 1, M), v2 = couple_2dimer(1, 0, 1, M);
                    double sgn = (p == 2) ? 1.0 : -1.0;
                    std::map<uint32_t, double> acc;
                    for (auto [k, v] : v1.terms) acc[k] += s2 * v;
                    for (auto [k, v] : v2.terms) acc[k] += sgn * s2 * v;
                    for (auto& [k, v] : acc) if (std::abs(v) > 1e-14) pm[p].states[M + Js[p]].terms.emplace_back(k, v);
                }
            }
        }
        // AB on (1,4) and (3,6)
        for (int a = 0; a < 6; ++a) for (int b = 0; b < 6; ++b) {
            int jA = pm[a].J, jB = pm[b].J;
            int mx = pm[a].df * (pm[b].sw * pm[b].df), my = pm[a].sw;
            for (int J = std::abs(jA - jB); J <= jA + jB; ++J) {
                QuadMult qm; qm.J = J; qm.mx = mx; qm.my = my; qm.states.resize(2 * J + 1);
                for (int M = -J; M <= J; ++M) {
                    std::map<uint32_t, double> acc;
                    for (int mA = -jA; mA <= jA; ++mA) {
                        int mB = M - mA; if (std::abs(mB) > jB) continue;
                        double c = cg_coeff(jA, mA, jB, mB, J, M); if (std::abs(c) < 1e-15) continue;
                        for (auto [sA, cA] : pm[a].states[mA + jA].terms) {
                            uint32_t eA = embed_pair(sA, 1, 4);
                            for (auto [sB, cB] : pm[b].states[mB + jB].terms)
                                acc[eA | embed_pair(sB, 3, 6)] += c * cA * cB;
                        }
                    }
                    for (auto& [k, v] : acc) if (std::abs(v) > 1e-14) qm.states[M + J].terms.emplace_back(k, v);
                }
                AB.push_back(std::move(qm));
            }
        }
        // CD on (2,8) and (5,7), symmetrized under My
        for (int a = 0; a < 6; ++a) for (int b = a; b < 6; ++b) {
            int jC = pm[a].J, jD = pm[b].J;
            int mx = pm[a].sw * pm[b].sw;
            int ph_pair = (pm[a].sw * pm[a].df) * (pm[b].sw * pm[b].df);
            for (int J = std::abs(jC - jD); J <= jC + jD; ++J) {
                int ph = (((jC + jD - J) % 2 == 0) ? 1 : -1) * ph_pair;
                auto make_cd = [&](int ia, int ib, int M) {
                    int j1 = pm[ia].J, j2 = pm[ib].J; std::map<uint32_t, double> acc;
                    for (int m1 = -j1; m1 <= j1; ++m1) {
                        int m2 = M - m1; if (std::abs(m2) > j2) continue;
                        double c = cg_coeff(j1, m1, j2, m2, J, M); if (std::abs(c) < 1e-15) continue;
                        for (auto [s1, c1] : pm[ia].states[m1 + j1].terms) {
                            uint32_t e1 = embed_pair(s1, 2, 8);
                            for (auto [s2, c2] : pm[ib].states[m2 + j2].terms)
                                acc[e1 | embed_pair(s2, 5, 7)] += c * c1 * c2;
                        }
                    }
                    return acc;
                };
                if (a == b) {
                    QuadMult qm; qm.J = J; qm.mx = mx; qm.my = ph; qm.states.resize(2 * J + 1);
                    for (int M = -J; M <= J; ++M) {
                        auto acc = make_cd(a, b, M);
                        for (auto& [k, v] : acc) if (std::abs(v) > 1e-14) qm.states[M + J].terms.emplace_back(k, v);
                    }
                    CD.push_back(std::move(qm));
                } else {
                    for (int sgn : {1, -1}) {
                        QuadMult qm; qm.J = J; qm.mx = mx; qm.my = sgn * ph; qm.states.resize(2 * J + 1);
                        for (int M = -J; M <= J; ++M) {
                            auto a1 = make_cd(a, b, M), a2 = make_cd(b, a, M);
                            std::map<uint32_t, double> acc;
                            for (auto& [k, v] : a1) acc[k] += s2 * v;
                            for (auto& [k, v] : a2) acc[k] += sgn * s2 * v;
                            for (auto& [k, v] : acc) if (std::abs(v) > 1e-14) qm.states[M + J].terms.emplace_back(k, v);
                        }
                        CD.push_back(std::move(qm));
                    }
                }
            }
        }
        // Enumerate all 9-dimer multiplets (AB, CD -> J8; J8, d0(j0) -> J9)
        for (int ia = 0; ia < static_cast<int>(AB.size()); ++ia)
        for (int ic = 0; ic < static_cast<int>(CD.size()); ++ic) {
            int jAB = AB[ia].J, jCD = CD[ic].J;
            for (int J8 = std::abs(jAB - jCD); J8 <= jAB + jCD; ++J8) {
                for (int j0 = 0; j0 <= 1; ++j0) {
                    int my0 = (j0 == 0) ? -1 : 1; // My flips dimer 0
                    int mx = AB[ia].mx * CD[ic].mx;
                    int my = AB[ia].my * CD[ic].my * my0;
                    int sec = (mx == 1 ? 0 : 2) + (my == 1 ? 0 : 1);
                    for (int J9 = std::abs(J8 - j0); J9 <= J8 + j0; ++J9)
                        mults[J9][sec].push_back({J9, mx, my, ia, ic, j0, J8});
                }
            }
        }
    }

    // Build dense 18-bit state vector for a single 9-dimer multiplet at magnetic quantum number M9
    // Writes into dst (size = sp.states_m[im].size()) scaled by `scale`
    void add_state_to_env(const Triplet9& tr, int M9, double scale, const EnvSpace18& sp, int im, double* dst) const {
        if (std::abs(M9) > tr.J9) return;
        const auto& qA = AB[tr.idx_ab]; const auto& qC = CD[tr.idx_cd];
        int jA = qA.J, jC = qC.J, j0 = tr.j0, J8 = tr.J8, J9 = tr.J9;
        for (int m0 = -j0; m0 <= j0; ++m0) {
            int m8 = M9 - m0; if (std::abs(m8) > J8) continue;
            double c9 = cg_coeff(J8, m8, j0, m0, J9, M9); if (std::abs(c9) < 1e-15) continue;
            auto v0 = dimer_state(j0, m0);
            for (int mA = -jA; mA <= jA; ++mA) {
                int mC = m8 - mA; if (std::abs(mC) > jC) continue;
                double c8 = cg_coeff(jA, mA, jC, mC, J8, m8); if (std::abs(c8) < 1e-15) continue;
                double coeff = scale * c9 * c8;
                for (auto [s0, x0] : v0.terms)
                    for (auto [sA, xA] : qA.states[mA + jA].terms) {
                        uint32_t s0A = s0 | sA; double c0A = coeff * x0 * xA;
                        for (auto [sC, xC] : qC.states[mC + jC].terms) {
                            int idx = sp.state_to_idx_18[s0A | sC];
                            assert(idx >= 0);
                            dst[idx] += c0A * xC;
                        }
                    }
            }
        }
    }
};

int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    std::string ckpt_path = (argc >= 2) ? argv[1] : "phase46_3d_wv_best.bin";
    std::string only = "all";
    double delta_target = 5e-5;
    for (int a = 2; a < argc; ++a) {
        if (std::string(argv[a]) == "--only" && a + 1 < argc) only = argv[++a];
        else if (std::string(argv[a]) == "--delta" && a + 1 < argc) delta_target = std::stod(argv[++a]);
    }
    std::cout << "=== PHASE 46 EXACT DENSE BLOCK-CHOLESKY CERTIFIER (mode=" << only << ") ===" << std::endl;
    std::cout << "Checkpoint: " << ckpt_path << " | target delta = " << std::scientific << delta_target << std::endl;

    constexpr int d = Plaq4Basis23::d, d2 = Plaq4Basis23::d2, d4 = Plaq4Basis23::d4, NQ = Plaq4Basis23::NQ;
    constexpr int ds = Sub6Space4::ds;
    constexpr double CV_SCALE = 0.25, ALPHA_SCALE = 0.50, CT_SCALE = 0.25;

    PopTable pt12(12), pt8(8), pt6(6), pt4(4);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    Sz0Space sp16(16);
    Plaq4Basis23 pb; pb.init("rdm23_basis.bin", pt8, proj8);
    Sub6Space4 sub6; sub6.init(pb);

    std::array<int, d> rdm23_to_sub6; rdm23_to_sub6.fill(-1);
    for (int i = 0; i < ds; ++i) rdm23_to_sub6[Sub6Space4::sub_idx[i]] = i;

    size_t op12_sz = 0; std::array<size_t, 13> op12_off{};
    for (int pc = 0; pc <= 12; ++pc) { op12_off[pc] = op12_sz; size_t dp = pt12.states_by_pc[pc].size(); op12_sz += dp * dp; }
    const size_t m2_sz = d4 + NQ * d2 + 6;
    const size_t off_O4ev = 0, off_O4od = 65536, off_WP = 131072, off_WB = 196608, off_O4R = 262144, off_WC = 327680;
    const size_t off_MH2D = 393216, off_MH3D = off_MH2D + m2_sz, off_MV = off_MH3D + m2_sz;
    const size_t off_O6 = off_MV + m2_sz, off_W6 = off_O6 + op12_sz;
    const size_t off_W4S = off_W6 + op12_sz, off_wv = off_W4S + sub6.n_w4_params, off_wq = off_wv + 1;
    const size_t off_CV = off_wq + 1, off_ALPHA = off_CV + 1;
    const size_t off_WV = off_ALPHA + 1, off_CT1 = off_WV + 65536, off_CT2 = off_CT1 + 1, N_P = off_CT2 + 1;

    double g_test = 0, h_tot = 0, fcs = 0; uint64_t np = 0;
    std::vector<double> x(N_P, 0.0);
    {
        std::ifstream fin(ckpt_path, std::ios::binary); assert(fin.good());
        fin.read(reinterpret_cast<char*>(&g_test), 8);
        fin.read(reinterpret_cast<char*>(&h_tot), 8);
        fin.read(reinterpret_cast<char*>(&fcs), 8);
        fin.read(reinterpret_cast<char*>(&np), 8);
        assert(np == N_P || np == off_WV);
        fin.read(reinterpret_cast<char*>(x.data()), np * 8);
    }
    std::cout << std::fixed << std::setprecision(6) << "Loaded (g=" << g_test << ", h=" << h_tot << ", ckpt_fc=" << std::scientific << fcs << ", np=" << np << ")" << std::endl;

    auto unpack_m2 = [&](size_t off, M2Data& m) {
        m.PP.assign(x.begin() + off, x.begin() + off + d4);
        for (int q = 0; q < NQ; ++q) m.PQ[q].assign(x.begin() + off + d4 + q * d2, x.begin() + off + d4 + (q + 1) * d2);
        std::copy(x.begin() + off + d4 + NQ * d2, x.begin() + off + m2_sz, m.QQ.begin());
    };
    Mat256 lO4ev, lO4od, lWP, lWB, lO4R, lWC, lWV; Op12 lO6, lW6; lO6.init(pt12); lW6.init(pt12);
    M2Data lMH2, lMH3, lMV;
    for (int i = 0; i < 256; ++i) {
        std::copy(x.begin() + off_O4ev + i * 256, x.begin() + off_O4ev + (i + 1) * 256, lO4ev[i].begin());
        std::copy(x.begin() + off_O4od + i * 256, x.begin() + off_O4od + (i + 1) * 256, lO4od[i].begin());
        std::copy(x.begin() + off_WP + i * 256, x.begin() + off_WP + (i + 1) * 256, lWP[i].begin());
        std::copy(x.begin() + off_WB + i * 256, x.begin() + off_WB + (i + 1) * 256, lWB[i].begin());
        std::copy(x.begin() + off_O4R + i * 256, x.begin() + off_O4R + (i + 1) * 256, lO4R[i].begin());
        std::copy(x.begin() + off_WC + i * 256, x.begin() + off_WC + (i + 1) * 256, lWC[i].begin());
        std::copy(x.begin() + off_WV + i * 256, x.begin() + off_WV + (i + 1) * 256, lWV[i].begin());
    }
    unpack_m2(off_MH2D, lMH2); unpack_m2(off_MH3D, lMH3); unpack_m2(off_MV, lMV);
    for (int pc = 0; pc <= 12; ++pc) {
        size_t sz = lO6.blk[pc].size();
        std::copy(x.begin() + off_O6 + op12_off[pc], x.begin() + off_O6 + op12_off[pc] + sz, lO6.blk[pc].begin());
        std::copy(x.begin() + off_W6 + op12_off[pc], x.begin() + off_W6 + op12_off[pc] + sz, lW6.blk[pc].begin());
    }
    std::vector<double> lW4S(x.begin() + off_W4S, x.begin() + off_W4S + sub6.n_w4_params);
    double lwv = x[off_wv], lwq = x[off_wq];
    double lcv0 = CV_SCALE * x[off_CV], lalpha = ALPHA_SCALE * x[off_ALPHA];
    double lct1 = CT_SCALE * x[off_CT1], lct2 = CT_SCALE * x[off_CT2];
    std::cout << std::fixed << std::setprecision(6) << "cv0=" << lcv0 << " alpha=" << lalpha
              << " ct1=" << lct1 << " ct2=" << lct2 << " wv=" << lwv << " wq=" << lwq << std::endl;

    auto conj_d = [&](const std::vector<double>& R, const std::vector<double>& M, bool trans_R) {
        std::vector<double> t(d2, 0.0), out(d2, 0.0);
        cblas_dgemm(CblasRowMajor, trans_R ? CblasTrans : CblasNoTrans, CblasNoTrans, d, d, d, 1.0, R.data(), d, M.data(), d, 0.0, t.data(), d);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, trans_R ? CblasNoTrans : CblasTrans, d, d, d, 1.0, t.data(), d, R.data(), d, 0.0, out.data(), d);
        return out;
    };
    auto conj_d2 = [&](const std::vector<double>& R2, const std::vector<double>& M, bool trans_R) {
        std::vector<double> t(d4, 0.0), out(d4, 0.0);
        cblas_dgemm(CblasRowMajor, trans_R ? CblasTrans : CblasNoTrans, CblasNoTrans, d2, d2, d2, 1.0, R2.data(), d2, M.data(), d2, 0.0, t.data(), d2);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, trans_R ? CblasNoTrans : CblasTrans, d2, d2, d2, 1.0, t.data(), d2, R2.data(), d2, 0.0, out.data(), d2);
        return out;
    };
    auto qq_idx = [](int a, int b) { if (a > b) std::swap(a, b); return a == 0 ? b : (a == 1 ? 2 + b : 5); };

    auto print_cert = [](const BlockCert& c) {
        std::cout << "  [" << (c.passed ? "PASS" : "FAIL") << "] " << std::setw(26) << std::left << c.name << std::right
                  << " dim=" << std::setw(5) << c.dim
                  << " lam_low=" << std::scientific << std::setprecision(4) << c.lam_min_lower
                  << " err=" << std::setprecision(2) << c.err_bound
                  << " asym=" << c.max_asym << std::endl;
    };

    bool all_ok = true;
    int total_blocks = 0, passed_blocks = 0;
    double global_min_low = 1e30;
    auto record = [&](const BlockCert& c, bool verbose = true) {
        total_blocks++;
        if (c.passed) passed_blocks++; else all_ok = false;
        global_min_low = std::min(global_min_low, c.lam_min_lower);
        if (verbose || !c.passed) print_cert(c);
    };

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

    // =========================================================================
    // MODULE 1: L2_V (Cube8_3D) & L2_H (Rect2x4)
    // =========================================================================
    if (only == "all" || only == "L2") {
        SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
        r2x4_A.init({{{0,0}, {1,0}, {2,0}, {3,0}}});
        r2x4_B.init({{{4,0}, {5,0}, {6,0}, {7,0}}});
        r2x4_mid.init({{{4,1}, {1,0}, {2,1}, {7,0}}});
        const std::array<std::pair<int, int>, 4> cube_vert_dimers = {{{0,4}, {1,7}, {2,6}, {3,5}}};
        const std::array<std::pair<int, int>, 8> cube_adj_dimers  = {{{0,7}, {1,4}, {1,6}, {2,7}, {2,5}, {3,6}, {3,4}, {0,5}}};
        const std::array<std::pair<int, int>, 4> cube_diag_dimers = {{{0,6}, {2,4}, {1,5}, {3,7}}};
        const std::array<int, 4> bot_partner_top = {4, 7, 6, 5}, top_partner_bot = {0, 3, 2, 1};
        std::vector<std::pair<int, int>> cube_vert_spins, cube_adj_spins, cube_diag_spins;
        for (auto [u, v] : cube_vert_dimers) for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) cube_vert_spins.emplace_back(2*u+a, 2*v+b);
        for (auto [u, v] : cube_adj_dimers)  for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) cube_adj_spins.emplace_back(2*u+a, 2*v+b);
        for (auto [u, v] : cube_diag_dimers) for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) cube_diag_spins.emplace_back(2*u+a, 2*v+b);
        std::array<Rect6Map16, 2> rects2_w6;
        rects2_w6[0].init(sp16, pt12, pt4, {{{1,0},{4,0},{5,0},{2,0},{7,0},{6,0}}});
        rects2_w6[1].init(sp16, pt12, pt4, {{{7,1},{2,1},{3,1},{4,1},{1,1},{0,1}}});
        std::array<std::vector<int>, 9> r2x4_tab; std::array<int, 9> r2x4_nA{}, r2x4_nB{};
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA; r2x4_nA[pcA] = static_cast<int>(pt8.states_by_pc[pcA].size()); r2x4_nB[pcA] = static_cast<int>(pt8.states_by_pc[pcB].size());
            r2x4_tab[pcA].resize(r2x4_nA[pcA] * r2x4_nB[pcA]);
            for (int a = 0; a < r2x4_nA[pcA]; ++a) {
                uint32_t sA = pt8.states_by_pc[pcA][a];
                for (int b = 0; b < r2x4_nB[pcA]; ++b) r2x4_tab[pcA][a * r2x4_nB[pcA] + b] = sp16.state_to_idx[sA | (pt8.states_by_pc[pcB][b] << 8)];
            }
        }
        std::vector<double> MHtot_PP0(n_pp0 * n_pp0, 0.0), MV_PP0(n_pp0 * n_pp0, 0.0);
        for (int r = 0; r < n_pp0; ++r) for (int c = 0; c < n_pp0; ++c) {
            int idx = (pp_sz0[r].first * d + pp_sz0[r].second) * d2 + (pp_sz0[c].first * d + pp_sz0[c].second);
            MHtot_PP0[r * n_pp0 + c] = lMH2.PP[idx] + lMH3.PP[idx];
            MV_PP0[r * n_pp0 + c]    = lMV.PP[idx];
        }
        std::array<std::vector<double>, NQ> MHtot_PQ, MHtot_QP; std::array<double, 6> MHtot_QQ{};
        for (int k = 0; k < 6; ++k) MHtot_QQ[k] = lMH2.QQ[k] + lMH3.QQ[k];
        for (int q = 0; q < NQ; ++q) {
            MHtot_PQ[q].resize(d2);
            for (int i = 0; i < d2; ++i) MHtot_PQ[q][i] = lMH2.PQ[q][i] + lMH3.PQ[q][i];
            MHtot_QP[q] = conj_d(pb.R180, MHtot_PQ[q], false);
        }
        std::array<std::array<std::vector<double>, 9>, NQ> MHtot_PQ_pc, MHtot_QP_pc, MV_PQ_pc;
        for (int q = 0; q < NQ; ++q) for (int pc = 0; pc <= 8; ++pc) {
            int na = static_cast<int>(pb.st_idx_pc[pc].size());
            MHtot_PQ_pc[q][pc].assign(na * na, 0.0); MHtot_QP_pc[q][pc].assign(na * na, 0.0); MV_PQ_pc[q][pc].assign(na * na, 0.0);
            for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) {
                int ii = pb.st_idx_pc[pc][r] * d + pb.st_idx_pc[pc][c];
                MHtot_PQ_pc[q][pc][r * na + c] = MHtot_PQ[q][ii];
                MHtot_QP_pc[q][pc][r * na + c] = MHtot_QP[q][ii];
                MV_PQ_pc[q][pc][r * na + c]    = lMV.PQ[q][ii];
            }
        }
        auto apply_m2_16 = [&](const std::vector<double>& vx, std::vector<double>& vy,
                               const std::vector<double>& M_PP0,
                               const std::array<std::array<std::vector<double>, 9>, NQ>& MPQ_pc,
                               const std::array<std::array<std::vector<double>, 9>, NQ>& MQP_pc,
                               const std::array<double, 6>& mQQ, double scale) {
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
                    for (int qB = 0; qB < NQ; ++qB) if (pb.Q_nonzero[qB][pcB] && std::abs(mQQ[qq_idx(qA, qB)]) > 1e-14) any_qB = true;
                    if (!any_qB) continue;
                    std::vector<double> QX(nA * nB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 1.0, pb.Q_pc[qA][pcA].data(), nA, Xblk[pcA].data(), nB, 0.0, QX.data(), nB);
                    for (int qB = 0; qB < NQ; ++qB) if (pb.Q_nonzero[qB][pcB]) {
                        double c = mQQ[qq_idx(qA, qB)];
                        if (std::abs(c) > 1e-14)
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nB, c, QX.data(), nB, pb.Q_pc[qB][pcB].data(), nB, 1.0, Yblk.data(), nB);
                    }
                }
                for (int i = 0; i < nA * nB; ++i) vy[r2x4_tab[pcA][i]] += scale * Yblk[i];
            }
        };
        const int dim16 = static_cast<int>(sp16.states.size());
        std::vector<int> p_flip16(dim16), p_r180_16(dim16), p_swapr180_16(dim16);
        for (int k = 0; k < dim16; ++k) {
            uint32_t s = sp16.states[k];
            p_flip16[k] = sp16.state_to_idx[s ^ 0xFFFFu];
            uint32_t sA = s & 0xFFu, sB = (s >> 8) & 0xFFu;
            p_r180_16[k]     = sp16.state_to_idx[proj8.r180[sA] | (proj8.r180[sB] << 8)];
            p_swapr180_16[k] = sp16.state_to_idx[proj8.r180[sB] | (proj8.r180[sA] << 8)];
        }
        auto apply_pt_dimer16 = [&](int dimer_id, const std::vector<double>& vin, std::vector<double>& vout) {
            vout.resize(dim16);
            uint32_t m0 = 1u << (2 * dimer_id), m1 = 1u << (2 * dimer_id + 1), m01 = m0 | m1;
            for (int k = 0; k < dim16; ++k) {
                uint32_t s = sp16.states[k];
                bool b0 = (s & m0) != 0, b1 = (s & m1) != 0;
                if (b0 == b1) vout[k] = vin[k];
                else vout[k] = 0.5 * (vin[k] + vin[sp16.state_to_idx[s ^ m01]]);
            }
        };

        // L2_V
        {
            Z2xZ2Basis bz; bz.build(dim16, p_flip16, p_r180_16);
            SparseMat256 sm_WC = SparseMat256::from_dense(lWC);
            std::array<SparseMat256, 4> sm_WV_rot;
            for (int r = 0; r < 4; ++r) sm_WV_rot[r] = SparseMat256::from_dense(proj8.apply_rot(r, lWV));
            const double hc = 0.25 * lalpha * h_tot, ha = -lct1, hd = -2.0 * lct2;
            auto mv_L2V = [&](const std::vector<double>& vx, std::vector<double>& vy) {
                vy.assign(dim16, 0.0);
                std::array<std::vector<double>, 8> pt_vx;
                for (int dd = 0; dd < 8; ++dd) apply_pt_dimer16(dd, vx, pt_vx[dd]);
                for (int k = 0; k < dim16; ++k) {
                    uint32_t s = sp16.states[k]; double acc = 0.0;
                    { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                      for (const auto& [col, val] : sm_WC.rows[p]) acc += 0.5 * val * vx[sp16.state_to_idx[base | r2x4_A.scatter[col]]];
                      for (int r = 0; r < 4; ++r) {
                          const auto& pv = pt_vx[bot_partner_top[r]];
                          for (const auto& [col, val] : sm_WV_rot[r].rows[p]) acc -= val * pv[sp16.state_to_idx[base | r2x4_A.scatter[col]]];
                      } }
                    { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                      for (const auto& [col, val] : sm_WC.rows[p]) acc += 0.5 * val * vx[sp16.state_to_idx[base | r2x4_B.scatter[col]]];
                      for (int r = 0; r < 4; ++r) {
                          const auto& pv = pt_vx[top_partner_bot[r]];
                          for (const auto& [col, val] : sm_WV_rot[r].rows[p]) acc -= val * pv[sp16.state_to_idx[base | r2x4_B.scatter[col]]];
                      } }
                    for (auto [u, v] : cube_vert_spins) {
                        bool bu = (s >> u) & 1, bv = (s >> v) & 1;
                        if (bu == bv) acc += 0.25 * hc * vx[k];
                        else { acc -= 0.25 * hc * vx[k]; acc += 0.5 * hc * vx[sp16.state_to_idx[s ^ ((1u << u) | (1u << v))]]; }
                    }
                    if (std::abs(ha) > 1e-15) for (auto [u, v] : cube_adj_spins) {
                        bool bu = (s >> u) & 1, bv = (s >> v) & 1;
                        if (bu == bv) acc += 0.25 * ha * vx[k];
                        else { acc -= 0.25 * ha * vx[k]; acc += 0.5 * ha * vx[sp16.state_to_idx[s ^ ((1u << u) | (1u << v))]]; }
                    }
                    if (std::abs(hd) > 1e-15) for (auto [u, v] : cube_diag_spins) {
                        bool bu = (s >> u) & 1, bv = (s >> v) & 1;
                        if (bu == bv) acc += 0.25 * hd * vx[k];
                        else { acc -= 0.25 * hd * vx[k]; acc += 0.5 * hd * vx[sp16.state_to_idx[s ^ ((1u << u) | (1u << v))]]; }
                    }
                    vy[k] = acc;
                }
                apply_m2_16(vx, vy, MV_PP0, MV_PQ_pc, MV_PQ_pc, lMV.QQ, -0.5);
            };
            std::vector<double> yphi; mv_L2V(sp16.phi_d, yphi);
            std::cout << "\n[L2_V Cube8_3D] ||H|Phi_D>|| = " << std::scientific << std::sqrt(cblas_ddot(dim16, yphi.data(), 1, yphi.data(), 1)) << std::endl;
            for (int s = 0; s < 4; ++s) {
                auto H = assemble_z2z2_block(dim16, bz.basis[s], mv_L2V, &sp16.phi_d);
                record(certify_dense_spd("L2_V_sec" + std::to_string(s), H, static_cast<int>(bz.basis[s].size()), delta_target));
            }
        }
        // L2_H
        {
            Z2xZ2Basis bz; bz.build(dim16, p_flip16, p_swapr180_16);
            Mat256 M_rA = mat256_zero(), M_rB = mat256_zero(), lO4R_180 = proj8.apply_r180(lO4R);
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                M_rA[i][j] = 0.25 * lWP[i][j] + lO4R[i][j];
                M_rB[i][j] = 0.25 * lWP[i][j] + lO4R_180[i][j];
            }
            SparseMat256 sm_rA = SparseMat256::from_dense(M_rA), sm_rB = SparseMat256::from_dense(M_rB), sm_WB = SparseMat256::from_dense(lWB);
            auto mv_L2H = [&](const std::vector<double>& vx, std::vector<double>& vy) {
                vy.assign(dim16, 0.0);
                for (int k = 0; k < dim16; ++k) {
                    uint32_t s = sp16.states[k]; double acc = 0.0;
                    { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                      for (const auto& [col, val] : sm_rA.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
                    { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                      for (const auto& [col, val] : sm_rB.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
                    { int p = r2x4_mid.extract(s); uint32_t base = s & r2x4_mid.mask_clear;
                      for (const auto& [col, val] : sm_WB.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_mid.scatter[col]]]; }
                    vy[k] = acc;
                }
                std::vector<double> Xbuf, Ybuf;
                for (int r = 0; r < 2; ++r) for (const auto& sl : rects2_w6[r].slices) {
                    Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, lW6.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                }
                apply_m2_16(vx, vy, MHtot_PP0, MHtot_PQ_pc, MHtot_QP_pc, MHtot_QQ, -1.0);
            };
            std::vector<double> yphi; mv_L2H(sp16.phi_d, yphi);
            std::cout << "\n[L2_H Rect2x4] ||H|Phi_D>|| = " << std::scientific << std::sqrt(cblas_ddot(dim16, yphi.data(), 1, yphi.data(), 1)) << std::endl;
            for (int s = 0; s < 4; ++s) {
                auto H = assemble_z2z2_block(dim16, bz.basis[s], mv_L2H, &sp16.phi_d);
                record(certify_dense_spd("L2_H_sec" + std::to_string(s), H, static_cast<int>(bz.basis[s].size()), delta_target));
            }
        }
    }

    // =========================================================================
    // MODULE 2: L4_2D (SuperRect4x6) — exact SU(2) blocks + k_Q^(6) >= 1
    // =========================================================================
    if (only == "all" || only == "L4") {
        std::cout << "\n[L4_2D SuperRect4x6]" << std::endl;
        auto W4_sz = sub6.expand_sz(lW4S);
        // k_Q^(6) >= 1 exact checks
        {
            BlockCert c1; c1.name = "L4_kQ>=2_wv"; c1.dim = 1; c1.lam_min_lower = 0.5 * lwv; c1.passed = (c1.lam_min_lower > 0); record(c1);
            BlockCert c2; c2.name = "L4_kQ>=2_wq"; c2.dim = 1; c2.lam_min_lower = 0.5 * lwq; c2.passed = (c2.lam_min_lower > 0); record(c2);
            for (int S = 0; S <= 4; ++S) {
                int m = sub6.mults[S];
                std::vector<double> Av(m * m), Aq(m * m);
                for (int r = 0; r < m; ++r) for (int c = 0; c < m; ++c) {
                    double v = 0.25 * lW4S[sub6.w4_off[S] + r * m + c];
                    Av[r * m + c] = v + (r == c ? 0.25 * lwv : 0.0);
                    Aq[r * m + c] = v + (r == c ? 0.25 * lwq : 0.0);
                }
                record(certify_dense_spd("L4_kQ1_wv_S" + std::to_string(S), Av, m, delta_target, true));
                record(certify_dense_spd("L4_kQ1_wq_S" + std::to_string(S), Aq, m, delta_target, true));
            }
        }
        // k_Q^(6) = 0 (sub6^6, dim 13,236) via exact analytic SU(2) coupling tree
        constexpr int ds6 = ds * ds * ds * ds * ds * ds;
        std::vector<int> map6(ds6, -1); int dim6 = 0;
        for (int p0 = 0; p0 < ds; ++p0) for (int p1 = 0; p1 < ds; ++p1) for (int p2 = 0; p2 < ds; ++p2)
        for (int p3 = 0; p3 < ds; ++p3) for (int p4 = 0; p4 < ds; ++p4) for (int p5 = 0; p5 < ds; ++p5)
            if (sub6.sz6[p0]+sub6.sz6[p1]+sub6.sz6[p2]+sub6.sz6[p3]+sub6.sz6[p4]+sub6.sz6[p5] == 0)
                map6[(((((p0*ds+p1)*ds+p2)*ds+p3)*ds+p4)*ds+p5)] = dim6++;
        int zero6 = map6[0];
        struct PatchMap6 { struct Slice { int M, na, ne; std::vector<int> tab; }; std::vector<Slice> slices; };
        std::array<PatchMap6, 2> pmaps6;
        const int p6_act[2][4] = {{0, 1, 3, 4}, {1, 2, 4, 5}}, p6_env[2][2] = {{2, 5}, {0, 3}};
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
                        int cfg[6];
                        for (int k = 0; k < 4; ++k) cfg[p6_act[side][k]] = ba[k];
                        cfg[p6_env[side][0]] = env[e].first; cfg[p6_env[side][1]] = env[e].second;
                        sl.tab[a * ne + e] = map6[(((((cfg[0]*ds+cfg[1])*ds+cfg[2])*ds+cfg[3])*ds+cfg[4])*ds+cfg[5])];
                    }
                }
                pmaps6[side].slices.push_back(std::move(sl));
            }
        }
        // Build 1-site sub6 SU(2) multiplets: 3 singlets (0,1,2) + 1 triplet (m=+1:3, m=0:4, m=-1:5)
        // Verify exact S_op on sub6: indices 3,4,5 correspond to pb indices 6,7,8!
        std::vector<std::pair<int, std::vector<std::array<double, 6>>>> m1_6;
        for (int k = 0; k < 3; ++k) {
            std::array<double, 6> v{}; v[k] = 1.0; m1_6.push_back({0, {v}});
        }
        {
            // Find exact S=1 multiplet in sub6 from pb.S_op[2]
            std::array<double, 6> vp{}, v0{}, vm{};
            for (int k = 3; k < 6; ++k) if (sub6.sz6[k] == 1) vp[k] = 1.0;
            for (int r = 0; r < 6; ++r) for (int c = 0; c < 6; ++c) v0[r] += pb.S_op[2][Sub6Space4::sub_idx[r] * d + Sub6Space4::sub_idx[c]] * vp[c] / std::sqrt(2.0);
            for (int r = 0; r < 6; ++r) for (int c = 0; c < 6; ++c) vm[r] += pb.S_op[2][Sub6Space4::sub_idx[r] * d + Sub6Space4::sub_idx[c]] * v0[c] / std::sqrt(2.0);
            m1_6.push_back({1, {vm, v0, vp}});
        }
        // Build 2-site Pair6 multiplets (18 total: 10 J=0, 7 J=1, 1 J=2)
        struct Pair6 { int J; std::vector<SpVec> states; };
        std::vector<Pair6> p6;
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
            int ja = m1_6[a].first, jb = m1_6[b].first;
            for (int J = std::abs(ja - jb); J <= ja + jb; ++J) {
                Pair6 pr; pr.J = J; pr.states.resize(2 * J + 1);
                for (int M = -J; M <= J; ++M) {
                    std::map<int, double> acc;
                    for (int ma = -ja; ma <= ja; ++ma) {
                        int mb = M - ma; if (std::abs(mb) > jb) continue;
                        double c = cg_coeff(ja, ma, jb, mb, J, M); if (std::abs(c) < 1e-15) continue;
                        for (int i = 0; i < 6; ++i) if (std::abs(m1_6[a].second[ma + ja][i]) > 1e-14)
                            for (int j = 0; j < 6; ++j) if (std::abs(m1_6[b].second[mb + jb][j]) > 1e-14)
                                acc[i * 6 + j] += c * m1_6[a].second[ma + ja][i] * m1_6[b].second[mb + jb][j];
                    }
                    for (auto& [k, v] : acc) if (std::abs(v) > 1e-13) pr.states[M + J].terms.emplace_back(k, v);
                }
                p6.push_back(std::move(pr));
            }
        }
        // Couple Pair(0,1), Pair(2,3) -> J4, then with Pair(4,5) -> S_tot (M=0)
        struct HexIdx { int i0, i1, i2, J4; };
        std::array<std::vector<HexIdx>, 7> hex_by_S;
        int np6 = static_cast<int>(p6.size());
        for (int i0 = 0; i0 < np6; ++i0) for (int i1 = 0; i1 < np6; ++i1)
            for (int J4 = std::abs(p6[i0].J - p6[i1].J); J4 <= p6[i0].J + p6[i1].J; ++J4)
                for (int i2 = 0; i2 < np6; ++i2)
                    for (int S = std::abs(J4 - p6[i2].J); S <= J4 + p6[i2].J; ++S)
                        hex_by_S[S].push_back({i0, i1, i2, J4});
        int sum_dim6 = 0; for (int S = 0; S <= 6; ++S) sum_dim6 += static_cast<int>(hex_by_S[S].size());
        assert(sum_dim6 == dim6);

        // Batch matvec for L4_2D on dim6 x nb
        auto mv_L4_batch = [&](const std::vector<double>& X, std::vector<double>& Y, int nb) {
            Y.assign(static_cast<size_t>(dim6) * nb, 0.0);
            std::vector<double> Xbuf, Ybuf;
            for (int side = 0; side < 2; ++side) {
                for (const auto& sl : pmaps6[side].slices) {
                    int cols = sl.ne * nb;
                    Xbuf.resize(static_cast<size_t>(sl.na) * cols);
                    Ybuf.resize(static_cast<size_t>(sl.na) * cols);
                    for (int a = 0; a < sl.na; ++a)
                        for (int e = 0; e < sl.ne; ++e) {
                            int row = sl.tab[a * sl.ne + e];
                            std::memcpy(&Xbuf[(static_cast<size_t>(a) * sl.ne + e) * nb], &X[static_cast<size_t>(row) * nb], nb * sizeof(double));
                        }
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, cols, sl.na, 0.25,
                                W4_sz[sl.M + 4].data(), sl.na, Xbuf.data(), cols, 0.0, Ybuf.data(), cols);
                    for (int a = 0; a < sl.na; ++a)
                        for (int e = 0; e < sl.ne; ++e) {
                            int row = sl.tab[a * sl.ne + e];
                            double* dst = &Y[static_cast<size_t>(row) * nb];
                            const double* src = &Ybuf[(static_cast<size_t>(a) * sl.ne + e) * nb];
                            for (int b = 0; b < nb; ++b) dst[b] += src[b];
                        }
                }
            }
        };

        for (int S = 0; S <= 6; ++S) {
            int n = static_cast<int>(hex_by_S[S].size());
            if (n == 0) continue;
            // Build B (dim6 x n, row-major)
            std::vector<double> B(static_cast<size_t>(dim6) * n, 0.0);
            int nt = 8; std::vector<InlineThread> ts; int ch = (n + nt - 1) / nt;
            for (int th = 0; th < nt; ++th) {
                int lo = th * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, lo, hi]() {
                    for (int col = lo; col < hi; ++col) {
                        const auto& h = hex_by_S[S][col];
                        const auto& P0 = p6[h.i0]; const auto& P1 = p6[h.i1]; const auto& P2 = p6[h.i2];
                        int j0 = P0.J, j1 = P1.J, j2 = P2.J, J4 = h.J4;
                        for (int m2 = -j2; m2 <= j2; ++m2) {
                            int m4 = -m2; if (std::abs(m4) > J4) continue;
                            double cS = cg_coeff(J4, m4, j2, m2, S, 0); if (std::abs(cS) < 1e-15) continue;
                            for (int m0 = -j0; m0 <= j0; ++m0) {
                                int m1 = m4 - m0; if (std::abs(m1) > j1) continue;
                                double c4 = cg_coeff(j0, m0, j1, m1, J4, m4); if (std::abs(c4) < 1e-15) continue;
                                double cc = cS * c4;
                                for (auto [k0, v0] : P0.states[m0 + j0].terms) {
                                    int base0 = k0 * 1296; double cv0 = cc * v0;
                                    for (auto [k1, v1] : P1.states[m1 + j1].terms) {
                                        int base01 = base0 + k1 * 36; double cv01 = cv0 * v1;
                                        for (auto [k2, v2] : P2.states[m2 + j2].terms) {
                                            int idx = map6[base01 + k2];
                                            B[static_cast<size_t>(idx) * n + col] += cv01 * v2;
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            }
            for (auto& th : ts) th.join();
            // Compute Y = H * B in batches and H_blk = B^T * Y
            std::vector<double> H_blk(static_cast<size_t>(n) * n, 0.0);
            int bs = 256;
            for (int c0 = 0; c0 < n; c0 += bs) {
                int nb = std::min(bs, n - c0);
                std::vector<double> Xb(static_cast<size_t>(dim6) * nb), Yb;
                for (int r = 0; r < dim6; ++r)
                    std::memcpy(&Xb[static_cast<size_t>(r) * nb], &B[static_cast<size_t>(r) * n + c0], nb * sizeof(double));
                mv_L4_batch(Xb, Yb, nb);
                // H_blk(:, c0:c0+nb) = B^T * Yb
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, nb, dim6, 1.0,
                            B.data(), n, Yb.data(), nb, 0.0, &H_blk[c0], n);
            }
            // Project out |0,0,0,0,0,0> in S=0 (add +1.0 * |v0><v0|)
            if (S == 0) {
                for (int r = 0; r < n; ++r) {
                    double br = B[static_cast<size_t>(zero6) * n + r];
                    if (std::abs(br) > 1e-14)
                        for (int c = 0; c < n; ++c) H_blk[static_cast<size_t>(r) * n + c] += br * B[static_cast<size_t>(zero6) * n + c];
                }
            }
            record(certify_dense_spd("L4_kQ0_S" + std::to_string(S), H_blk, n, delta_target));
        }
    }

    // =========================================================================
    // MODULE 3: L3_2D (SuperPlaq4x4) & L3_3D (SuperCube2x1x2)
    // =========================================================================
    if (only == "all" || only == "L3") {
        std::vector<double> R90_2(d4, 0.0);
        for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j)
            for (int k = 0; k < d; ++k) for (int l = 0; l < d; ++l)
                R90_2[(i * d + j) * d2 + (k * d + l)] = pb.R90[i * d + k] * pb.R90[j * d + l];
        auto MH2_V = conj_d2(R90_2, lMH2.PP, false);
        auto MH3_top = conj_d2(R90_2, lMH3.PP, true);
        std::array<std::vector<double>, NQ> MH2_PQ_V, MH2_QP_H, MH2_QP_V, MH3_PQ_top, MH3_QP_top;
        for (int q = 0; q < NQ; ++q) {
            MH2_PQ_V[q]   = conj_d(pb.R90, lMH2.PQ[q], false);
            MH2_QP_H[q]   = conj_d(pb.R180, lMH2.PQ[q], false);
            MH2_QP_V[q]   = conj_d(pb.R90, MH2_QP_H[q], false);
            MH3_PQ_top[q] = conj_d(pb.R90, lMH3.PQ[q], true);
            MH3_QP_top[q] = conj_d(pb.R90, conj_d(pb.R180, lMH3.PQ[q], false), true);
        }

        // --- Small sectors (k_Q >= 2) for L3_2D and L3_3D ---
        std::cout << "\n[L3_2D & L3_3D k_Q >= 2 Exact Small Blocks]" << std::endl;
        double min_sm_2d = 1e30, min_sm_3d = 1e30;
        bool ok_sm_2d = true, ok_sm_3d = true;
        // L3_2D kQ=2 adj
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = s2; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * lMH2.QQ[qq_idx(s2, s3)] - 2.0 * lwq;
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                int kv = (rdm23_to_sub6[a1] < 0) + (rdm23_to_sub6[b1] < 0);
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * lMH2.PP[(a1*d+b1)*d2+(a2*d+b2)];
                    if (b1 == b2) val += 0.5 * MH2_PQ_V[s2][a1*d+a2];
                    if (a1 == a2) val += 0.5 * MH2_PQ_V[s3][b1*d+b2];
                    if (r == c) val += shift - kv * lwv;
                    H[r * n_pp0 + c] = val;
                }
            }
            auto c = certify_dense_spd("L32D_kQ2a_" + std::to_string(s2) + std::to_string(s3), H, n_pp0, delta_target, true);
            record(c, false); min_sm_2d = std::min(min_sm_2d, c.lam_min_lower); ok_sm_2d &= c.passed;
        }
        // L3_2D kQ=2 diag, kQ=3, kQ=4
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = s1; s2 < NQ; ++s2) {
            std::vector<double> H0(d2), H3(d2);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                double dp = (r == c) ? (-(rdm23_to_sub6[r] < 0) * lwv - lwq) : 0.0;
                H0[r*d+c] = 0.5*(lMH2.PQ[s1][r*d+c] + MH2_PQ_V[s2][r*d+c]) + dp;
                H3[r*d+c] = 0.5*(MH2_QP_H[s2][r*d+c] + MH2_QP_V[s1][r*d+c]) + dp;
            }
            // Sum of two decoupled 23x23 operators: certify via Kronecker or sum of certified min eigs
            auto c0 = certify_dense_spd("tmp0", H0, d, delta_target, true);
            auto c3 = certify_dense_spd("tmp3", H3, d, delta_target, true);
            // Note: H0 and H3 individually can be shifted by +/- const, so certify H0 (+) H3 (d*d = 529)!
            std::vector<double> Hsum(d4, 0.0);
            for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b)
                for (int a2 = 0; a2 < d; ++a2) for (int b2 = 0; b2 < d; ++b2) {
                    double v = 0.0;
                    if (b == b2) v += H0[a*d+a2];
                    if (a == a2) v += H3[b*d+b2];
                    Hsum[(a*d+b)*d2+(a2*d+b2)] = v;
                }
            auto cs = certify_dense_spd("L32D_kQ2d_" + std::to_string(s1) + std::to_string(s2), Hsum, d2, delta_target, true);
            record(cs, false); min_sm_2d = std::min(min_sm_2d, cs.lam_min_lower); ok_sm_2d &= cs.passed;
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H0(d2); double shift = 0.5*(lMH2.QQ[qq_idx(s2,s3)] + lMH2.QQ[qq_idx(s1,s3)]) - 3.0*lwq;
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c)
                H0[r*d+c] = 0.5*(lMH2.PQ[s1][r*d+c] + MH2_PQ_V[s2][r*d+c]) + (r==c ? shift - (rdm23_to_sub6[r]<0)*lwv : 0.0);
            auto cs = certify_dense_spd("L32D_kQ3_" + std::to_string(s1)+std::to_string(s2)+std::to_string(s3), H0, d, delta_target, true);
            record(cs, false); min_sm_2d = std::min(min_sm_2d, cs.lam_min_lower); ok_sm_2d &= cs.passed;
        }
        for (int s0 = 0; s0 < NQ; ++s0) for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            double val = 0.5*(lMH2.QQ[qq_idx(s0,s1)]+lMH2.QQ[qq_idx(s2,s3)]+lMH2.QQ[qq_idx(s0,s2)]+lMH2.QQ[qq_idx(s1,s3)]) - 4.0*lwq;
            BlockCert c; c.name = "L32D_kQ4"; c.dim = 1; c.lam_min_lower = val; c.passed = (val > 0);
            record(c, false); min_sm_2d = std::min(min_sm_2d, val); ok_sm_2d &= c.passed;
        }
        std::cout << "  [" << (ok_sm_2d ? "PASS" : "FAIL") << "] L3_2D k_Q>=2 summary (120 blocks) min_lam_low=" << std::scientific << min_sm_2d << std::endl;

        // L3_3D kQ>=2
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = s2; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * lMH3.QQ[qq_idx(s2, s3)];
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * lMH3.PP[(a1*d+b1)*d2+(a2*d+b2)];
                    if (b1 == b2) val += 0.5 * lMV.PQ[s2][a1*d+a2];
                    if (a1 == a2) val += 0.5 * lMV.PQ[s3][b1*d+b2];
                    if (r == c) val += shift;
                    H[r * n_pp0 + c] = val;
                }
            }
            auto cs = certify_dense_spd("L33D_kQ2h_" + std::to_string(s2)+std::to_string(s3), H, n_pp0, delta_target, true);
            record(cs, false); min_sm_3d = std::min(min_sm_3d, cs.lam_min_lower); ok_sm_3d &= cs.passed;
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * lMV.QQ[qq_idx(s1, s3)];
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * lMV.PP[(a1*d+b1)*d2+(a2*d+b2)];
                    if (b1 == b2) val += 0.5 * lMH3.PQ[s1][a1*d+a2];
                    if (a1 == a2) val += 0.5 * MH3_PQ_top[s3][b1*d+b2];
                    if (r == c) val += shift;
                    H[r * n_pp0 + c] = val;
                }
            }
            auto cs = certify_dense_spd("L33D_kQ2v_" + std::to_string(s1)+std::to_string(s3), H, n_pp0, delta_target, true);
            record(cs, false); min_sm_3d = std::min(min_sm_3d, cs.lam_min_lower); ok_sm_3d &= cs.passed;
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) {
            std::vector<double> H0(d2), H3(d2), Hsum(d4, 0.0);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                H0[r*d+c] = 0.5*(lMH3.PQ[s1][r*d+c] + lMV.PQ[s2][r*d+c]);
                H3[r*d+c] = 0.5*(MH3_QP_top[s2][r*d+c] + lMV.PQ[s1][r*d+c]);
            }
            for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b)
                for (int a2 = 0; a2 < d; ++a2) for (int b2 = 0; b2 < d; ++b2)
                    Hsum[(a*d+b)*d2+(a2*d+b2)] = (b==b2 ? H0[a*d+a2] : 0.0) + (a==a2 ? H3[b*d+b2] : 0.0);
            auto cs = certify_dense_spd("L33D_kQ2d_" + std::to_string(s1)+std::to_string(s2), Hsum, d2, delta_target, true);
            record(cs, false); min_sm_3d = std::min(min_sm_3d, cs.lam_min_lower); ok_sm_3d &= cs.passed;
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H0(d2); double shift = 0.5*(lMH3.QQ[qq_idx(s2,s3)] + lMV.QQ[qq_idx(s1,s3)]);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c)
                H0[r*d+c] = 0.5*(lMH3.PQ[s1][r*d+c] + lMV.PQ[s2][r*d+c]) + (r==c ? shift : 0.0);
            auto cs = certify_dense_spd("L33D_kQ3_" + std::to_string(s1)+std::to_string(s2)+std::to_string(s3), H0, d, delta_target, true);
            record(cs, false); min_sm_3d = std::min(min_sm_3d, cs.lam_min_lower); ok_sm_3d &= cs.passed;
        }
        for (int s0 = 0; s0 < NQ; ++s0) for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            double val = 0.5*(lMH3.QQ[qq_idx(s0,s1)]+lMH3.QQ[qq_idx(s2,s3)]+lMV.QQ[qq_idx(s0,s2)]+lMV.QQ[qq_idx(s1,s3)]);
            BlockCert c; c.name = "L33D_kQ4"; c.dim = 1; c.lam_min_lower = val; c.passed = (val > 0);
            record(c, false); min_sm_3d = std::min(min_sm_3d, val); ok_sm_3d &= c.passed;
        }
        std::cout << "  [" << (ok_sm_3d ? "PASS" : "FAIL") << "] L3_3D k_Q>=2 summary (132 blocks) min_lam_low=" << std::scientific << min_sm_3d << std::endl;

        // --- k_Q = 1 (dim3 = 2,679) for L3_2D and L3_3D ---
        std::cout << "\n[L3_2D & L3_3D k_Q = 1 (dim 2,679)]" << std::endl;
        std::vector<int> map3(d * d * d, -1), kv3; int dim3 = 0;
        for (int b0 = 0; b0 < d; ++b0) for (int b1 = 0; b1 < d; ++b1) for (int b2 = 0; b2 < d; ++b2)
            if (pb.sz[b0] + pb.sz[b1] + pb.sz[b2] == 0) {
                map3[(b0*d+b1)*d+b2] = dim3++;
                kv3.push_back((rdm23_to_sub6[b0]<0)+(rdm23_to_sub6[b1]<0)+(rdm23_to_sub6[b2]<0));
            }
        auto certify_kQ1 = [&](const std::string& label, const std::vector<double>& E0, const std::vector<double>& E1,
                               const std::vector<double>& S0, const std::vector<double>& S1, bool with_w4) {
            std::vector<double> H(static_cast<size_t>(dim3) * dim3, 0.0);
            std::vector<std::array<int, 3>> cfg(dim3);
            for (int b0 = 0; b0 < d; ++b0) for (int b1 = 0; b1 < d; ++b1) for (int b2 = 0; b2 < d; ++b2) {
                int id = map3[(b0*d+b1)*d+b2]; if (id >= 0) cfg[id] = {b0, b1, b2};
            }
            for (int r = 0; r < dim3; ++r) {
                auto [a0, a1, a2] = cfg[r];
                for (int c = 0; c < dim3; ++c) {
                    auto [b0, b1, b2] = cfg[c];
                    double v = 0.0;
                    if (a2 == b2) v += 0.5 * E0[(a0*d+a1)*d2 + (b0*d+b1)];
                    if (a1 == b1) v += 0.5 * E1[(a0*d+a2)*d2 + (b0*d+b2)];
                    if (a0 == b0 && a1 == b1) v += 0.5 * S0[a2*d+b2];
                    if (a0 == b0 && a2 == b2) v += 0.5 * S1[a1*d+b1];
                    if (with_w4 && r == c) v -= (kv3[r] * lwv + lwq);
                    H[static_cast<size_t>(r) * dim3 + c] = v;
                }
            }
            record(certify_dense_spd(label, H, dim3, delta_target));
        };
        for (int q = 0; q < NQ; ++q) {
            certify_kQ1("L3_2D_kQ1_q" + std::to_string(q), lMH2.PP, MH2_V, lMH2.PQ[q], MH2_PQ_V[q], true);
            certify_kQ1("L3_3D_kQ1_q" + std::to_string(q), lMH3.PP, lMV.PP, MH3_PQ_top[q], lMV.PQ[q], false);
        }

        // --- k_Q = 0 (dim4 = 63,349) via exact SU(2) x Z_2(R180 / SwapR180) ---
        std::cout << "\n[L3_2D & L3_3D k_Q = 0 via exact SU(2) x Z_2 (max dim 10,352)]" << std::endl;
        auto m1 = build_rdm23_1body(pb);
        auto pm23 = build_rdm23_pairs(m1);
        int npm = static_cast<int>(pm23.size());
        std::vector<int> map4(d4, -1), kv4; int dim4 = 0;
        std::vector<int> sub6_to_dim4(sub6.st_by_sz[4].size(), -1);
        for (int b0 = 0; b0 < d; ++b0) for (int b1 = 0; b1 < d; ++b1)
        for (int b2 = 0; b2 < d; ++b2) for (int b3 = 0; b3 < d; ++b3)
            if (pb.sz[b0] + pb.sz[b1] + pb.sz[b2] + pb.sz[b3] == 0) {
                int idx = dim4++; map4[(((b0*d+b1)*d+b2)*d+b3)] = idx;
                int kv = (rdm23_to_sub6[b0]<0)+(rdm23_to_sub6[b1]<0)+(rdm23_to_sub6[b2]<0)+(rdm23_to_sub6[b3]<0);
                kv4.push_back(kv);
                if (kv == 0) sub6_to_dim4[sub6.pos_in_sz[((rdm23_to_sub6[b0]*ds+rdm23_to_sub6[b1])*ds+rdm23_to_sub6[b2])*ds+rdm23_to_sub6[b3]]] = idx;
            }
        int zero4 = map4[0];
        auto W4_sz = sub6.expand_sz(lW4S);

        const int edge_u[4] = {0, 2, 0, 1}, edge_v[4] = {1, 3, 2, 3};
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
                    int cfg[4]; cfg[u]=act[a].first; cfg[v]=act[a].second; cfg[ep_pos[0]]=env[b].first; cfg[ep_pos[1]]=env[b].second;
                    emaps4[e].idx_tab[sidx][a * env.size() + b] = map4[(((cfg[0]*d+cfg[1])*d+cfg[2])*d+cfg[3])];
                }
            }
        }

        // Enumerate all (S, par) pairs of (iA, iB)
        std::array<std::array<std::vector<std::pair<int, int>>, 2>, 9> blks4;
        int sum4 = 0;
        for (int iA = 0; iA < npm; ++iA) for (int iB = 0; iB < npm; ++iB) {
            int jA = pm23[iA].J, jB = pm23[iB].J;
            int p_idx = (pm23[iA].par * pm23[iB].par == 1) ? 0 : 1;
            for (int S = std::abs(jA - jB); S <= jA + jB; ++S) { blks4[S][p_idx].emplace_back(iA, iB); sum4++; }
        }
        assert(sum4 == dim4);

        auto certify_L3_kQ0 = [&](const std::string& name_pref, const std::array<const std::vector<double>*, 4>& e_mats,
                                  bool with_w4, bool pair_diag) {
            std::array<std::array<std::vector<double>, 9>, 4> M4_blk;
            for (int e = 0; e < 4; ++e) {
                const auto& Mref = *e_mats[e];
                for (int sidx = 0; sidx < 9; ++sidx) {
                    int na = emaps4[e].n_act[sidx]; M4_blk[e][sidx].resize(na * na);
                    const auto& pc = emaps4[e].pair_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) M4_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * d2 + pc[c]];
                }
            }
            auto mv4_batch = [&](const std::vector<double>& X, std::vector<double>& Y, int nb) {
                Y.assign(static_cast<size_t>(dim4) * nb, 0.0);
                std::array<std::vector<double>, 4> Ye; std::vector<InlineThread> ts;
                for (int e = 0; e < 4; ++e) {
                    Ye[e].assign(static_cast<size_t>(dim4) * nb, 0.0);
                    ts.emplace_back([&, e]() {
                        std::vector<double> Xbuf, Ybuf;
                        for (int sidx = 0; sidx < 9; ++sidx) {
                            int na = emaps4[e].n_act[sidx], ne = emaps4[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                            int cols = ne * nb; const auto& tab = emaps4[e].idx_tab[sidx];
                            Xbuf.resize(static_cast<size_t>(na) * cols); Ybuf.resize(static_cast<size_t>(na) * cols);
                            for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b)
                                std::memcpy(&Xbuf[(static_cast<size_t>(a) * ne + b) * nb], &X[static_cast<size_t>(tab[a * ne + b]) * nb], nb * sizeof(double));
                            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, cols, na, 1.0,
                                        M4_blk[e][sidx].data(), na, Xbuf.data(), cols, 0.0, Ybuf.data(), cols);
                            for (int a = 0; a < na; ++a) for (int b = 0; b < ne; ++b) {
                                double* dst = &Ye[e][static_cast<size_t>(tab[a * ne + b]) * nb];
                                const double* src = &Ybuf[(static_cast<size_t>(a) * ne + b) * nb];
                                for (int k = 0; k < nb; ++k) dst[k] += src[k];
                            }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                Y = std::move(Ye[0]);
                for (int e = 1; e < 4; ++e) cblas_daxpy(static_cast<int>(Y.size()), 1.0, Ye[e].data(), 1, Y.data(), 1);
                if (with_w4) {
                    int dm0 = static_cast<int>(sub6_to_dim4.size());
                    std::vector<double> Xs(static_cast<size_t>(dm0) * nb), Ys(static_cast<size_t>(dm0) * nb, 0.0);
                    for (int i = 0; i < dm0; ++i) std::memcpy(&Xs[static_cast<size_t>(i) * nb], &X[static_cast<size_t>(sub6_to_dim4[i]) * nb], nb * sizeof(double));
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dm0, nb, dm0, -1.0, W4_sz[4].data(), dm0, Xs.data(), nb, 0.0, Ys.data(), nb);
                    for (int i = 0; i < dm0; ++i) {
                        double* dst = &Y[static_cast<size_t>(sub6_to_dim4[i]) * nb];
                        const double* src = &Ys[static_cast<size_t>(i) * nb];
                        for (int k = 0; k < nb; ++k) dst[k] += src[k];
                    }
                    for (int i = 0; i < dim4; ++i) if (kv4[i] > 0) {
                        double c = -kv4[i] * lwv;
                        double* dst = &Y[static_cast<size_t>(i) * nb]; const double* src = &X[static_cast<size_t>(i) * nb];
                        for (int k = 0; k < nb; ++k) dst[k] += c * src[k];
                    }
                }
            };
            for (int S = 0; S <= 8; ++S) for (int p = 0; p < 2; ++p) {
                const auto& lst = blks4[S][p];
                int n = static_cast<int>(lst.size());
                if (n == 0) continue;
                std::vector<double> B(static_cast<size_t>(dim4) * n, 0.0);
                int nt = 8; std::vector<InlineThread> ts; int ch = (n + nt - 1) / nt;
                for (int th = 0; th < nt; ++th) {
                    int lo = th * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, lo, hi]() {
                        for (int col = lo; col < hi; ++col) {
                            auto [iA, iB] = lst[col];
                            const auto& PA = pm23[iA]; const auto& PB = pm23[iB];
                            int jA = PA.J, jB = PB.J;
                            for (int mA = -jA; mA <= jA; ++mA) {
                                int mB = -mA; if (std::abs(mB) > jB) continue;
                                double c = cg_coeff(jA, mA, jB, mB, S, 0); if (std::abs(c) < 1e-15) continue;
                                for (auto [kA, vA] : PA.states[mA + jA].terms) {
                                    int a0 = kA / d, a1 = kA % d; double cvA = c * vA;
                                    for (auto [kB, vB] : PB.states[mB + jB].terms) {
                                        int b0 = kB / d, b1 = kB % d;
                                        int idx = pair_diag ? map4[(((a0*d+b0)*d+b1)*d+a1)] : map4[(((a0*d+a1)*d+b0)*d+b1)];
                                        B[static_cast<size_t>(idx) * n + col] += cvA * vB;
                                    }
                                }
                            }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                std::vector<double> H_blk(static_cast<size_t>(n) * n, 0.0);
                int bs = 256;
                for (int c0 = 0; c0 < n; c0 += bs) {
                    int nb = std::min(bs, n - c0);
                    std::vector<double> Xb(static_cast<size_t>(dim4) * nb), Yb;
                    for (int r = 0; r < dim4; ++r)
                        std::memcpy(&Xb[static_cast<size_t>(r) * nb], &B[static_cast<size_t>(r) * n + c0], nb * sizeof(double));
                    mv4_batch(Xb, Yb, nb);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, nb, dim4, 1.0,
                                B.data(), n, Yb.data(), nb, 0.0, &H_blk[c0], n);
                }
                if (S == 0 && p == 0) {
                    for (int r = 0; r < n; ++r) {
                        double br = B[static_cast<size_t>(zero4) * n + r];
                        if (std::abs(br) > 1e-14)
                            for (int c = 0; c < n; ++c) H_blk[static_cast<size_t>(r) * n + c] += br * B[static_cast<size_t>(zero4) * n + c];
                    }
                }
                record(certify_dense_spd(name_pref + "_S" + std::to_string(S) + (p == 0 ? "p" : "m"), H_blk, n, delta_target));
            }
        };
        certify_L3_kQ0("L3_2D_kQ0", {&lMH2.PP, &lMH2.PP, &MH2_V, &MH2_V}, true, true);
        certify_L3_kQ0("L3_3D_kQ0", {&lMH3.PP, &MH3_top, &lMV.PP, &lMV.PP}, false, false);
    }

    // =========================================================================
    // MODULE 4: L1 (Diamond11_3D, all 5 (Se, n_ud) sectors) via exact SU(2) x D_2
    // =========================================================================
    if (only == "all" || only == "L1") {
        std::cout << "\n[L1 Diamond11_3D via exact SU(2) x D_2 (all 5 (Se, n_ud) sectors)]" << std::endl;
        Dimer9Tree tree9; tree9.init();
        std::array<EnvSpace18, 3> sp_env = {EnvSpace18(0), EnvSpace18(1), EnvSpace18(2)};
        std::array<SquareEmbed, 4> sqs;
        sqs[0].init({{{0,0},{1,0},{2,0},{3,0}}});
        sqs[1].init({{{0,1},{4,1},{5,1},{6,1}}});
        sqs[2].init({{{0,1},{4,0},{7,1},{3,0}}});
        sqs[3].init({{{0,0},{1,1},{8,0},{6,1}}});
        std::array<std::array<Rect6MapEnv, 4>, 3> rects_env;
        for (int Se = 0; Se < 3; ++Se) {
            rects_env[Se][0].init(sp_env[Se], pt12, pt6, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
            rects_env[Se][1].init(sp_env[Se], pt12, pt6, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
            rects_env[Se][2].init(sp_env[Se], pt12, pt6, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
            rects_env[Se][3].init(sp_env[Se], pt12, pt6, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);
        }
        Mat256 H_pt_sq = mat256_sdot(0, 1);
        for (int i = 0; i < 256; ++i) H_pt_sq[i][i] += 0.75;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_pt_sq[i][j] *= 0.25;
        Mat256 H_tri_sq = mat256_zero();
        auto add_sdot = [&](int u, int v, double c) {
            Mat256 m = mat256_sdot(u, v);
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H_tri_sq[i][j] += c * m[i][j];
        };
        add_sdot(1, 2, 0.125); add_sdot(1, 3, 0.125); add_sdot(3, 4, 0.125); add_sdot(3, 5, 0.125);
        add_sdot(4, 6, 0.125); add_sdot(4, 7, 0.125); add_sdot(6, 0, 0.125); add_sdot(6, 1, 0.125);
        std::array<SparseMat256, 3> sm_sq_nud;
        for (int nud = 0; nud <= 2; ++nud) {
            Mat256 M = mat256_zero();
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M[i][j] = H_pt_sq[i][j] + g_test * H_tri_sq[i][j] + lO4ev[i][j]
                        - 0.0625 * lWP[i][j] - 0.125 * lWB[i][j] - 0.25 * lWC[i][j] + nud * lWV[i][j];
            sm_sq_nud[nud] = SparseMat256::from_dense(M);
        }
        Op12 R1_0 = lO6, R1_2 = lO6;
        for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < lO6.blk[pc].size(); ++i) {
            R1_0.blk[pc][i] = +lO6.blk[pc][i] - 0.25 * lW6.blk[pc][i];
            R1_2.blk[pc][i] = -lO6.blk[pc][i] - 0.25 * lW6.blk[pc][i];
        }
        const double h_d11 = (1.0 - lalpha) * h_tot;

        const std::array<std::pair<int, int>, 5> sectors = {{{0,0}, {1,1}, {2,2}, {0,2}, {1,2}}};
        for (auto [Se, nud] : sectors) {
            const auto& sp = sp_env[Se];
            const auto& sm_cur = sm_sq_nud[nud];
            const double const_shift = double(nud) * lcv0, pt0_coeff = -2.0 * lcv0;
            const double c_dim[9] = {0.5 * h_d11, lct1, lct2, lct1, lct1, lct2, lct1, lct2, lct2};
            // Batch matvec for L1 on sp.dim x nb
            auto mv1_batch = [&](const std::vector<double>& X, std::vector<double>& Y, int nb) {
                Y.assign(static_cast<size_t>(sp.dim) * nb, 0.0);
                int nt = 10;
                for (int im = 0; im <= 2 * Se; ++im) {
                    int M_env = im - Se, off = sp.m_offset[im];
                    int n = static_cast<int>(sp.states_m[im].size()), ch = (n + nt - 1) / nt;
                    std::vector<InlineThread> ts;
                    for (int th = 0; th < nt; ++th) {
                        int lo = th * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                        ts.emplace_back([&, im, M_env, off, lo, hi]() {
                            double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                            double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                            for (int k = lo; k < hi; ++k) {
                                uint32_t s = sp.states_m[im][k];
                                double* yk = &Y[static_cast<size_t>(off + k) * nb];
                                const double* xk = &X[static_cast<size_t>(off + k) * nb];
                                for (int b = 0; b < nb; ++b) yk[b] = const_shift * xk[b];
                                for (int q = 0; q < 4; ++q) {
                                    int p = sqs[q].extract(s); uint32_t base = s & sqs[q].mask_clear;
                                    for (const auto& [col, val] : sm_cur.rows[p]) {
                                        const double* x2 = &X[static_cast<size_t>(off + sp.state_to_idx_18[base | sqs[q].scatter[col]]) * nb];
                                        for (int b = 0; b < nb; ++b) yk[b] += val * x2[b];
                                    }
                                }
                                int b0 = s & 1, b1 = (s >> 1) & 1;
                                if (b0 == b1) { for (int b = 0; b < nb; ++b) yk[b] += pt0_coeff * xk[b]; }
                                else {
                                    const double* x2 = &X[static_cast<size_t>(off + sp.state_to_idx_18[s ^ 3u]) * nb];
                                    for (int b = 0; b < nb; ++b) yk[b] += 0.5 * pt0_coeff * (xk[b] + x2[b]);
                                }
                                if (Se > 0) {
                                    for (int did = 0; did < 9; ++did) {
                                        double cc = c_dim[did]; if (std::abs(cc) < 1e-15) continue;
                                        int db0 = (s >> (2*did)) & 1, db1 = (s >> (2*did+1)) & 1;
                                        double tz = (db0 + db1) - 1.0;
                                        if (tz * M_env != 0.0) { double cf = cc * tz * M_env; for (int b = 0; b < nb; ++b) yk[b] += cf * xk[b]; }
                                        uint32_t m0 = 1u << (2*did), m1 = 1u << (2*did+1);
                                        if (c_m > 0) {
                                            int off_m = sp.m_offset[im - 1];
                                            if (!db0) { const double* x2 = &X[static_cast<size_t>(off_m + sp.state_to_idx_18[s | m0]) * nb]; double cf = 0.5*cc*c_m; for (int b=0;b<nb;++b) yk[b] += cf*x2[b]; }
                                            if (!db1) { const double* x2 = &X[static_cast<size_t>(off_m + sp.state_to_idx_18[s | m1]) * nb]; double cf = 0.5*cc*c_m; for (int b=0;b<nb;++b) yk[b] += cf*x2[b]; }
                                        }
                                        if (c_p > 0) {
                                            int off_p = sp.m_offset[im + 1];
                                            if (db0) { const double* x2 = &X[static_cast<size_t>(off_p + sp.state_to_idx_18[s ^ m0]) * nb]; double cf = 0.5*cc*c_p; for (int b=0;b<nb;++b) yk[b] += cf*x2[b]; }
                                            if (db1) { const double* x2 = &X[static_cast<size_t>(off_p + sp.state_to_idx_18[s ^ m1]) * nb]; double cf = 0.5*cc*c_p; for (int b=0;b<nb;++b) yk[b] += cf*x2[b]; }
                                        }
                                    }
                                }
                            }
                        });
                    }
                    for (auto& th : ts) th.join();
                }
                std::vector<double> Xbuf, Ybuf;
                for (int r = 0; r < 4; ++r) {
                    const Op12& op = (r < 2) ? R1_0 : R1_2;
                    for (const auto& sl : rects_env[Se][r].slices) {
                        int cols = sl.ne * nb;
                        Xbuf.resize(static_cast<size_t>(sl.na) * cols); Ybuf.resize(static_cast<size_t>(sl.na) * cols);
                        for (int a = 0; a < sl.na; ++a) for (int e = 0; e < sl.ne; ++e)
                            std::memcpy(&Xbuf[(static_cast<size_t>(a) * sl.ne + e) * nb], &X[static_cast<size_t>(sl.tab[a * sl.ne + e]) * nb], nb * sizeof(double));
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, cols, sl.na, 1.0,
                                    op.blk[sl.pc].data(), sl.na, Xbuf.data(), cols, 0.0, Ybuf.data(), cols);
                        for (int a = 0; a < sl.na; ++a) for (int e = 0; e < sl.ne; ++e) {
                            double* dst = &Y[static_cast<size_t>(sl.tab[a * sl.ne + e]) * nb];
                            const double* src = &Ybuf[(static_cast<size_t>(a) * sl.ne + e) * nb];
                            for (int b = 0; b < nb; ++b) dst[b] += src[b];
                        }
                    }
                }
            };

            std::cout << "\n  --- L1(Se=" << Se << ", n_ud=" << nud << ", dim=" << sp.dim << ") ---" << std::endl;
            int sum_sec_dim = 0;
            for (int Stot = 0; Stot <= 9 + Se; ++Stot) for (int d2 = 0; d2 < 4; ++d2) {
                std::vector<const Dimer9Tree::Triplet9*> items;
                for (int S9 = std::max(0, Stot - Se); S9 <= std::min(9, Stot + Se); ++S9)
                    for (const auto& tr : tree9.mults[S9][d2]) items.push_back(&tr);
                int n = static_cast<int>(items.size());
                if (n == 0) continue;
                sum_sec_dim += n;
                std::vector<double> B(static_cast<size_t>(sp.dim) * n, 0.0);
                int nt = 10; std::vector<InlineThread> ts; int ch = (n + nt - 1) / nt;
                for (int th = 0; th < nt; ++th) {
                    int lo = th * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                    ts.emplace_back([&, lo, hi]() {
                        std::vector<double> colbuf;
                        for (int col = lo; col < hi; ++col) {
                            const auto& tr = *items[col];
                            for (int im = 0; im <= 2 * Se; ++im) {
                                int Me = im - Se, M9 = -Me;
                                double c = cg_coeff(tr.J9, M9, Se, Me, Stot, 0);
                                if (std::abs(c) < 1e-15) continue;
                                int sz_m = static_cast<int>(sp.states_m[im].size()), off = sp.m_offset[im];
                                colbuf.assign(sz_m, 0.0);
                                tree9.add_state_to_env(tr, M9, c, sp, im, colbuf.data());
                                for (int r = 0; r < sz_m; ++r) if (colbuf[r] != 0.0) B[static_cast<size_t>(off + r) * n + col] = colbuf[r];
                            }
                        }
                    });
                }
                for (auto& th : ts) th.join();
                std::vector<double> H_blk(static_cast<size_t>(n) * n, 0.0);
                int bs = 256;
                for (int c0 = 0; c0 < n; c0 += bs) {
                    int nb = std::min(bs, n - c0);
                    std::vector<double> Xb(static_cast<size_t>(sp.dim) * nb), Yb;
                    for (int r = 0; r < sp.dim; ++r)
                        std::memcpy(&Xb[static_cast<size_t>(r) * nb], &B[static_cast<size_t>(r) * n + c0], nb * sizeof(double));
                    mv1_batch(Xb, Yb, nb);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, nb, sp.dim, 1.0,
                                B.data(), n, Yb.data(), nb, 0.0, &H_blk[c0], n);
                }
                // Project out |Phi_D> in (Se=0, n_ud=0, Stot=0)
                if (Se == 0 && nud == 0 && Stot == 0) {
                    std::vector<double> phi_b(n, 0.0);
                    cblas_dgemv(CblasRowMajor, CblasTrans, sp.dim, n, 1.0, B.data(), n, sp.phi_d.data(), 1, 0.0, phi_b.data(), 1);
                    double pn2 = cblas_ddot(n, phi_b.data(), 1, phi_b.data(), 1);
                    if (pn2 > 0.5)
                        for (int r = 0; r < n; ++r) for (int c = 0; c < n; ++c)
                            H_blk[static_cast<size_t>(r) * n + c] += phi_b[r] * phi_b[c];
                }
                std::string bname = "L1_S" + std::to_string(Se) + "n" + std::to_string(nud) + "_J" + std::to_string(Stot) + "d" + std::to_string(d2);
                record(certify_dense_spd(bname, H_blk, n, delta_target), n >= 500 || !all_ok);
            }
            assert(sum_sec_dim == sp.dim);
        }
    }

    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "\n========================================================================" << std::endl;
    std::cout << "SUMMARY (mode=" << only << "): " << passed_blocks << "/" << total_blocks
              << " blocks PASSED | global_min_lam_low = " << std::scientific << std::setprecision(4) << global_min_low
              << " | elapsed = " << std::fixed << std::setprecision(2) << el << "s" << std::endl;
    std::cout << "========================================================================" << std::endl;
    return all_ok ? 0 : 1;
}
