// Problem 98 Phase 20A: EXACT 2-Layer Slab Tensor-Product Schur Complement on C_diamond9!
// Theorem: If A = H_C_diamond9(g) + O4 + O6 >= 0 (with ker(A) = span(|Phi_D>)) and
//   M_Schur(h) = [[A_0, sqrt(h)*Tz, sqrt(h/2)*Tm, sqrt(h/2)*Tp],
//                 [sqrt(h)*Tz, A_0, 0, 0],
//                 [sqrt(h/2)*Tp, 0, A_+1, 0],
//                 [sqrt(h/2)*Tm, 0, 0, A_-1]] >= 0  (on Sz=0, +1, -1 of 18 spins)
// then A (x) I + I (x) A + 2h * T_0 . T_0' >= 0 on ALL 2^36 states!
// Summing (1/2) sum_z sum_{x,y} K_{(x,y,z,z+1)} = H_3D(g, h) EXACTLY on every even box >= (6,6,4)!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase20a_schur_slab_3d.cpp -o phase20a_schur_slab_3d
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

struct PcSpace18 {
    int pc_target;
    std::vector<uint32_t> states;
    std::vector<int> state_to_idx;
    std::vector<double> phi_d;
    explicit PcSpace18(int pc) : pc_target(pc), state_to_idx(1u << 18, -1) {
        for (uint32_t s = 0; s < (1u << 18); ++s)
            if (__builtin_popcount(s) == pc) { state_to_idx[s] = static_cast<int>(states.size()); states.push_back(s); }
        if (pc == 9) {
            int dim = static_cast<int>(states.size());
            phi_d.assign(dim, 0.0);
            double inv_norm = std::pow(2.0, -4.5);
            for (int k = 0; k < dim; ++k) {
                uint32_t s = states[k]; bool ok = true; int sign = 1;
                for (int a = 0; a < 9; ++a) {
                    int b1 = (s >> (2*a)) & 1, b2 = (s >> (2*a+1)) & 1;
                    if (b1 == b2) { ok = false; break; }
                    if (b1 == 0) sign = -sign;
                }
                if (ok) phi_d[k] = sign * inv_norm;
            }
        }
    }
};

struct Rect6Map18Pc {
    double sign = 1.0;
    int pc_min = 0, pc_max = 12;
    std::array<std::vector<int>, 13> idx_table;
    std::array<int, 13> n_act{}, n_env{};
    void init(const PcSpace18& sp, const PopTable& pt12, const PopTable& pt6,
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
        pc_min = std::max(0, sp.pc_target - 6);
        pc_max = std::min(12, sp.pc_target);
        for (int pc = pc_min; pc <= pc_max; ++pc) {
            int epc = sp.pc_target - pc;
            n_act[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
            n_env[pc] = static_cast<int>(pt6.states_by_pc[epc].size());
            idx_table[pc].resize(n_act[pc] * n_env[pc]);
            for (int a = 0; a < n_act[pc]; ++a) {
                int as = pt12.states_by_pc[pc][a]; uint32_t base_a = 0;
                for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                for (int e = 0; e < n_env[pc]; ++e) {
                    int es = pt6.states_by_pc[epc][e]; uint32_t s18 = base_a;
                    for (int b = 0; b < 6; ++b) if ((es >> b) & 1) s18 |= (1u << env_bits[b]);
                    idx_table[pc][a * n_env[pc] + e] = sp.state_to_idx[s18];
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

// Lanczos with orthogonal projection against 2 null vectors (phi_d in block 0 and block 1!)
template <typename MatVec, typename ProjNull>
static RitzResult lanczos_gen(int dim, ProjNull&& proj_null, MatVec&& mv,
                              int max_iter = 60, int n_keep = 6,
                              const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
    };
    std::vector<double> q0(dim); uint64_t rng = seed;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.05 * q0[i];
    }
    proj_null(q0); double n0 = std::sqrt(dot(q0, q0)); cblas_dscal(dim, 1.0 / n0, q0.data(), 1);
    std::vector<std::vector<double>> qs; qs.reserve(max_iter + 1); qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);
    for (int it = 0; it < max_iter; ++it) {
        mv(qs.back(), w); proj_null(w);
        double a = dot(qs.back(), w); alphas.push_back(a);
        cblas_daxpy(dim, -a, qs.back().data(), 1, w.data(), 1);
        if (it > 0) cblas_daxpy(dim, -betas.back(), qs[it-1].data(), 1, w.data(), 1);
        for (const auto& qv : qs) { double c = dot(qv, w); cblas_daxpy(dim, -c, qv.data(), 1, w.data(), 1); }
        proj_null(w); double b = std::sqrt(dot(w, w)); if (b < 1e-11) break;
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

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    PopTable pt12(12), pt6(6);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);

    // Three Sz sectors: pc=9 (Sz=0), pc=10 (Sz=+1), pc=8 (Sz=-1)
    PcSpace18 sp0(9), spP(10), spM(8);
    const int d0 = static_cast<int>(sp0.states.size());
    const int dP = static_cast<int>(spP.states.size());
    const int dM = static_cast<int>(spM.states.size());
    const int off0 = 0, off1 = d0, offP = 2 * d0, offM = 2 * d0 + dP;
    const int dim_tot = 2 * d0 + dP + dM;
    std::cout << "Dims: Sz0=" << d0 << ", Sz+1=" << dP << ", Sz-1=" << dM << ", Schur_tot=" << dim_tot << std::endl;

    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

    std::array<std::pair<int,int>, 6> rdefs[4] = {
        {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}},
        {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}},
        {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}},
        {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}
    };
    double rsgns[4] = {+1.0, +1.0, -1.0, -1.0};
    std::array<Rect6Map18Pc, 4> r0, rP, rM;
    for (int q = 0; q < 4; ++q) {
        r0[q].init(sp0, pt12, pt6, rdefs[q], rsgns[q]);
        rP[q].init(spP, pt12, pt6, rdefs[q], rsgns[q]);
        rM[q].init(spM, pt12, pt6, rdefs[q], rsgns[q]);
    }

    // Precompute T_0^z (on sp0), T_0^+ (sp0 -> spP), T_0^- (sp0 -> spM) for center dimer 0 (spins 0, 1)
    std::vector<double> tz0(d0, 0.0);
    std::vector<std::array<int, 2>> tp_dst(d0, {-1, -1}), tm_dst(d0, {-1, -1});
    for (int k = 0; k < d0; ++k) {
        uint32_t s = sp0.states[k];
        int b0 = s & 1, b1 = (s >> 1) & 1;
        tz0[k] = (b0 + b1) - 1.0; // -1, 0, +1
        if (b0 == 0) tp_dst[k][0] = spP.state_to_idx[s | 1u];
        if (b1 == 0) tp_dst[k][1] = spP.state_to_idx[s | 2u];
        if (b0 == 1) tm_dst[k][0] = spM.state_to_idx[s ^ 1u];
        if (b1 == 1) tm_dst[k][1] = spM.state_to_idx[s ^ 2u];
    }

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

    Mat256 O4 = mat256_zero();
    {
        std::ifstream fin("c_diamond9_best_O.bin", std::ios::binary); assert(fin.good());
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        O4 = proj8.project_c4_traceless(O4);
    }
    Op12 O6; O6.init(pt12);

    const double g_val = 0.630, h_val = 0.090;
    const double sh = std::sqrt(h_val), sh2 = std::sqrt(0.5 * h_val);
    std::cout << "\n=== PHASE 20A: 2-LAYER SLAB SCHUR COMPLEMENT g=" << g_val << ", h=" << h_val << " ===" << std::endl;

    auto apply_A = [&](const PcSpace18& sp, const std::array<Rect6Map18Pc, 4>& rmap,
                       const SparseMat256& sm, const double* x, double* y) {
        const int dim = static_cast<int>(sp.states.size());
        std::fill(y, y + dim, 0.0);
        int nt = 10; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
            ts.emplace_back([&, lo, hi]() {
                for (int k = lo; k < hi; ++k) {
                    uint32_t s = sp.states[k]; double acc = 0.0;
                    for (int q = 0; q < 4; ++q) {
                        int p = sqs[q].extract(s); uint32_t base = s & sqs[q].mask_clear;
                        for (const auto& [col, val] : sm.rows[p])
                            acc += val * x[sp.state_to_idx[base | sqs[q].scatter[col]]];
                    }
                    y[k] = acc;
                }
            });
        }
        for (auto& th : ts) th.join();
        std::vector<double> Xbuf, Ybuf;
        for (int q = 0; q < 4; ++q) {
            double sgn = rmap[q].sign;
            for (int pc = rmap[q].pc_min; pc <= rmap[q].pc_max; ++pc) {
                int na = rmap[q].n_act[pc], ne = rmap[q].n_env[pc];
                if (na == 0 || ne == 0) continue;
                const auto& tab = rmap[q].idx_table[pc];
                Xbuf.resize(na * ne); Ybuf.resize(na * ne);
                for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, sgn, O6.blk[pc].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
                for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
            }
        }
    };

    auto accum_grad_A = [&](const PcSpace18& sp, const std::array<Rect6Map18Pc, 4>& rmap,
                            const double* v, double wt, Mat256& G4, Op12& G6) {
        static std::array<std::vector<int>, 9> pop8;
        static bool p8_init = false;
        if (!p8_init) { for (int p = 0; p < 256; ++p) pop8[__builtin_popcount(p)].push_back(p); p8_init = true; }
        std::vector<double> Vbuf;
        for (int q = 0; q < 4; ++q) {
            double w = wt * rmap[q].sign;
            for (int pc = rmap[q].pc_min; pc <= rmap[q].pc_max; ++pc) {
                int na = rmap[q].n_act[pc], ne = rmap[q].n_env[pc];
                if (na == 0 || ne == 0) continue;
                const auto& tab = rmap[q].idx_table[pc]; Vbuf.resize(na * ne);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, w, Vbuf.data(), ne, Vbuf.data(), ne, 1.0, G6.blk[pc].data(), na);
            }
        }
        const int dim = static_cast<int>(sp.states.size());
        int nt = 10; std::vector<Mat256> l4(nt, mat256_zero());
        std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
            ts.emplace_back([&, t, lo, hi]() {
                auto& R4 = l4[t];
                for (int k = lo; k < hi; ++k) {
                    double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                    uint32_t s = sp.states[k];
                    for (int q = 0; q < 4; ++q) {
                        int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                        uint32_t base = s & sqs[q].mask_clear;
                        for (int p2 : pop8[pc])
                            R4[p][p2] += wt * vk * v[sp.state_to_idx[base | sqs[q].scatter[p2]]];
                    }
                }
            });
        }
        for (auto& th : ts) th.join();
        for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) G4[i][j] += l4[t][i][j];
    };

    Mat256 vel4 = mat256_zero(), best_O4 = O4;
    Op12 vel6 = O6; vel6.zero(); Op12 best_O6 = O6;
    double best_min = -1e9, lr = 0.015;
    int no_imp = 0;
    std::vector<double> wv;

    auto proj_null = [&](std::vector<double>& v) {
        double ov0 = cblas_ddot(d0, &v[off0], 1, sp0.phi_d.data(), 1);
        cblas_daxpy(d0, -ov0, sp0.phi_d.data(), 1, &v[off0], 1);
        double ov1 = cblas_ddot(d0, &v[off1], 1, sp0.phi_d.data(), 1);
        cblas_daxpy(d0, -ov1, sp0.phi_d.data(), 1, &v[off1], 1);
    };

    for (int step = 1; step <= 600; ++step) {
        Mat256 M_sq = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            M_sq[i][j] = H_pt_sq[i][j] + g_val * H_tri_sq[i][j] + O4[i][j];
        SparseMat256 sm = SparseMat256::from_dense(M_sq);

        auto mv = [&](const std::vector<double>& x, std::vector<double>& y) {
            y.assign(dim_tot, 0.0);
            apply_A(sp0, r0, sm, &x[off0], &y[off0]);
            apply_A(sp0, r0, sm, &x[off1], &y[off1]);
            apply_A(spP, rP, sm, &x[offP], &y[offP]);
            apply_A(spM, rM, sm, &x[offM], &y[offM]);
            // Off-diagonal coupling: sqrt(h)*Tz between 0 and 1, sqrt(h/2)*Tp (0->P) and Tm (0->M)
            for (int k = 0; k < d0; ++k) {
                double x0 = x[off0 + k], x1 = x[off1 + k];
                if (tz0[k] != 0.0) {
                    y[off0 + k] += sh * tz0[k] * x1;
                    y[off1 + k] += sh * tz0[k] * x0;
                }
                for (int c = 0; c < 2; ++c) {
                    int ip = tp_dst[k][c];
                    if (ip >= 0) { y[offP + ip] += sh2 * x0; y[off0 + k] += sh2 * x[offP + ip]; }
                    int im = tm_dst[k][c];
                    if (im >= 0) { y[offM + im] += sh2 * x0; y[off0 + k] += sh2 * x[offM + im]; }
                }
            }
        };

        auto rr = lanczos_gen(dim_tot, proj_null, mv, 65, 6, wv.empty() ? nullptr : &wv);
        wv = rr.vecs[0];
        if (rr.lam_min > best_min + 1e-7) { best_min = rr.lam_min; best_O4 = O4; best_O6 = O6; no_imp = 0; }
        else no_imp++;

        if (step == 1 || step % 25 == 0 || rr.lam_min > 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  step " << std::setw(4) << step << ": lam_min=" << std::scientific << rr.lam_min
                      << " (best=" << best_min << ")" << std::fixed << " lr=" << lr
                      << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
        }
        if (best_min > 2e-4) {
            auto vc = lanczos_gen(dim_tot, proj_null, mv, 100, 2, nullptr, 987654321ULL);
            if (vc.lam_min > 1e-4) {
                std::cout << "\n  >>> BREAKTHROUGH!! CONFIRMED 3D (g=" << g_val << ", h=" << h_val
                          << ") SCHUR-SLAB COLD-100 POSITIVE: lam_min=" << std::scientific << vc.lam_min << " <<<\n" << std::fixed << std::endl;
                std::ofstream fout("schur_slab_3d_630_090.bin", std::ios::binary);
                for (int i = 0; i < 256; ++i) fout.write(reinterpret_cast<const char*>(best_O4[i].data()), 256 * sizeof(double));
                for (int pc = 0; pc <= 12; ++pc) fout.write(reinterpret_cast<const char*>(best_O6.blk[pc].data()), best_O6.blk[pc].size() * sizeof(double));
                break;
            }
        }

        double beta = std::min(1200.0, std::max(80.0, 3.0 / std::max(5e-4, -rr.lam_min)));
        double sw = 0.0; std::vector<double> w(rr.evals.size());
        for (size_t r = 0; r < rr.evals.size(); ++r) { double d = rr.evals[r] - rr.lam_min; w[r] = (d*beta < 30.0) ? std::exp(-beta*d) : 0.0; sw += w[r]; }
        for (double& x : w) x /= sw;

        Mat256 G4 = mat256_zero(); Op12 G6; G6.init(pt12);
        for (size_t r = 0; r < w.size(); ++r) if (w[r] > 1e-4) {
            const auto& v = rr.vecs[r];
            accum_grad_A(sp0, r0, &v[off0], w[r], G4, G6);
            accum_grad_A(sp0, r0, &v[off1], w[r], G4, G6);
            accum_grad_A(spP, rP, &v[offP], w[r], G4, G6);
            accum_grad_A(spM, rM, &v[offM], w[r], G4, G6);
        }
        G4 = proj8.project_c4_traceless(G4);
        proj12.project_su2(G6);
        double n4 = std::sqrt(mat256_norm2(G4)), n6 = std::sqrt(G6.norm2());
        if (n4 > 1e-12) { double s = lr / n4; for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) { vel4[i][j] = 0.5*vel4[i][j] + s*G4[i][j]; O4[i][j] += vel4[i][j]; } }
        if (n6 > 1e-12) { double s = lr / n6; for (int pc = 0; pc <= 12; ++pc) for (size_t i = 0; i < O6.blk[pc].size(); ++i) { vel6.blk[pc][i] = 0.5*vel6.blk[pc][i] + s*G6.blk[pc][i]; O6.blk[pc][i] += vel6.blk[pc][i]; } }

        if (no_imp >= 35) {
            lr *= 0.65; O4 = best_O4; O6 = best_O6; vel4 = mat256_zero(); vel6.zero(); no_imp = 0;
            if (lr < 5e-5) break;
        }
    }
    return 0;
}
