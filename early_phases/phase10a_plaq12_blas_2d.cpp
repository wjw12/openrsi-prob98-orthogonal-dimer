// Problem 98 Phase 10A: BLAS-accelerated 2D Plaq12 (12 dimers = 24 spins, dim_Sz0 = 2,704,156)
// with BOTH FULL 5-square 4-dimer gauge O4 AND FULL 4-rectangle 6-dimer gauge O6 (+W +E -S -N = 0)!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase10a_plaq12_blas_2d.cpp -o phase10a_plaq12_blas_2d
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
#include <vector>

struct PopTable {
    int n_bits;
    std::vector<std::vector<int>> states_by_pc;
    explicit PopTable(int nb) : n_bits(nb), states_by_pc(nb + 1) {
        for (int s = 0; s < (1 << nb); ++s) states_by_pc[__builtin_popcount(s)].push_back(s);
    }
};

struct Op8 {
    std::array<std::vector<double>, 9> blk;
    std::array<int, 9> dim{};
    void init(const PopTable& pt8) {
        for (int pc = 0; pc <= 8; ++pc) {
            dim[pc] = static_cast<int>(pt8.states_by_pc[pc].size());
            blk[pc].assign(dim[pc] * dim[pc], 0.0);
        }
    }
    void zero() { for (int pc = 0; pc <= 8; ++pc) std::fill(blk[pc].begin(), blk[pc].end(), 0.0); }
    double norm2() const {
        double s = 0.0;
        for (int pc = 0; pc <= 8; ++pc) for (double v : blk[pc]) s += v * v;
        return s;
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

struct SU2Projector8Fast {
    std::array<int, 5> mults = {14, 28, 20, 7, 1};
    std::array<std::vector<std::vector<double>>, 5> U; // U[S][M+S] is mults[S] x dim_pc[M+4]
    std::array<int, 9> dim_pc{};
    void load(const std::string& path, const PopTable& pt8) {
        for (int pc = 0; pc <= 8; ++pc) dim_pc[pc] = static_cast<int>(pt8.states_by_pc[pc].size());
        std::vector<double> full(256 * 256);
        std::ifstream fin(path, std::ios::binary); assert(fin.good());
        fin.read(reinterpret_cast<char*>(full.data()), 256 * 256 * sizeof(double));
        int pos = 0;
        for (int S = 0; S <= 4; ++S) {
            U[S].resize(2 * S + 1);
            for (int M = -S; M <= S; ++M) {
                int pc = M + 4, cols = dim_pc[pc];
                U[S][M + S].resize(mults[S] * cols);
                for (int a = 0; a < mults[S]; ++a)
                    for (int c = 0; c < cols; ++c)
                        U[S][M + S][a * cols + c] = full[(pos + a) * 256 + pt8.states_by_pc[pc][c]];
                pos += mults[S];
            }
        }
    }
    void project_su2(Op8& op) const {
        for (int pc = 0; pc <= 8; ++pc) {
            int d = dim_pc[pc]; auto& B = op.blk[pc];
            for (int i = 0; i < d; ++i) for (int j = i + 1; j < d; ++j) {
                double v = 0.5 * (B[i * d + j] + B[j * d + i]); B[i * d + j] = B[j * d + i] = v;
            }
        }
        std::array<std::vector<double>, 9> out;
        for (int pc = 0; pc <= 8; ++pc) out[pc].assign(dim_pc[pc] * dim_pc[pc], 0.0);
        std::vector<double> tmp, OS;
        for (int S = 0; S <= 4; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
            OS.assign(mult * mult, 0.0);
            for (int M = -S; M <= S; ++M) {
                int pc = M + 4, d = dim_pc[pc];
                const double* Usm = U[S][M + S].data();
                tmp.resize(mult * d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, d, 1.0, Usm, d, op.blk[pc].data(), d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, d, 1.0 / nM, tmp.data(), d, Usm, d, 1.0, OS.data(), mult);
            }
            for (int i = 0; i < mult; ++i) for (int j = i + 1; j < mult; ++j) {
                double v = 0.5 * (OS[i * mult + j] + OS[j * mult + i]); OS[i * mult + j] = OS[j * mult + i] = v;
            }
            if (S == 0) for (int i = 0; i < mult; ++i) OS[i] = OS[i * mult] = 0.0;
            for (int M = -S; M <= S; ++M) {
                int pc = M + 4, d = dim_pc[pc];
                const double* Usm = U[S][M + S].data();
                tmp.resize(mult * d);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mult, d, mult, 1.0, OS.data(), mult, Usm, d, 0.0, tmp.data(), d);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, mult, 1.0, Usm, d, tmp.data(), d, 1.0, out[pc].data(), d);
            }
        }
        op.blk = std::move(out);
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
                double v = 0.5 * (OS[i * mult + j] + OS[j * mult + i]); OS[i * mult + j] = OS[j * mult + i] = v;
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

struct Sq4Map24 {
    std::array<std::vector<int>, 9> idx_table;
    std::array<int, 9> n_act{}, n_env{};
    void init(const Sz0Space& sp24, const PopTable& pt8, const PopTable& pt16,
              const std::array<std::pair<int, int>, 4>& sq) {
        std::array<int, 8> act_bits{};
        std::array<bool, 24> used{}; used.fill(false);
        for (int d = 0; d < 4; ++d) {
            int id = sq[d].first, fl = sq[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0);
            act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::array<int, 16> env_bits{};
        int ep = 0;
        for (int b = 0; b < 24; ++b) if (!used[b]) env_bits[ep++] = b;
        for (int pc = 0; pc <= 8; ++pc) {
            int epc = 12 - pc;
            n_act[pc] = static_cast<int>(pt8.states_by_pc[pc].size());
            n_env[pc] = static_cast<int>(pt16.states_by_pc[epc].size());
            idx_table[pc].resize(n_act[pc] * n_env[pc]);
            for (int a = 0; a < n_act[pc]; ++a) {
                int as = pt8.states_by_pc[pc][a];
                uint32_t base_a = 0;
                for (int b = 0; b < 8; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                for (int e = 0; e < n_env[pc]; ++e) {
                    int es = pt16.states_by_pc[epc][e];
                    uint32_t s24 = base_a;
                    for (int b = 0; b < 16; ++b) if ((es >> b) & 1) s24 |= (1u << env_bits[b]);
                    idx_table[pc][a * n_env[pc] + e] = sp24.state_to_idx[s24];
                }
            }
        }
    }
};

struct Rect6Map24 {
    double sign = 1.0;
    std::array<std::vector<int>, 13> idx_table;
    std::array<int, 13> n_act{}, n_env{};
    void init(const Sz0Space& sp24, const PopTable& pt12,
              const std::array<std::pair<int, int>, 6>& rect, double sgn) {
        sign = sgn;
        std::array<int, 12> act_bits{};
        std::array<bool, 24> used{}; used.fill(false);
        for (int d = 0; d < 6; ++d) {
            int id = rect[d].first, fl = rect[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0);
            act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::array<int, 12> env_bits{};
        int ep = 0;
        for (int b = 0; b < 24; ++b) if (!used[b]) env_bits[ep++] = b;
        for (int pc = 0; pc <= 12; ++pc) {
            int epc = 12 - pc;
            n_act[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
            n_env[pc] = static_cast<int>(pt12.states_by_pc[epc].size());
            idx_table[pc].resize(n_act[pc] * n_env[pc]);
            for (int a = 0; a < n_act[pc]; ++a) {
                int as = pt12.states_by_pc[pc][a];
                uint32_t base_a = 0;
                for (int b = 0; b < 12; ++b) if ((as >> b) & 1) base_a |= (1u << act_bits[b]);
                for (int e = 0; e < n_env[pc]; ++e) {
                    int es = pt12.states_by_pc[epc][e];
                    uint32_t s24 = base_a;
                    for (int b = 0; b < 12; ++b) if ((es >> b) & 1) s24 |= (1u << env_bits[b]);
                    idx_table[pc][a * n_env[pc] + e] = sp24.state_to_idx[s24];
                }
            }
        }
    }
};

static Op8 make_op8_sdot(const PopTable& pt8, int u, int v) {
    Op8 op; op.init(pt8);
    int mu = 1 << u, mv = 1 << v, muv = mu | mv;
    for (int pc = 0; pc <= 8; ++pc) {
        int d = op.dim[pc];
        const auto& st = pt8.states_by_pc[pc];
        for (int i = 0; i < d; ++i) {
            int s = st[i];
            bool bu = (s & mu) != 0, bv = (s & mv) != 0;
            if (bu == bv) op.blk[pc][i * d + i] = 0.25;
            else {
                op.blk[pc][i * d + i] = -0.25;
                int s2 = s ^ muv;
                int j = static_cast<int>(std::lower_bound(st.begin(), st.end(), s2) - st.begin());
                op.blk[pc][j * d + i] = 0.5;
            }
        }
    }
    return op;
}

static void apply_plaq12(const std::array<Sq4Map24, 5>& sqs, const std::array<Op8, 5>& M4,
                         const std::array<Rect6Map24, 4>& rects, const Op12& O6,
                         const std::vector<double>& x, std::vector<double>& y) {
    y.assign(x.size(), 0.0);
    std::vector<double> Xbuf, Ybuf;
    for (int q = 0; q < 5; ++q) {
        for (int pc = 0; pc <= 8; ++pc) {
            int na = sqs[q].n_act[pc], ne = sqs[q].n_env[pc];
            const auto& tab = sqs[q].idx_table[pc];
            Xbuf.resize(na * ne); Ybuf.resize(na * ne);
            for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, M4[q].blk[pc].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
            for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
        }
    }
    for (int r = 0; r < 4; ++r) {
        double sgn = rects[r].sign;
        for (int pc = 0; pc <= 12; ++pc) {
            int na = rects[r].n_act[pc], ne = rects[r].n_env[pc];
            const auto& tab = rects[r].idx_table[pc];
            Xbuf.resize(na * ne); Ybuf.resize(na * ne);
            for (int i = 0; i < na * ne; ++i) Xbuf[i] = x[tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, sgn, O6.blk[pc].data(), na, Xbuf.data(), ne, 0.0, Ybuf.data(), ne);
            for (int i = 0; i < na * ne; ++i) y[tab[i]] += Ybuf[i];
        }
    }
}

static void partial_trace_plaq12(const std::array<Sq4Map24, 5>& sqs, const std::array<Rect6Map24, 4>& rects,
                                 const std::vector<double>& v, double weight,
                                 std::array<Op8, 5>& G4, Op12& G6) {
    std::vector<double> Vbuf;
    for (int q = 0; q < 5; ++q) {
        for (int pc = 0; pc <= 8; ++pc) {
            int na = sqs[q].n_act[pc], ne = sqs[q].n_env[pc];
            const auto& tab = sqs[q].idx_table[pc];
            Vbuf.resize(na * ne);
            for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, weight, Vbuf.data(), ne, Vbuf.data(), ne, 1.0, G4[q].blk[pc].data(), na);
        }
    }
    for (int r = 0; r < 4; ++r) {
        double w = weight * rects[r].sign;
        for (int pc = 0; pc <= 12; ++pc) {
            int na = rects[r].n_act[pc], ne = rects[r].n_env[pc];
            const auto& tab = rects[r].idx_table[pc];
            Vbuf.resize(na * ne);
            for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, w, Vbuf.data(), ne, Vbuf.data(), ne, 1.0, G6.blk[pc].data(), na);
        }
    }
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

static RitzResult lanczos_p12(const Sz0Space& sp24, const std::array<Sq4Map24, 5>& sqs, const std::array<Op8, 5>& M4,
                              const std::array<Rect6Map24, 4>& rects, const Op12& O6,
                              int max_iter = 45, int n_keep = 5,
                              const std::vector<double>* warm_v0 = nullptr, uint64_t seed = 31415926535ULL) {
    const int dim = static_cast<int>(sp24.states.size());
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
    };
    std::vector<double> q0(dim);
    uint64_t rng = seed;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
        if (warm_v0) q0[i] = (*warm_v0)[i] + 0.04 * q0[i];
    }
    double ov0 = dot(q0, sp24.phi_d);
    cblas_daxpy(dim, -ov0, sp24.phi_d.data(), 1, q0.data(), 1);
    double n0 = std::sqrt(dot(q0, q0));
    cblas_dscal(dim, 1.0 / n0, q0.data(), 1);

    std::vector<std::vector<double>> qs; qs.reserve(max_iter + 1); qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);
    for (int it = 0; it < max_iter; ++it) {
        apply_plaq12(sqs, M4, rects, O6, qs.back(), w);
        double ovd = dot(w, sp24.phi_d);
        cblas_daxpy(dim, -ovd, sp24.phi_d.data(), 1, w.data(), 1);
        double a = dot(qs.back(), w); alphas.push_back(a);
        cblas_daxpy(dim, -a, qs.back().data(), 1, w.data(), 1);
        if (it > 0) cblas_daxpy(dim, -betas.back(), qs[it-1].data(), 1, w.data(), 1);
        for (const auto& qv : qs) { double c = dot(qv, w); cblas_daxpy(dim, -c, qv.data(), 1, w.data(), 1); }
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

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    PopTable pt8(8), pt12(12), pt16(16);
    SU2Projector8Fast proj8; proj8.load("su2_8spin_U.bin", pt8);
    SU2Projector12 proj12;   proj12.load("su2_12spin.bin", pt12);
    Sz0Space sp24(24);

    std::array<Sq4Map24, 5> sqs;
    sqs[0].init(sp24, pt8, pt16, {{{0,0},{1,0},{2,0},{3,0}}});
    sqs[1].init(sp24, pt8, pt16, {{{4,1},{1,0},{2,1},{5,0}}});
    sqs[2].init(sp24, pt8, pt16, {{{0,1},{6,0},{7,1},{3,0}}});
    sqs[3].init(sp24, pt8, pt16, {{{2,1},{3,0},{8,1},{9,0}}});
    sqs[4].init(sp24, pt8, pt16, {{{10,1},{11,0},{0,1},{1,0}}});

    // Verified C4-antisymmetric 6-dimer 2x3 frames (+W +E -S -N = 0 across even/odd Plaq12!)
    std::array<Rect6Map24, 4> rects;
    rects[0].init(sp24, pt12, {{{6,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);   // R_W
    rects[1].init(sp24, pt12, {{{3,1},{2,0},{5,1},{0,0},{1,1},{4,0}}}, +1.0);   // R_E
    rects[2].init(sp24, pt12, {{{10,1},{1,0},{2,1},{11,0},{0,1},{3,0}}}, -1.0); // R_S
    rects[3].init(sp24, pt12, {{{0,0},{3,0},{8,0},{1,0},{2,0},{9,0}}}, -1.0);   // R_N
    std::cout << "Built Plaq12 BLAS maps in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s" << std::endl;

    Op8 H_pt_q0; H_pt_q0.init(pt8);
    for (int d = 0; d < 4; ++d) {
        Op8 pt = make_op8_sdot(pt8, 2*d, 2*d+1);
        for (int pc = 0; pc <= 8; ++pc) {
            int n = pt.dim[pc];
            for (int i = 0; i < n; ++i) pt.blk[pc][i * n + i] += 0.75;
            for (size_t i = 0; i < pt.blk[pc].size(); ++i) H_pt_q0.blk[pc][i] += 0.25 * pt.blk[pc][i];
        }
    }
    Op8 H_tri_sq; H_tri_sq.init(pt8);
    auto add_sd = [&](int u, int v, double c) {
        Op8 m = make_op8_sdot(pt8, u, v);
        for (int pc = 0; pc <= 8; ++pc)
            for (size_t i = 0; i < m.blk[pc].size(); ++i) H_tri_sq.blk[pc][i] += c * m.blk[pc][i];
    };
    add_sd(1,2,0.1); add_sd(1,3,0.1); add_sd(3,4,0.1); add_sd(3,5,0.1);
    add_sd(4,6,0.1); add_sd(4,7,0.1); add_sd(6,0,0.1); add_sd(6,1,0.1);

    std::array<Op8, 5> O4;
    for (int q = 0; q < 5; ++q) O4[q].init(pt8);
    for (int pc = 0; pc <= 8; ++pc)
        for (size_t i = 0; i < H_pt_q0.blk[pc].size(); ++i) {
            O4[0].blk[pc][i] = -0.8 * H_pt_q0.blk[pc][i];
            for (int q = 1; q < 5; ++q) O4[q].blk[pc][i] = 0.2 * H_pt_q0.blk[pc][i];
        }
    Op12 O6; O6.init(pt12);

    for (double g_test : {0.640, 0.650, 0.655, 0.660}) {
        std::cout << "\n=== PHASE 10A (2D Plaq12 BLAS + O4 + O6) g = " << g_test << " ===" << std::endl;
        std::array<Op8, 5> vel4 = O4, best_O4 = O4;
        for (int q = 0; q < 5; ++q) vel4[q].zero();
        Op12 vel6 = O6, best_O6 = O6; vel6.zero();
        std::vector<double> warm_v0;
        double best_lam = -1e9, step_scale = 0.5;
        int no_imp = 0;

        for (int step = 1; step <= 45; ++step) {
            std::array<Op8, 5> M4;
            for (int q = 0; q < 5; ++q) {
                M4[q].init(pt8);
                for (int pc = 0; pc <= 8; ++pc)
                    for (size_t i = 0; i < M4[q].blk[pc].size(); ++i)
                        M4[q].blk[pc][i] = (q == 0 ? H_pt_q0.blk[pc][i] : 0.0) + g_test * H_tri_sq.blk[pc][i] + O4[q].blk[pc][i];
            }
            auto ritz = lanczos_p12(sp24, sqs, M4, rects, O6, 45, 5, warm_v0.empty() ? nullptr : &warm_v0);
            warm_v0 = ritz.vecs[0];
            bool new_best = false;
            if (ritz.lam_min > best_lam + 1e-7) { best_lam = ritz.lam_min; best_O4 = O4; best_O6 = O6; no_imp = 0; new_best = true; }
            else no_imp++;

            if (step == 1 || step % 5 == 0 || ritz.lam_min > 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  step " << std::setw(2) << step << ": lam45=" << std::scientific << ritz.lam_min
                          << " (best=" << best_lam << ")" << std::fixed
                          << " (t=" << std::setprecision(1) << el << "s)" << std::setprecision(6) << std::endl;
            }
            if (new_best && best_lam > 4e-4) {
                auto ver = lanczos_p12(sp24, sqs, M4, rects, best_O6, 70, 2, nullptr, 987654321ULL);
                std::cout << "  >>> COLD-70 VERIFY at g=" << g_test << ": lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
                if (ver.lam_min > 1e-4) {
                    std::cout << "  >>> CONFIRMED 2D Plaq12+O4+O6 COLD-70 POSITIVE AT g=" << g_test << "!! <<<" << std::endl;
                    O4 = best_O4; O6 = best_O6;
                    break;
                }
            }

            double beta = std::min(500.0, std::max(80.0, 2.0 / std::max(1e-3, -ritz.lam_min)));
            std::vector<double> w(ritz.evals.size()); double sw = 0.0;
            for (size_t r = 0; r < ritz.evals.size(); ++r) {
                double d = ritz.evals[r] - ritz.lam_min;
                w[r] = (d * beta < 30.0) ? std::exp(-beta * d) : 0.0; sw += w[r];
            }
            for (double& wi : w) wi /= sw;

            std::array<Op8, 5> G4; for (int q = 0; q < 5; ++q) G4[q].init(pt8);
            Op12 G6; G6.init(pt12);
            for (size_t r = 0; r < w.size(); ++r) if (w[r] > 1e-4)
                partial_trace_plaq12(sqs, rects, ritz.vecs[r], w[r], G4, G6);

            Op8 G4_avg; G4_avg.init(pt8);
            for (int q = 0; q < 5; ++q) {
                proj8.project_su2(G4[q]);
                for (int pc = 0; pc <= 8; ++pc)
                    for (size_t i = 0; i < G4_avg.blk[pc].size(); ++i) G4_avg.blk[pc][i] += 0.2 * G4[q].blk[pc][i];
            }
            double gn2 = 0.0;
            for (int q = 0; q < 5; ++q) {
                for (int pc = 0; pc <= 8; ++pc)
                    for (size_t i = 0; i < G4[q].blk[pc].size(); ++i) G4[q].blk[pc][i] -= G4_avg.blk[pc][i];
                gn2 += G4[q].norm2();
            }
            proj12.project_su2(G6);
            gn2 += G6.norm2();
            if (gn2 < 1e-18) break;
            double target = std::max(2e-3, best_lam + 2e-3);
            double polyak = step_scale * (target - ritz.lam_min) / gn2;
            double gn = std::sqrt(gn2);
            double max_d = std::max(0.01, 1.5 * std::abs(ritz.lam_min));
            if (polyak * gn > max_d) polyak = max_d / gn;

            for (int q = 0; q < 5; ++q)
                for (int pc = 0; pc <= 8; ++pc)
                    for (size_t i = 0; i < O4[q].blk[pc].size(); ++i) {
                        vel4[q].blk[pc][i] = 0.45 * vel4[q].blk[pc][i] + polyak * G4[q].blk[pc][i];
                        O4[q].blk[pc][i] += vel4[q].blk[pc][i];
                    }
            for (int pc = 0; pc <= 12; ++pc)
                for (size_t i = 0; i < O6.blk[pc].size(); ++i) {
                    vel6.blk[pc][i] = 0.45 * vel6.blk[pc][i] + polyak * G6.blk[pc][i];
                    O6.blk[pc][i] += vel6.blk[pc][i];
                }
            if (no_imp >= 10) {
                step_scale *= 0.6; O4 = best_O4; O6 = best_O6;
                for (int q = 0; q < 5; ++q) vel4[q].zero(); vel6.zero(); no_imp = 0;
                if (step_scale < 0.03) break;
            }
        }
        std::array<Op8, 5> M4;
        for (int q = 0; q < 5; ++q) {
            M4[q].init(pt8);
            for (int pc = 0; pc <= 8; ++pc)
                for (size_t i = 0; i < M4[q].blk[pc].size(); ++i)
                    M4[q].blk[pc][i] = (q == 0 ? H_pt_q0.blk[pc][i] : 0.0) + g_test * H_tri_sq.blk[pc][i] + best_O4[q].blk[pc][i];
        }
        auto ver = lanczos_p12(sp24, sqs, M4, rects, best_O6, 70, 2, nullptr, 987654321ULL);
        std::cout << "  END g=" << g_test << " COLD-70: lam_min=" << std::scientific << ver.lam_min << std::fixed << std::endl;
        O4 = best_O4; O6 = best_O6;
        if (ver.lam_min < 0) break;
    }
    return 0;
}
