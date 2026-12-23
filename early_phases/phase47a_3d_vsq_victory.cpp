// Problem 98 Phase 45: EXACT 15/15 6-Cluster 3D Victory Solver at (g, h) = (63/100, 9/100)
// Combines Phase 40 (5-cluster Hybrid-Alpha 3D-RG) + Phase 43 (2D O4_ev/od + O4_R + L4 SuperRect4x6):
//   - L1    = C_2-sym Diamond11_3D (Se = 0, 1, 2):
//             H_L1(Se) = H_2D(g) + 0.5*(1-alpha)*h*T_0.(T_u+T_d) + cv0*(P_T(u)+P_T(d)-2*P_T(0))
//                      + O4_ev(sq0,1) + O4_od(sq2,3) + O6
//                      - 0.0625*W_P(sq0..3) - 0.125*W_B(sq0..3) - 0.25*W_6(r0..3) - 0.25*W_C(sq0..3)
//   - L2_H  = Rect2x4 (dim 12,870):
//             H_L2H = 0.25*W_P(A,B) + O4_R(A) + R180(O4_R)(B) + W_B(mid) + W_6(r0,1) - M_H^(2D)(A,B) - M_H^(3D)(A,B)
//   - L2_V  = Cube8_3D (dim 12,870):
//             H_L2V = 0.5*W_C(P_bot) + 0.5*W_C(P_top) + 0.25*alpha*h*V_z - 0.5*M_V(P_bot, P_top)
//   - L3_2D = SuperPlaq4x4 (2x2x1, RDM-23 + spin-split {Q0,Q1,Q>=2}):
//             H_L32D = 0.5*(M_H^(2D)(0,1) + M_H^(2D)(2,3) + M_H^(2D),V(0,2) + M_H^(2D),V(1,3)) - W_4
//             where W_4 = W4_PPPP(sub6^4) + w_v*sum P_{V_rem} + w_q*sum Q_23
//   - L4_2D = SuperRect4x6 (2x3x1, R90-closed sub6, dim 13,236):
//             H_L42D = 0.25*W_4(S_L) + 0.25*W_4(S_R)
//   - L3_3D = SuperCube2x1x2 (2x1x2, RDM-23 + spin-split {Q0,Q1,Q>=2}):
//             H_L33D = 0.5*(M_H^(3D)(0,1) + M_H^(3D),top(2,3) + M_V(0,2) + M_V(1,3))
// Exact zero-sum tiling on EVERY even periodic box >= (6,6,2) for ANY (alpha, cv0):
//   sum_{N} H_L1 + (1/4)*sum_{2N} H_L2H + sum_{N} H_L2V + (1/4)*sum_{N} H_L32D + (1/4)*sum_{2N} H_L42D + (1/4)*sum_{2N} H_L33D = H_3D_Koga(g, h)
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase45_3d_exact_tiling.cpp -o phase45_3d_exact_tiling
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
    Mat256 project_su2_keep_vac(const Mat256& Min) const {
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


struct VsqOps {
    Mat256 Vz, Vp, Vm; // Vz symmetric (dSz=0), Vp (dSz=+1), Vm = Vp^T (dSz=-1)
};

struct VsqProjector8 {
    // Parameterizes all real Hermitian SU(2) rank-1 vector operators on 8 spins (256-dim)
    // via Wigner-Eckart reduced matrix elements R_{S,S} (S=1..4, symmetric) and R_{S+1,S} (S=0..3).
    std::array<int, 5> mults = {14, 28, 20, 7, 1};
    std::array<size_t, 4> off_diag{}; // S = 1..4 -> index 0..3
    std::array<size_t, 4> off_up{};   // S = 0..3 (S -> S+1) -> index 0..3
    size_t n_params = 0;

    void init() {
        n_params = 0;
        for (int S = 1; S <= 4; ++S) {
            off_diag[S - 1] = n_params;
            n_params += static_cast<size_t>(mults[S]) * mults[S];
        }
        for (int S = 0; S <= 3; ++S) {
            off_up[S] = n_params;
            n_params += static_cast<size_t>(mults[S + 1]) * mults[S];
        }
    }

    void project_red(std::vector<double>& red) const {
        for (int S = 1; S <= 4; ++S) {
            int m = mults[S];
            double* B = &red[off_diag[S - 1]];
            for (int a = 0; a < m; ++a) for (int b = a + 1; b < m; ++b) {
                double v = 0.5 * (B[a * m + b] + B[b * m + a]);
                B[a * m + b] = B[b * m + a] = v;
            }
        }
    }

    VsqOps expand(const SU2Projector8& p8, const std::vector<double>& red) const {
        std::vector<double> Vz(256 * 256, 0.0), Vp(256 * 256, 0.0);
        std::vector<double> tmp;
        // 1. Diagonal blocks S -> S (S = 1..4)
        for (int S = 1; S <= 4; ++S) {
            int m = mults[S];
            const double* R = &red[off_diag[S - 1]];
            double denom = std::sqrt(double(S * (S + 1)));
            tmp.resize(m * 256);
            for (int im = 0; im <= 2 * S; ++im) {
                int M = im - S;
                int r0 = p8.offsets[S] + im * m;
                double c0 = double(M) / denom;
                if (std::abs(c0) > 1e-15) {
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, 256, m, c0, R, m, &p8.U[r0 * 256], 256, 0.0, tmp.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, m, 1.0, &p8.U[r0 * 256], 256, tmp.data(), 256, 1.0, Vz.data(), 256);
                }
                if (M < S) {
                    double cp = std::sqrt(double((S - M) * (S + M + 1))) / denom;
                    int r_hi = p8.offsets[S] + (im + 1) * m;
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, 256, m, cp, R, m, &p8.U[r0 * 256], 256, 0.0, tmp.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, m, 1.0, &p8.U[r_hi * 256], 256, tmp.data(), 256, 1.0, Vp.data(), 256);
                }
            }
        }
        // 2. Off-diagonal blocks S <-> S+1 (S = 0..3)
        for (int S = 0; S <= 3; ++S) {
            int m0 = mults[S], m1 = mults[S + 1];
            const double* R = &red[off_up[S]]; // m1 x m0
            tmp.resize(m1 * 256);
            std::vector<double> tmp2(m0 * 256);
            for (int im = 0; im <= 2 * S; ++im) {
                int M = im - S;
                int rS = p8.offsets[S] + im * m0;
                // Vz: <S+1, M | Vz | S, M> and transpose <S, M | Vz | S+1, M>
                {
                    int rSp1 = p8.offsets[S + 1] + (M + S + 1) * m1;
                    double c0 = std::sqrt(double((S + 1 - M) * (S + 1 + M)) / double((S + 1) * (2 * S + 1)));
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m1, 256, m0, c0, R, m0, &p8.U[rS * 256], 256, 0.0, tmp.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, m1, 1.0, &p8.U[rSp1 * 256], 256, tmp.data(), 256, 1.0, Vz.data(), 256);
                    // Transpose contribution
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, m0, 256, m1, c0, R, m0, &p8.U[rSp1 * 256], 256, 0.0, tmp2.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, m0, 1.0, &p8.U[rS * 256], 256, tmp2.data(), 256, 1.0, Vz.data(), 256);
                }
                // Vp = -sqrt(2) T_{+1}: <S+1, M+1 | Vp | S, M> = -sqrt(2) * CG(S,M;1,+1|S+1,M+1) * R
                {
                    int rSp1 = p8.offsets[S + 1] + (M + 1 + S + 1) * m1;
                    double cp = -std::sqrt(double((S + M + 1) * (S + M + 2)) / double((S + 1) * (2 * S + 1)));
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m1, 256, m0, cp, R, m0, &p8.U[rS * 256], 256, 0.0, tmp.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, m1, 1.0, &p8.U[rSp1 * 256], 256, tmp.data(), 256, 1.0, Vp.data(), 256);
                }
                // Vp from <S, M | Vp | S+1, M-1> = <S+1, M-1 | Vm | S, M>^T = +sqrt(2) * CG(S,M;1,-1|S+1,M-1) * R^T
                {
                    int rSp1 = p8.offsets[S + 1] + (M - 1 + S + 1) * m1;
                    double cm = +std::sqrt(double((S - M + 1) * (S - M + 2)) / double((S + 1) * (2 * S + 1)));
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, m0, 256, m1, cm, R, m0, &p8.U[rSp1 * 256], 256, 0.0, tmp2.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, 256, m0, 1.0, &p8.U[rS * 256], 256, tmp2.data(), 256, 1.0, Vp.data(), 256);
                }
            }
        }
        VsqOps out;
        out.Vz = mat256_zero(); out.Vp = mat256_zero(); out.Vm = mat256_zero();
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            out.Vz[i][j] = Vz[i * 256 + j];
            out.Vp[i][j] = Vp[i * 256 + j];
            out.Vm[j][i] = Vp[i * 256 + j];
        }
        return out;
    }

    // Exact adjoint of expand(): given (Gz, Gp, Gm) where loss = <Gz, Vz> + <Gp, Vp> + <Gm, Vm>,
    // note <Gm, Vm> = <Gm^T, Vp>, so combine Gp_eff = Gp + Gm^T!
    std::vector<double> pullback(const SU2Projector8& p8, const Mat256& Gz_in, const Mat256& Gp_in, const Mat256& Gm_in) const {
        std::vector<double> Gz(256 * 256), Gp(256 * 256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            Gz[i * 256 + j] = Gz_in[i][j];
            Gp[i * 256 + j] = Gp_in[i][j] + Gm_in[j][i];
        }
        std::vector<double> gred(n_params, 0.0), tmp;
        for (int S = 1; S <= 4; ++S) {
            int m = mults[S];
            double* GR = &gred[off_diag[S - 1]];
            double denom = std::sqrt(double(S * (S + 1)));
            tmp.resize(m * 256);
            for (int im = 0; im <= 2 * S; ++im) {
                int M = im - S;
                int r0 = p8.offsets[S] + im * m;
                double c0 = double(M) / denom;
                if (std::abs(c0) > 1e-15) {
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, 256, 256, c0, &p8.U[r0 * 256], 256, Gz.data(), 256, 0.0, tmp.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, m, 256, 1.0, tmp.data(), 256, &p8.U[r0 * 256], 256, 1.0, GR, m);
                }
                if (M < S) {
                    double cp = std::sqrt(double((S - M) * (S + M + 1))) / denom;
                    int r_hi = p8.offsets[S] + (im + 1) * m;
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, 256, 256, cp, &p8.U[r_hi * 256], 256, Gp.data(), 256, 0.0, tmp.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, m, 256, 1.0, tmp.data(), 256, &p8.U[r0 * 256], 256, 1.0, GR, m);
                }
            }
        }
        for (int S = 0; S <= 3; ++S) {
            int m0 = mults[S], m1 = mults[S + 1];
            double* GR = &gred[off_up[S]]; // m1 x m0
            tmp.resize(m1 * 256);
            for (int im = 0; im <= 2 * S; ++im) {
                int M = im - S;
                int rS = p8.offsets[S] + im * m0;
                {
                    int rSp1 = p8.offsets[S + 1] + (M + S + 1) * m1;
                    double c0 = std::sqrt(double((S + 1 - M) * (S + 1 + M)) / double((S + 1) * (2 * S + 1)));
                    // From U_{Sp1}^T R U_S -> d/dR = U_{Sp1} Gz U_S^T
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m1, 256, 256, c0, &p8.U[rSp1 * 256], 256, Gz.data(), 256, 0.0, tmp.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m1, m0, 256, 1.0, tmp.data(), 256, &p8.U[rS * 256], 256, 1.0, GR, m0);
                    // From U_S^T R^T U_{Sp1} -> d/dR = U_{Sp1} Gz^T U_S^T
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m1, 256, 256, c0, &p8.U[rSp1 * 256], 256, Gz.data(), 256, 0.0, tmp.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m1, m0, 256, 1.0, tmp.data(), 256, &p8.U[rS * 256], 256, 1.0, GR, m0);
                }
                {
                    int rSp1 = p8.offsets[S + 1] + (M + 1 + S + 1) * m1;
                    double cp = -std::sqrt(double((S + M + 1) * (S + M + 2)) / double((S + 1) * (2 * S + 1)));
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m1, 256, 256, cp, &p8.U[rSp1 * 256], 256, Gp.data(), 256, 0.0, tmp.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m1, m0, 256, 1.0, tmp.data(), 256, &p8.U[rS * 256], 256, 1.0, GR, m0);
                }
                {
                    int rSp1 = p8.offsets[S + 1] + (M - 1 + S + 1) * m1;
                    double cm = +std::sqrt(double((S - M + 1) * (S - M + 2)) / double((S + 1) * (2 * S + 1)));
                    // From U_S^T R^T U_{Sp1} -> d/dR = U_{Sp1} Gp^T U_S^T
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m1, 256, 256, cm, &p8.U[rSp1 * 256], 256, Gp.data(), 256, 0.0, tmp.data(), 256);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m1, m0, 256, 1.0, tmp.data(), 256, &p8.U[rS * 256], 256, 1.0, GR, m0);
                }
            }
        }
        project_red(gred);
        return gred;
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
        const int perm6[6] = {2, 1, 0, 5, 4, 3};
        const int flip6[6] = {0, 1, 0, 1, 0, 1};
        std::vector<int> s2i(4096, -1);
        for (int pc = 0; pc <= 12; ++pc) {
            dim_pc[pc] = static_cast<int>(pt12.states_by_pc[pc].size());
            for (int k = 0; k < dim_pc[pc]; ++k) s2i[pt12.states_by_pc[pc][k]] = k;
            mx_perm[pc].resize(dim_pc[pc]);
            for (int k = 0; k < dim_pc[pc]; ++k) {
                int st = pt12.states_by_pc[pc][k], nst = 0;
                for (int d = 0; d < 6; ++d) {
                    int od = perm6[d];
                    int b0 = (st >> (2*od)) & 1, b1 = (st >> (2*od+1)) & 1;
                    if (flip6[d]) std::swap(b0, b1);
                    if (b0) nst |= (1 << (2*d));
                    if (b1) nst |= (1 << (2*d+1));
                }
                mx_perm[pc][k] = s2i[nst];
                assert(mx_perm[pc][k] >= 0);
            }
            for (int k = 0; k < dim_pc[pc]; ++k) assert(mx_perm[pc][mx_perm[pc][k]] == k);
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
                for (int j = 0; j < d; ++j) {
                    int mj = mx_perm[pc][j];
                    M[i * d + j] = 0.5 * (B[i * d + j] + B[mi * d + mj]);
                }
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

struct M2Data {
    static constexpr int d = Plaq4Basis23::d, d2 = d * d, d4 = d2 * d2, NQ = Plaq4Basis23::NQ;
    std::vector<double> PP;
    std::array<std::vector<double>, NQ> PQ;
    std::array<double, 6> QQ{};
    M2Data() : PP(d4, 0.0) { for (int q = 0; q < NQ; ++q) PQ[q].assign(d2, 0.0); QQ.fill(0.0); }
    void zero() {
        std::fill(PP.begin(), PP.end(), 0.0);
        for (int q = 0; q < NQ; ++q) std::fill(PQ[q].begin(), PQ[q].end(), 0.0);
        QQ.fill(0.0);
    }
};

int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6);

    bool resume_ckpt = false;
    int max_iters = 160;
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]) == "--resume") resume_ckpt = true;
        else if (std::string(argv[a]) == "--iters" && a + 1 < argc) max_iters = std::stoi(argv[++a]);
    }

    constexpr int d = Plaq4Basis23::d, d2 = Plaq4Basis23::d2, d4 = Plaq4Basis23::d4, NQ = Plaq4Basis23::NQ;
    constexpr int ds = Sub6Space4::ds;
    constexpr double CV_SCALE = 0.25, ALPHA_SCALE = 0.50, CT_SCALE = 0.25;
    const double g_test = 0.630, h_tot = 0.090;

    PopTable pt12(12), pt8(8), pt6(6), pt4(4);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    SU2Projector12 proj12; proj12.load("su2_12spin.bin", pt12);
    Sz0Space sp16(16);
    std::array<EnvSpace18, 3> sp_env = {EnvSpace18(0), EnvSpace18(1), EnvSpace18(2)};
    Plaq4Basis23 pb; pb.init("rdm23_basis.bin", pt8, proj8);
    SU2Proj1Body proj1; proj1.init(pb);
    SU2Proj2Body proj2; proj2.init(pb);
    Sub6Space4 sub6; sub6.init(pb);
    VsqProjector8 vsq8; vsq8.init();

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

    const std::array<std::pair<int, int>, 4> cube_vert_dimers = {{{0,4}, {1,7}, {2,6}, {3,5}}};
    const std::array<std::pair<int, int>, 8> cube_adj_dimers  = {{{0,7}, {1,4}, {1,6}, {2,7}, {2,5}, {3,6}, {3,4}, {0,5}}};
    const std::array<std::pair<int, int>, 4> cube_diag_dimers = {{{0,6}, {2,4}, {1,5}, {3,7}}};
    const std::array<int, 4> bot_partner_top = {4, 7, 6, 5}; // for r=0..3 of P_bot
    const std::array<int, 4> top_partner_bot = {0, 3, 2, 1}; // for r=0..3 of P_top
    std::vector<std::pair<int, int>> cube_vert_spins, cube_adj_spins, cube_diag_spins;
    for (auto [u, v] : cube_vert_dimers)
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) cube_vert_spins.emplace_back(2*u + a, 2*v + b);
    for (auto [u, v] : cube_adj_dimers)
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) cube_adj_spins.emplace_back(2*u + a, 2*v + b);
    for (auto [u, v] : cube_diag_dimers)
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) cube_diag_spins.emplace_back(2*u + a, 2*v + b);
    auto apply_pt_dimer16 = [&](int dimer_id, const std::vector<double>& vin, std::vector<double>& vout) {
        const int dim = static_cast<int>(sp16.states.size());
        vout.resize(dim);
        uint32_t m0 = 1u << (2 * dimer_id), m1 = 1u << (2 * dimer_id + 1), m01 = m0 | m1;
        for (int k = 0; k < dim; ++k) {
            uint32_t s = sp16.states[k];
            bool b0 = (s & m0) != 0, b1 = (s & m1) != 0;
            if (b0 == b1) vout[k] = vin[k];
            else vout[k] = 0.5 * (vin[k] + vin[sp16.state_to_idx[s ^ m01]]);
        }
    };

    std::array<std::array<Rect6MapEnv, 4>, 3> rects_env;
    for (int Se = 0; Se < 3; ++Se) {
        rects_env[Se][0].init(sp_env[Se], pt12, pt6, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
        rects_env[Se][1].init(sp_env[Se], pt12, pt6, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
        rects_env[Se][2].init(sp_env[Se], pt12, pt6, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
        rects_env[Se][3].init(sp_env[Se], pt12, pt6, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);
    }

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

    std::vector<double> R90_2(d4, 0.0), R270_2(d4, 0.0);
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k) for (int l = 0; l < d; ++l) {
            R90_2[(i * d + j) * d2 + (k * d + l)]  = pb.R90[i * d + k]  * pb.R90[j * d + l];
            R270_2[(i * d + j) * d2 + (k * d + l)] = pb.R270[i * d + k] * pb.R270[j * d + l];
        }

    std::vector<int> map4(d4, -1); int dim4 = 0;
    std::vector<int> kv4;
    std::vector<int> sub6_to_dim4(sub6.st_by_sz[4].size(), -1);
    for (int b0 = 0; b0 < d; ++b0) for (int b1 = 0; b1 < d; ++b1)
    for (int b2 = 0; b2 < d; ++b2) for (int b3 = 0; b3 < d; ++b3)
        if (pb.sz[b0] + pb.sz[b1] + pb.sz[b2] + pb.sz[b3] == 0) {
            int idx = dim4++;
            map4[(((b0 * d + b1) * d + b2) * d + b3)] = idx;
            int kv = (rdm23_to_sub6[b0] < 0) + (rdm23_to_sub6[b1] < 0) + (rdm23_to_sub6[b2] < 0) + (rdm23_to_sub6[b3] < 0);
            kv4.push_back(kv);
            if (kv == 0) {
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
    std::vector<int> kv3;
    for (int b0 = 0; b0 < d; ++b0) for (int b1 = 0; b1 < d; ++b1) for (int b2 = 0; b2 < d; ++b2)
        if (pb.sz[b0] + pb.sz[b1] + pb.sz[b2] == 0) {
            map3[(b0 * d + b1) * d + b2] = dim3++;
            kv3.push_back((rdm23_to_sub6[b0] < 0) + (rdm23_to_sub6[b1] < 0) + (rdm23_to_sub6[b2] < 0));
        }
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

    constexpr int ds6 = ds * ds * ds * ds * ds * ds;
    std::vector<int> map6(ds6, -1); int dim6 = 0;
    for (int p0 = 0; p0 < ds; ++p0) for (int p1 = 0; p1 < ds; ++p1) for (int p2 = 0; p2 < ds; ++p2)
    for (int p3 = 0; p3 < ds; ++p3) for (int p4 = 0; p4 < ds; ++p4) for (int p5 = 0; p5 < ds; ++p5)
        if (sub6.sz6[p0]+sub6.sz6[p1]+sub6.sz6[p2]+sub6.sz6[p3]+sub6.sz6[p4]+sub6.sz6[p5] == 0)
            map6[(((((p0*ds+p1)*ds+p2)*ds+p3)*ds+p4)*ds+p5)] = dim6++;
    int zero6 = map6[0];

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
                    int cfg[6];
                    for (int k = 0; k < 4; ++k) cfg[p6_act[side][k]] = ba[k];
                    cfg[p6_env[side][0]] = env[e].first; cfg[p6_env[side][1]] = env[e].second;
                    sl.tab[a * ne + e] = map6[(((((cfg[0]*ds+cfg[1])*ds+cfg[2])*ds+cfg[3])*ds+cfg[4])*ds+cfg[5])];
                }
            }
            pmaps6[side].slices.push_back(std::move(sl));
        }
    }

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

    // Parameter layout:
    // O4_ev, O4_od, W_P, W_B, O4_R, W_C, MH2D, MH3D, MV, O6, W6, W4_S, w_v, w_q, x_cv0, x_alpha
    size_t op12_sz = 0; std::array<size_t, 13> op12_off{};
    for (int pc = 0; pc <= 12; ++pc) { op12_off[pc] = op12_sz; size_t dp = pt12.states_by_pc[pc].size(); op12_sz += dp * dp; }
    const size_t m2_sz = d4 + NQ * d2 + 6;
    const size_t off_O4ev = 0, off_O4od = 65536, off_WP = 131072, off_WB = 196608, off_O4R = 262144, off_WC = 327680;
    const size_t off_MH2D = 393216, off_MH3D = off_MH2D + m2_sz, off_MV = off_MH3D + m2_sz;
    const size_t off_O6 = off_MV + m2_sz, off_W6 = off_O6 + op12_sz;
    const size_t off_W4S = off_W6 + op12_sz, off_wv = off_W4S + sub6.n_w4_params, off_wq = off_wv + 1;
    const size_t off_CV = off_wq + 1, off_ALPHA = off_CV + 1;
    const size_t off_WV = off_ALPHA + 1, off_CT1 = off_WV + 65536, off_CT2 = off_CT1 + 1, off_VSQ = off_CT2 + 1, N_P = off_VSQ + vsq8.n_params;
    auto qq_idx = [](int a, int b) { if (a > b) std::swap(a, b); return a == 0 ? b : (a == 1 ? 2 + b : 5); };

    auto pack_m2 = [&](std::vector<double>& x, size_t off, const M2Data& m) {
        std::copy(m.PP.begin(), m.PP.end(), x.begin() + off);
        for (int q = 0; q < NQ; ++q) std::copy(m.PQ[q].begin(), m.PQ[q].end(), x.begin() + off + d4 + q * d2);
        std::copy(m.QQ.begin(), m.QQ.end(), x.begin() + off + d4 + NQ * d2);
    };
    auto unpack_m2 = [&](const std::vector<double>& x, size_t off, M2Data& m) {
        m.PP.assign(x.begin() + off, x.begin() + off + d4);
        for (int q = 0; q < NQ; ++q) m.PQ[q].assign(x.begin() + off + d4 + q * d2, x.begin() + off + d4 + (q+1) * d2);
        std::copy(x.begin() + off + d4 + NQ * d2, x.begin() + off + m2_sz, m.QQ.begin());
    };
    auto pack = [&](const Mat256& O4ev, const Mat256& O4od, const Mat256& W_P, const Mat256& W_B, const Mat256& O4_R, const Mat256& W_C,
                    const M2Data& MH2D, const M2Data& MH3D, const M2Data& MV, const Op12& O6, const Op12& W6,
                    const std::vector<double>& W4_S, double wv_val, double wq_val, double x_cv, double x_al,
                    const Mat256* W_V_ptr = nullptr, double x_ct1 = 0.0, double x_ct2 = 0.0, const std::vector<double>* Vred_ptr = nullptr) {
        std::vector<double> x(N_P, 0.0);
        for (int i = 0; i < 256; ++i) {
            std::copy(O4ev[i].begin(), O4ev[i].end(), x.begin() + off_O4ev + i * 256);
            std::copy(O4od[i].begin(), O4od[i].end(), x.begin() + off_O4od + i * 256);
            std::copy(W_P[i].begin(), W_P[i].end(), x.begin() + off_WP + i * 256);
            std::copy(W_B[i].begin(), W_B[i].end(), x.begin() + off_WB + i * 256);
            std::copy(O4_R[i].begin(), O4_R[i].end(), x.begin() + off_O4R + i * 256);
            std::copy(W_C[i].begin(), W_C[i].end(), x.begin() + off_WC + i * 256);
            if (W_V_ptr) std::copy((*W_V_ptr)[i].begin(), (*W_V_ptr)[i].end(), x.begin() + off_WV + i * 256);
        }
        pack_m2(x, off_MH2D, MH2D); pack_m2(x, off_MH3D, MH3D); pack_m2(x, off_MV, MV);
        for (int pc = 0; pc <= 12; ++pc) {
            std::copy(O6.blk[pc].begin(), O6.blk[pc].end(), x.begin() + off_O6 + op12_off[pc]);
            std::copy(W6.blk[pc].begin(), W6.blk[pc].end(), x.begin() + off_W6 + op12_off[pc]);
        }
        std::copy(W4_S.begin(), W4_S.end(), x.begin() + off_W4S);
        x[off_wv] = wv_val; x[off_wq] = wq_val;
        x[off_CV] = x_cv; x[off_ALPHA] = x_al;
        x[off_CT1] = x_ct1; x[off_CT2] = x_ct2;
        if (Vred_ptr) std::copy(Vred_ptr->begin(), Vred_ptr->end(), x.begin() + off_VSQ);
        return x;
    };
    auto unpack = [&](const std::vector<double>& x, Mat256& O4ev, Mat256& O4od, Mat256& W_P, Mat256& W_B, Mat256& O4_R, Mat256& W_C,
                      M2Data& MH2D, M2Data& MH3D, M2Data& MV, Op12& O6, Op12& W6,
                      std::vector<double>& W4_S, double& wv_val, double& wq_val, double& cv0, double& alpha,
                      Mat256& W_V, double& ct1, double& ct2, std::vector<double>& Vred) {
        for (int i = 0; i < 256; ++i) {
            std::copy(x.begin() + off_O4ev + i * 256, x.begin() + off_O4ev + (i+1) * 256, O4ev[i].begin());
            std::copy(x.begin() + off_O4od + i * 256, x.begin() + off_O4od + (i+1) * 256, O4od[i].begin());
            std::copy(x.begin() + off_WP + i * 256, x.begin() + off_WP + (i+1) * 256, W_P[i].begin());
            std::copy(x.begin() + off_WB + i * 256, x.begin() + off_WB + (i+1) * 256, W_B[i].begin());
            std::copy(x.begin() + off_O4R + i * 256, x.begin() + off_O4R + (i+1) * 256, O4_R[i].begin());
            std::copy(x.begin() + off_WC + i * 256, x.begin() + off_WC + (i+1) * 256, W_C[i].begin());
            std::copy(x.begin() + off_WV + i * 256, x.begin() + off_WV + (i+1) * 256, W_V[i].begin());
        }
        unpack_m2(x, off_MH2D, MH2D); unpack_m2(x, off_MH3D, MH3D); unpack_m2(x, off_MV, MV);
        for (int pc = 0; pc <= 12; ++pc) {
            size_t sz = O6.blk[pc].size();
            std::copy(x.begin() + off_O6 + op12_off[pc], x.begin() + off_O6 + op12_off[pc] + sz, O6.blk[pc].begin());
            std::copy(x.begin() + off_W6 + op12_off[pc], x.begin() + off_W6 + op12_off[pc] + sz, W6.blk[pc].begin());
        }
        W4_S.assign(x.begin() + off_W4S, x.begin() + off_W4S + sub6.n_w4_params);
        wv_val = x[off_wv]; wq_val = x[off_wq];
        cv0 = CV_SCALE * x[off_CV]; alpha = ALPHA_SCALE * x[off_ALPHA];
        ct1 = CT_SCALE * x[off_CT1]; ct2 = CT_SCALE * x[off_CT2];
        Vred.assign(x.begin() + off_VSQ, x.begin() + off_VSQ + vsq8.n_params);
    };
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

    // Initialize parameters: resume from phase47a_3d_vsq_best.bin OR combine phase43_2d_6551_best.bin + hybrid_alpha_3d_best.bin!
    Mat256 O4_ev = mat256_zero(), O4_od = mat256_zero(), W_P = mat256_zero(), W_B = mat256_zero(), O4_R = mat256_zero(), W_C = mat256_zero();
    Op12 O6, W6; O6.init(pt12); W6.init(pt12);
    M2Data MH2D, MH3D, MV;
    std::vector<double> W4_S(sub6.n_w4_params, 0.0);
    double w_v = 0.0, w_q = 0.0, cv0_init = 0.0185, alpha_init = 0.021;
    std::vector<double> theta_c(N_P, 0.0);

    if (resume_ckpt) {
        std::ifstream fin("phase47a_3d_vsq_best.bin", std::ios::binary); assert(fin.good());
        double gs = 0, hs = 0, fcs = 0; uint64_t np = 0;
        fin.read(reinterpret_cast<char*>(&gs), 8);
        fin.read(reinterpret_cast<char*>(&hs), 8);
        fin.read(reinterpret_cast<char*>(&fcs), 8);
        fin.read(reinterpret_cast<char*>(&np), 8);
        assert(np == N_P);
        fin.read(reinterpret_cast<char*>(theta_c.data()), N_P * 8);
        std::cout << "Resumed from phase47a_3d_vsq_best.bin (g=" << gs << ", h=" << hs << ", f_c=" << fcs << ")" << std::endl;
    } else {
        std::ifstream fin("phase46_3d_wv_best.bin", std::ios::binary); assert(fin.good());
        double gs = 0, hs = 0, fcs = 0; uint64_t np46 = 0;
        fin.read(reinterpret_cast<char*>(&gs), 8);
        fin.read(reinterpret_cast<char*>(&hs), 8);
        fin.read(reinterpret_cast<char*>(&fcs), 8);
        fin.read(reinterpret_cast<char*>(&np46), 8);
        assert(np46 == off_VSQ);
        fin.read(reinterpret_cast<char*>(theta_c.data()), np46 * 8);
        std::cout << "Warm-started Phase 47a from phase46_3d_wv_best.bin (g=" << gs << ", h=" << hs << ", f_c=" << fcs << ", vsq_params=" << vsq8.n_params << ")" << std::endl;
    }
    // Quick self-test of VsqProjector8: verify [S_+, V_z] = -V_+, Hermiticity, and adjoint pullback
    {
        std::vector<double> test_r(vsq8.n_params, 0.0);
        uint64_t rr = 123456789ULL;
        for (auto& x : test_r) { rr = rr * 6364136223846793005ULL + 1; x = double(int64_t(rr >> 11)) / double(1ULL << 53); }
        vsq8.project_red(test_r);
        auto V = vsq8.expand(proj8, test_r);
        double h_err = 0.0;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            h_err = std::max(h_err, std::abs(V.Vz[i][j] - V.Vz[j][i]));
        // Build total S_+ on 8 spins
        std::vector<double> Sp(256 * 256, 0.0);
        for (int s = 0; s < 256; ++s) for (int b = 0; b < 8; ++b) if (!((s >> b) & 1)) Sp[(s | (1 << b)) * 256 + s] += 1.0;
        double comm_err = 0.0;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            double c = 0.0;
            for (int k = 0; k < 256; ++k) c += Sp[i * 256 + k] * V.Vz[k][j] - V.Vz[i][k] * Sp[k * 256 + j];
            comm_err = std::max(comm_err, std::abs(c + V.Vp[i][j]));
        }
        // Check adjoint: <V, G> == <test_r, pullback(G)>
        Mat256 Gz = mat256_zero(), Gp = mat256_zero(), Gm = mat256_zero();
        double lhs = 0.0;
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            rr = rr * 6364136223846793005ULL + 1; Gz[i][j] = double(int64_t(rr >> 11)) / double(1ULL << 53);
            rr = rr * 6364136223846793005ULL + 1; Gp[i][j] = double(int64_t(rr >> 11)) / double(1ULL << 53);
            rr = rr * 6364136223846793005ULL + 1; Gm[i][j] = double(int64_t(rr >> 11)) / double(1ULL << 53);
            lhs += V.Vz[i][j] * Gz[i][j] + V.Vp[i][j] * Gp[i][j] + V.Vm[i][j] * Gm[i][j];
        }
        auto gred = vsq8.pullback(proj8, Gz, Gp, Gm);
        double rhs = cblas_ddot(static_cast<int>(vsq8.n_params), test_r.data(), 1, gred.data(), 1);
        std::cout << "VsqProjector8 self-test: herm_err=" << std::scientific << h_err
                  << " [S+,Vz]+Vp=" << comm_err << " adj_err=" << std::abs(lhs - rhs) << std::fixed << std::endl;
        assert(h_err < 1e-13 && comm_err < 1e-13 && std::abs(lhs - rhs) < 1e-11);
    }

    auto save_ckpt = [&](const std::string& path, const std::vector<double>& x, double fc_val) {
        std::ofstream fout(path, std::ios::binary);
        uint64_t np = N_P;
        fout.write(reinterpret_cast<const char*>(&g_test), 8);
        fout.write(reinterpret_cast<const char*>(&h_tot), 8);
        fout.write(reinterpret_cast<const char*>(&fc_val), 8);
        fout.write(reinterpret_cast<const char*>(&np), 8);
        fout.write(reinterpret_cast<const char*>(x.data()), N_P * 8);
    };

    auto add_m2_grad_16 = [&](const std::vector<double>& v, double coeff, bool is_vert, M2Data& GM) {
        std::array<std::vector<double>, NQ> GMQP;
        for (int q = 0; q < NQ; ++q) GMQP[q].assign(d2, 0.0);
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
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dA, nB, coeff, VXQ.data(), nB, VX.data(), nB, 0.0, Gp.data(), dA);
                    for (int a = 0; a < dA; ++a) for (int b = 0; b < dA; ++b)
                        GM.PQ[q][pb.st_idx_pc[pcA][a] * d + pb.st_idx_pc[pcA][b]] += Gp[a * dA + b];
                }
            }
            if (dB > 0) {
                std::vector<double> XV(nA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, X.data(), nB, pb.V_pc[pcB].data(), nB, 0.0, XV.data(), dB);
                for (int q = 0; q < NQ; ++q) if (pb.Q_nonzero[q][pcA]) {
                    std::vector<double> QXV(nA * dB, 0.0), Gp(dB * dB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, dB, nA, 1.0, pb.Q_pc[q][pcA].data(), nA, XV.data(), dB, 0.0, QXV.data(), dB);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dB, dB, nA, coeff, QXV.data(), dB, XV.data(), dB, 0.0, Gp.data(), dB);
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
                    GM.QQ[qq_idx(qA, qB)] += coeff * cblas_ddot(nA * nB, QX.data(), 1, QXQ.data(), 1);
                }
            }
        }
        for (int a = 0; a < n_pp0; ++a) for (int b = 0; b < n_pp0; ++b)
            GM.PP[(pp_sz0[a].first * d + pp_sz0[a].second) * d2 + (pp_sz0[b].first * d + pp_sz0[b].second)] += coeff * v_pp0[a] * v_pp0[b];
        for (int q = 0; q < NQ; ++q) {
            if (is_vert) {
                for (int i = 0; i < d2; ++i) GM.PQ[q][i] += GMQP[q][i];
                proj1.project(GM.PQ[q], true);
            } else {
                auto cqp = conj_d(pb.R180, GMQP[q], true);
                for (int i = 0; i < d2; ++i) GM.PQ[q][i] += cqp[i];
                proj1.project(GM.PQ[q], false);
            }
        }
        if (is_vert) proj2.project_vert(GM.PP);
        else proj2.project_horiz(GM.PP);
    };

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

    // Gradient builders
    auto grad_L2V_Cube8 = [&](const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero(), GWV = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        M2Data GMH2D, GMH3D, GMV;
        std::vector<double> GW4S(sub6.n_w4_params, 0.0);
        const int dim0 = static_cast<int>(sp16.states.size());
        std::array<std::vector<double>, 8> pt_v;
        for (int dd = 0; dd < 8; ++dd) apply_pt_dimer16(dd, v, pt_v[dd]);
        int nt = 8; std::vector<Mat256> lWC(nt, mat256_zero()), lWV(nt, mat256_zero()), lVz(nt, mat256_zero()), lVp(nt, mat256_zero()), lVm(nt, mat256_zero());
        std::vector<double> l_vz(nt, 0.0), l_adj(nt, 0.0), l_diag(nt, 0.0);
        std::vector<std::thread> ts; int ch = (dim0 + nt - 1) / nt;
        const std::array<const std::array<int, 256>*, 4> rot_tab = {nullptr, &proj8.r90, &proj8.r180, &proj8.r270};
        for (int t = 0; t < nt; ++t) {
            int lo = t * ch, hi = std::min(dim0, lo + ch); if (lo >= hi) break;
            ts.emplace_back([&, t, lo, hi]() {
                auto& RWC = lWC[t]; auto& RWV = lWV[t]; auto& RVz = lVz[t]; auto& RVp = lVp[t]; auto& RVm = lVm[t];
                double vz_acc = 0.0, adj_acc = 0.0, diag_acc = 0.0;
                auto accum_vsq = [&](const SquareEmbed& sq, const std::array<int, 4>& partners, uint32_t s, double vk) {
                    int p = sq.extract(s), pc = __builtin_popcount(p); uint32_t base = s & sq.mask_clear;
                    for (int r = 0; r < 4; ++r) {
                        int d_p = partners[r];
                        int b0 = (s >> (2*d_p)) & 1, b1 = (s >> (2*d_p+1)) & 1;
                        double tz = double(b0 + b1) - 1.0;
                        uint32_t m0 = 1u << (2*d_p), m1 = 1u << (2*d_p+1);
                        int rp = (r == 0) ? p : (*rot_tab[r])[p];
                        if (std::abs(tz) > 0.5) {
                            for (int p2 : pop8[pc]) {
                                int rp2 = (r == 0) ? p2 : (*rot_tab[r])[p2];
                                RVz[rp][rp2] -= vk * tz * v[sp16.state_to_idx[base | sq.scatter[p2]]];
                            }
                        }
                        // -0.5 * V_+ * T_-: <s | V_+ T_- | s'> -> pc(p2) = pc - 1, s has 0 on bit of d_p, s' = (base|p2) | bit
                        if (pc > 0 && (!b0 || !b1)) {
                            for (int p2 : pop8[pc - 1]) {
                                uint32_t sm = base | sq.scatter[p2];
                                double sum_v = 0.0;
                                if (!b0) sum_v += v[sp16.state_to_idx[sm | m0]];
                                if (!b1) sum_v += v[sp16.state_to_idx[sm | m1]];
                                int rp2 = (r == 0) ? p2 : (*rot_tab[r])[p2];
                                RVp[rp][rp2] -= 0.5 * vk * sum_v;
                            }
                        }
                        // -0.5 * V_- * T_+: <s | V_- T_+ | s'> -> pc(p2) = pc + 1, s has 1 on bit of d_p, s' = (base|p2) ^ bit
                        if (pc < 8 && (b0 || b1)) {
                            for (int p2 : pop8[pc + 1]) {
                                uint32_t sm = base | sq.scatter[p2];
                                double sum_v = 0.0;
                                if (b0) sum_v += v[sp16.state_to_idx[sm ^ m0]];
                                if (b1) sum_v += v[sp16.state_to_idx[sm ^ m1]];
                                int rp2 = (r == 0) ? p2 : (*rot_tab[r])[p2];
                                RVm[rp][rp2] -= 0.5 * vk * sum_v;
                            }
                        }
                    }
                };
                for (int k = lo; k < hi; ++k) {
                    double vk = v[k]; if (std::abs(vk) < 1e-16) continue;
                    uint32_t s = sp16.states[k];
                    { int p = r2x4_A.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_A.mask_clear;
                      for (int p2 : pop8[pc]) {
                          int k2 = sp16.state_to_idx[base | r2x4_A.scatter[p2]];
                          RWC[p][p2] += 0.5 * vk * v[k2];
                          for (int r = 0; r < 4; ++r) {
                              int rp = (r == 0) ? p : (*rot_tab[r])[p];
                              int rp2 = (r == 0) ? p2 : (*rot_tab[r])[p2];
                              RWV[rp][rp2] -= vk * pt_v[bot_partner_top[r]][k2];
                          }
                      } }
                    { int p = r2x4_B.extract(s), pc = __builtin_popcount(p); uint32_t base = s & r2x4_B.mask_clear;
                      for (int p2 : pop8[pc]) {
                          int k2 = sp16.state_to_idx[base | r2x4_B.scatter[p2]];
                          RWC[p][p2] += 0.5 * vk * v[k2];
                          for (int r = 0; r < 4; ++r) {
                              int rp = (r == 0) ? p : (*rot_tab[r])[p];
                              int rp2 = (r == 0) ? p2 : (*rot_tab[r])[p2];
                              RWV[rp][rp2] -= vk * pt_v[top_partner_bot[r]][k2];
                          }
                      } }
                    accum_vsq(r2x4_A, bot_partner_top, s, vk);
                    accum_vsq(r2x4_B, top_partner_bot, s, vk);
                    for (auto [u, w] : cube_vert_spins) {
                        bool bu = (s >> u) & 1, bw = (s >> w) & 1;
                        if (bu == bw) vz_acc += 0.25 * vk * vk;
                        else vz_acc += (-0.25 * vk + 0.5 * v[sp16.state_to_idx[s ^ ((1u << u) | (1u << w))]]) * vk;
                    }
                    for (auto [u, w] : cube_adj_spins) {
                        bool bu = (s >> u) & 1, bw = (s >> w) & 1;
                        if (bu == bw) adj_acc += 0.25 * vk * vk;
                        else adj_acc += (-0.25 * vk + 0.5 * v[sp16.state_to_idx[s ^ ((1u << u) | (1u << w))]]) * vk;
                    }
                    for (auto [u, w] : cube_diag_spins) {
                        bool bu = (s >> u) & 1, bw = (s >> w) & 1;
                        if (bu == bw) diag_acc += 0.25 * vk * vk;
                        else diag_acc += (-0.25 * vk + 0.5 * v[sp16.state_to_idx[s ^ ((1u << u) | (1u << w))]]) * vk;
                    }
                }
                l_vz[t] = vz_acc; l_adj[t] = adj_acc; l_diag[t] = diag_acc;
            });
        }
        for (auto& th : ts) th.join();
        double vz_tot = 0.0, adj_tot = 0.0, diag_tot = 0.0;
        Mat256 GVz = mat256_zero(), GVp = mat256_zero(), GVm = mat256_zero();
        for (int t = 0; t < nt; ++t) {
            vz_tot += l_vz[t]; adj_tot += l_adj[t]; diag_tot += l_diag[t];
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                GWC[i][j] += lWC[t][i][j]; GWV[i][j] += lWV[t][i][j];
                GVz[i][j] += lVz[t][i][j]; GVp[i][j] += lVp[t][i][j]; GVm[i][j] += lVm[t][i][j];
            }
        }
        GWC = proj8.project_c4_sym(GWC);
        GWV = proj8.project_su2_keep_vac(GWV);
        auto GVred = vsq8.pullback(proj8, GVz, GVp, GVm);
        add_m2_grad_16(v, -0.5, true, GMV);
        double g_xal = ALPHA_SCALE * 0.25 * h_tot * vz_tot;
        double g_xct1 = -CT_SCALE * adj_tot;
        double g_xct2 = -2.0 * CT_SCALE * diag_tot;
        return pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, 0.0, 0.0, 0.0, g_xal, &GWV, g_xct1, g_xct2, &GVred);
    };

    auto grad_L1_Se = [&](int Se, int n_ud, const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero(), GWV = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        M2Data GMH2D, GMH3D, GMV;
        std::vector<double> GW4S(sub6.n_w4_params, 0.0);
        const auto& sp = sp_env[Se];
        std::vector<double> Vbuf, Gtmp;
        for (int q = 0; q < 4; ++q) {
            double s_o6 = rects_env[Se][q].sign;
            for (const auto& sl : rects_env[Se][q].slices) {
                Vbuf.resize(sl.na * sl.ne); Gtmp.assign(sl.na * sl.na, 0.0);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 1.0, Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 0.0, Gtmp.data(), sl.na);
                for (int i = 0; i < sl.na * sl.na; ++i) {
                    G6.blk[sl.pc][i] += s_o6 * Gtmp[i];
                    GW6.blk[sl.pc][i] -= 0.25 * Gtmp[i];
                }
            }
        }
        const int nb_ids[4] = {1, 3, 4, 6}, dg_ids[4] = {2, 5, 7, 8};
        int nt = 10;
        std::vector<Mat256> lev(nt, mat256_zero()), lWP(nt, mat256_zero()), lWB(nt, mat256_zero()), lWC(nt, mat256_zero()), lWV(nt, mat256_zero()), lVz(nt, mat256_zero()), lVp(nt, mat256_zero()), lVm(nt, mat256_zero());
        std::vector<double> l_pt0(nt, 0.0), l_t0e(nt, 0.0), l_t1e(nt, 0.0), l_t2e(nt, 0.0);
        for (int im = 0; im <= 2 * Se; ++im) {
            int M_env = im - Se, off = sp.m_offset[im];
            int n = static_cast<int>(sp.states_m[im].size()), ch = (n + nt - 1) / nt;
            std::vector<std::thread> ts;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, t, im, M_env, off, lo, hi]() {
                    auto& Rev = lev[t]; auto& RWP = lWP[t]; auto& RWB = lWB[t]; auto& RWC = lWC[t]; auto& RWV = lWV[t]; auto& RVz = lVz[t]; auto& RVp = lVp[t]; auto& RVm = lVm[t];
                    double pt0_acc = 0.0, t0e_acc = 0.0, t1e_acc = 0.0, t2e_acc = 0.0;
                    double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                    double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                    auto td_dot_env = [&](uint32_t s, int did, double vk) {
                        int b0 = (s >> (2*did)) & 1, b1 = (s >> (2*did+1)) & 1;
                        double tz = (b0 + b1) - 1.0;
                        double loc = tz * M_env * vk;
                        uint32_t m0 = 1u << (2*did), m1 = 1u << (2*did+1);
                        if (c_m > 0) {
                            int off_m = sp.m_offset[im - 1];
                            if (!b0) loc += 0.5 * c_m * v[off_m + sp.state_to_idx_18[s | m0]];
                            if (!b1) loc += 0.5 * c_m * v[off_m + sp.state_to_idx_18[s | m1]];
                        }
                        if (c_p > 0) {
                            int off_p = sp.m_offset[im + 1];
                            if (b0) loc += 0.5 * c_p * v[off_p + sp.state_to_idx_18[s ^ m0]];
                            if (b1) loc += 0.5 * c_p * v[off_p + sp.state_to_idx_18[s ^ m1]];
                        }
                        return vk * loc;
                    };
                    for (int k = lo; k < hi; ++k) {
                        double vk = v[off + k]; if (std::abs(vk) < 1e-16) continue;
                        uint32_t s = sp.states_m[im][k];
                        int b0 = s & 1, b1 = (s >> 1) & 1;
                        if (b0 == b1) pt0_acc += vk * vk;
                        else pt0_acc += 0.5 * vk * (vk + v[off + sp.state_to_idx_18[s ^ 3u]]);
                        if (Se > 0) {
                            t0e_acc += td_dot_env(s, 0, vk);
                            for (int j = 0; j < 4; ++j) t1e_acc += td_dot_env(s, nb_ids[j], vk);
                            for (int j = 0; j < 4; ++j) t2e_acc += td_dot_env(s, dg_ids[j], vk);
                        }
                        for (int q = 0; q < 4; ++q) {
                            int p = sqs[q].extract(s), pc = __builtin_popcount(p);
                            uint32_t base = s & sqs[q].mask_clear;
                            for (int p2 : pop8[pc]) {
                                double val = vk * v[off + sp.state_to_idx_18[base | sqs[q].scatter[p2]]];
                                RWP[p][p2] -= 0.0625 * val;
                                RWB[p][p2] -= 0.125 * val;
                                RWC[p][p2] -= 0.25 * val;
                                Rev[p][p2] += val;
                                if (n_ud > 0) RWV[p][p2] += n_ud * val;
                                if (Se > 0 && M_env != 0) RVz[p][p2] += double(M_env) * val;
                            }
                            if (Se > 0) {
                                if (c_p > 0 && pc > 0) {
                                    int off_p = sp.m_offset[im + 1];
                                    for (int p2 : pop8[pc - 1])
                                        RVp[p][p2] += 0.5 * c_p * vk * v[off_p + sp.state_to_idx_18[base | sqs[q].scatter[p2]]];
                                }
                                if (c_m > 0 && pc < 8) {
                                    int off_m = sp.m_offset[im - 1];
                                    for (int p2 : pop8[pc + 1])
                                        RVm[p][p2] += 0.5 * c_m * vk * v[off_m + sp.state_to_idx_18[base | sqs[q].scatter[p2]]];
                                }
                            }
                        }
                    }
                    l_pt0[t] += pt0_acc; l_t0e[t] += t0e_acc; l_t1e[t] += t1e_acc; l_t2e[t] += t2e_acc;
                });
            }
            for (auto& th : ts) th.join();
        }
        double pt0_tot = 0.0, t0e_tot = 0.0, t1e_tot = 0.0, t2e_tot = 0.0;
        Mat256 GVz = mat256_zero(), GVp = mat256_zero(), GVm = mat256_zero();
        for (int t = 0; t < nt; ++t) {
            pt0_tot += l_pt0[t]; t0e_tot += l_t0e[t]; t1e_tot += l_t1e[t]; t2e_tot += l_t2e[t];
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
                G4ev[i][j] += 0.5 * lev[t][i][j];
                GWP[i][j] += lWP[t][i][j]; GWB[i][j] += lWB[t][i][j]; GWC[i][j] += lWC[t][i][j]; GWV[i][j] += lWV[t][i][j];
                GVz[i][j] += lVz[t][i][j]; GVp[i][j] += lVp[t][i][j]; GVm[i][j] += lVm[t][i][j];
            }
        }
        double g_xcv = CV_SCALE * (double(n_ud) - 2.0 * pt0_tot);
        double g_xal = -ALPHA_SCALE * 0.5 * h_tot * t0e_tot;
        double g_xct1 = CT_SCALE * t1e_tot;
        double g_xct2 = CT_SCALE * t2e_tot;
        G4ev = proj8.project_c4_traceless(G4ev); G4od = G4ev;
        GWP = proj8.project_c4_sym(GWP); GWB = proj8.project_c2_sym(GWB); GWC = proj8.project_c4_sym(GWC);
        GWV = proj8.project_su2_keep_vac(GWV);
        std::vector<double> GVred(vsq8.n_params, 0.0);
        if (Se > 0) GVred = vsq8.pullback(proj8, GVz, GVp, GVm);
        proj12.project_su2_mx(G6); proj12.project_su2_mx(GW6);
        return pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, 0.0, 0.0, g_xcv, g_xal, &GWV, g_xct1, g_xct2, &GVred);
    };

    auto grad_L2H_Rect = [&](const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        M2Data GMH2D, GMH3D, GMV;
        std::vector<double> GW4S(sub6.n_w4_params, 0.0), Vbuf;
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
        GWP = proj8.project_c4_sym(GWP); GWB = proj8.project_c2_sym(GWB); GO4R = proj8.project_c4_traceless(GO4R);
        proj12.project_su2_mx(GW6);
        add_m2_grad_16(v, -1.0, false, GMH2D);
        GMH3D = GMH2D;
        return pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, 0.0, 0.0, 0.0, 0.0);
    };

    auto grad_L32D_kQ0 = [&](const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        M2Data GMH2D, GMH3D, GMV;
        std::vector<double> GMV_tmp(d4, 0.0), GW4S(sub6.n_w4_params, 0.0), Vbuf, Gblk;
        for (int e = 0; e < 4; ++e) {
            auto& Gdst = (edge_tp[e] == 0) ? GMH2D.PP : GMV_tmp;
            for (int sidx = 0; sidx < 9; ++sidx) {
                int na = emaps4[e].n_act[sidx], ne = emaps4[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps4[e].idx_tab[sidx]; const auto& pc = emaps4[e].pair_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * d2 + pc[b]] += Gblk[a * na + b];
            }
        }
        auto rot = conj_d2(R90_2, GMV_tmp, true);
        for (int i = 0; i < d4; ++i) GMH2D.PP[i] += rot[i];
        proj2.project_horiz(GMH2D.PP);
        int dm0 = static_cast<int>(sub6_to_dim4.size());
        std::array<std::vector<double>, 9> Gsz;
        Gsz[4].assign(dm0 * dm0, 0.0);
        for (int a = 0; a < dm0; ++a) {
            double va = v[sub6_to_dim4[a]];
            for (int b = 0; b < dm0; ++b) Gsz[4][a * dm0 + b] = -va * v[sub6_to_dim4[b]];
        }
        sub6.pullback_sz(Gsz, GW4S);
        double gwv = 0.0;
        for (int i = 0; i < dim4; ++i) if (kv4[i] > 0) gwv -= kv4[i] * v[i] * v[i];
        return pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, gwv, 0.0, 0.0, 0.0);
    };

    auto grad_L32D_kQ1 = [&](int qs, const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        M2Data GMH2D, GMH3D, GMV;
        std::vector<double> GMV_tmp(d4, 0.0), GMPQ_V(d2, 0.0), GW4S(sub6.n_w4_params, 0.0), Vbuf, Gblk;
        for (int e = 0; e < 2; ++e) {
            auto& Gdst = (e == 0) ? GMH2D.PP : GMV_tmp;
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
            auto& Gdst = (ip == 0) ? GMH2D.PQ[qs] : GMPQ_V;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = smaps3[ip].n_act[sidx], ne = smaps3[ip].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = smaps3[ip].idx_tab[sidx]; const auto& ac = smaps3[ip].act_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[ac[a] * d + ac[b]] += Gblk[a * na + b];
            }
        }
        auto rot = conj_d2(R90_2, GMV_tmp, true);
        for (int i = 0; i < d4; ++i) GMH2D.PP[i] += rot[i];
        auto gv_rot = conj_d(pb.R90, GMPQ_V, true);
        for (int i = 0; i < d2; ++i) GMH2D.PQ[qs][i] += gv_rot[i];
        proj2.project_horiz(GMH2D.PP); proj1.project(GMH2D.PQ[qs], false);
        double gwv = 0.0, gwq = 0.0;
        for (int i = 0; i < dim3; ++i) { double v2 = v[i] * v[i]; gwv -= kv3[i] * v2; gwq -= v2; }
        return pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, gwv, gwq, 0.0, 0.0);
    };

    auto grad_L4_2D = [&](const std::vector<double>& v) {
        std::array<std::vector<double>, 9> Gsz;
        for (int M = -2; M <= 2; ++M) {
            int dm = static_cast<int>(sub6.st_by_sz[M + 4].size());
            Gsz[M + 4].assign(dm * dm, 0.0);
        }
        std::vector<double> Vbuf;
        for (int side = 0; side < 2; ++side) {
            for (const auto& sl : pmaps6[side].slices) {
                Vbuf.resize(sl.na * sl.ne);
                for (int i = 0; i < sl.na * sl.ne; ++i) Vbuf[i] = v[sl.tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sl.na, sl.na, sl.ne, 0.25,
                            Vbuf.data(), sl.ne, Vbuf.data(), sl.ne, 1.0, Gsz[sl.M + 4].data(), sl.na);
            }
        }
        std::vector<double> GW4S;
        sub6.pullback_sz(Gsz, GW4S);
        std::vector<double> g(N_P, 0.0);
        std::copy(GW4S.begin(), GW4S.end(), g.begin() + off_W4S);
        return g;
    };

    auto grad_L33D_kQ0 = [&](const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        M2Data GMH2D, GMH3D, GMV;
        std::vector<double> GMH_top(d4, 0.0), GW4S(sub6.n_w4_params, 0.0), Vbuf, Gblk;
        for (int e = 0; e < 4; ++e) {
            auto& Gdst = (e == 0) ? GMH3D.PP : (e == 1 ? GMH_top : GMV.PP);
            for (int sidx = 0; sidx < 9; ++sidx) {
                int na = emaps4[e].n_act[sidx], ne = emaps4[e].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = emaps4[e].idx_tab[sidx]; const auto& pc = emaps4[e].pair_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[pc[a] * d2 + pc[b]] += Gblk[a * na + b];
            }
        }
        auto rot = conj_d2(R90_2, GMH_top, false);
        for (int i = 0; i < d4; ++i) GMH3D.PP[i] += rot[i];
        proj2.project_horiz(GMH3D.PP); proj2.project_vert(GMV.PP);
        return pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, 0.0, 0.0, 0.0, 0.0);
    };

    auto grad_L33D_kQ1 = [&](int qs, const std::vector<double>& v) {
        Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
        Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
        M2Data GMH2D, GMH3D, GMV;
        std::vector<double> GMH_top_PQ(d2, 0.0), GW4S(sub6.n_w4_params, 0.0), Vbuf, Gblk;
        for (int e = 0; e < 2; ++e) {
            auto& Gdst = (e == 0) ? GMH3D.PP : GMV.PP;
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
            auto& Gdst = (ip == 0) ? GMH_top_PQ : GMV.PQ[qs];
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = smaps3[ip].n_act[sidx], ne = smaps3[ip].n_env[sidx]; if (na == 0 || ne == 0) continue;
                const auto& tab = smaps3[ip].idx_tab[sidx]; const auto& ac = smaps3[ip].act_codes[sidx];
                Vbuf.resize(na * ne); Gblk.assign(na * na, 0.0);
                for (int i = 0; i < na * ne; ++i) Vbuf[i] = v[tab[i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na, na, ne, 0.5, Vbuf.data(), ne, Vbuf.data(), ne, 0.0, Gblk.data(), na);
                for (int a = 0; a < na; ++a) for (int b = 0; b < na; ++b) Gdst[ac[a] * d + ac[b]] += Gblk[a * na + b];
            }
        }
        GMH3D.PQ[qs] = conj_d(pb.R90, GMH_top_PQ, false);
        proj2.project_horiz(GMH3D.PP); proj2.project_vert(GMV.PP);
        proj1.project(GMH3D.PQ[qs], false); proj1.project(GMV.PQ[qs], true);
        return pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, 0.0, 0.0, 0.0, 0.0);
    };

    struct SmallCut { double eval; std::vector<double> g; };
    auto eval_L32D_L4_small = [&](const M2Data& lMH, const std::vector<double>& lW4S, double lwv, double lwq) {
        std::array<std::vector<double>, NQ> MPQ_V, MQP_H, MQP_V;
        for (int q = 0; q < NQ; ++q) {
            MPQ_V[q] = conj_d(pb.R90, lMH.PQ[q], false);
            MQP_H[q] = conj_d(pb.R180, lMH.PQ[q], false);
            MQP_V[q] = conj_d(pb.R90, MQP_H[q], false);
        }
        std::vector<SmallCut> worsts; double min_ge2 = 1e30;
        // 1. L3_2D kQ=2 adjacent
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = s2; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * lMH.QQ[qq_idx(s2, s3)] - 2.0 * lwq;
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                int kv = (rdm23_to_sub6[a1] < 0) + (rdm23_to_sub6[b1] < 0);
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * lMH.PP[(a1 * d + b1) * d2 + (a2 * d + b2)];
                    if (b1 == b2) val += 0.5 * MPQ_V[s2][a1 * d + a2];
                    if (a1 == a2) val += 0.5 * MPQ_V[s3][b1 * d + b2];
                    if (r == c) val += shift - kv * lwv;
                    H[c * n_pp0 + r] = val;
                }
            }
            std::vector<double> ev(n_pp0); char jz = 'V', ul = 'U'; __LAPACK_int N = n_pp0, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, H.data(), &N, ev.data(), work.data(), &lw, &info);
            min_ge2 = std::min(min_ge2, ev[0]);
            if (ev[0] < 0.02) {
                Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
                Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
                M2Data GMH2D, GMH3D, GMV; std::vector<double> GW4S(sub6.n_w4_params, 0.0);
                std::array<std::vector<double>, NQ> GMV1; for (int q = 0; q < NQ; ++q) GMV1[q].assign(d2, 0.0);
                const double* v = &H[0]; double gwv = 0.0;
                for (int r = 0; r < n_pp0; ++r) {
                    int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second; double vr = v[r];
                    gwv -= ((rdm23_to_sub6[a1] < 0) + (rdm23_to_sub6[b1] < 0)) * vr * vr;
                    for (int c = 0; c < n_pp0; ++c) {
                        int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second; double w = vr * v[c];
                        GMH2D.PP[(a1 * d + b1) * d2 + (a2 * d + b2)] += 0.5 * w;
                        if (b1 == b2) GMV1[s2][a1 * d + a2] += 0.5 * w;
                        if (a1 == a2) GMV1[s3][b1 * d + b2] += 0.5 * w;
                    }
                }
                GMH2D.QQ[qq_idx(s2, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) { GMH2D.PQ[q] = conj_d(pb.R90, GMV1[q], true); proj1.project(GMH2D.PQ[q], false); }
                proj2.project_horiz(GMH2D.PP);
                worsts.push_back({ev[0], pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, gwv, -2.0, 0.0, 0.0)});
            }
        }
        // 2. L3_2D kQ=2 diagonal
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = s1; s2 < NQ; ++s2) {
            std::vector<double> H0(d2), H3(d2);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                double d_pen = (r == c) ? (-(rdm23_to_sub6[r] < 0) * lwv - lwq) : 0.0;
                H0[c * d + r] = 0.5 * (lMH.PQ[s1][r * d + c] + MPQ_V[s2][r * d + c]) + d_pen;
                H3[c * d + r] = 0.5 * (MQP_H[s2][r * d + c] + MQP_V[s1][r * d + c]) + d_pen;
            }
            std::vector<double> ev0(d), ev3(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            dsyev_(&jz, &ul, &N, H3.data(), &N, ev3.data(), work.data(), &lw, &info);
            double tot = ev0[0] + ev3[0]; min_ge2 = std::min(min_ge2, tot);
            if (tot < 0.02) {
                Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
                Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
                M2Data GMH2D, GMH3D, GMV; std::vector<double> GW4S(sub6.n_w4_params, 0.0);
                std::array<std::vector<double>, NQ> GMV1, GQH, GQV;
                for (int q = 0; q < NQ; ++q) { GMV1[q].assign(d2, 0.0); GQH[q].assign(d2, 0.0); GQV[q].assign(d2, 0.0); }
                double gwv = 0.0;
                for (int r = 0; r < d; ++r) {
                    gwv -= (rdm23_to_sub6[r] < 0) * (H0[r] * H0[r] + H3[r] * H3[r]);
                    for (int c = 0; c < d; ++c) {
                        double w0 = 0.5 * H0[r] * H0[c], w3 = 0.5 * H3[r] * H3[c];
                        GMH2D.PQ[s1][r * d + c] += w0; GMV1[s2][r * d + c] += w0;
                        GQH[s2][r * d + c] += w3;      GQV[s1][r * d + c] += w3;
                    }
                }
                for (int q = 0; q < NQ; ++q) {
                    auto t1 = conj_d(pb.R90, GMV1[q], true);
                    auto t2 = conj_d(pb.R180, GQH[q], true);
                    auto t3 = conj_d(pb.R180, conj_d(pb.R90, GQV[q], true), true);
                    for (int i = 0; i < d2; ++i) GMH2D.PQ[q][i] += t1[i] + t2[i] + t3[i];
                    proj1.project(GMH2D.PQ[q], false);
                }
                worsts.push_back({tot, pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, gwv, -2.0, 0.0, 0.0)});
            }
        }
        // 3. L3_2D kQ=3
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H0(d2); double shift = 0.5 * (lMH.QQ[qq_idx(s2, s3)] + lMH.QQ[qq_idx(s1, s3)]) - 3.0 * lwq;
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                double d_pen = (r == c) ? shift - (rdm23_to_sub6[r] < 0) * lwv : 0.0;
                H0[c * d + r] = 0.5 * (lMH.PQ[s1][r * d + c] + MPQ_V[s2][r * d + c]) + d_pen;
            }
            std::vector<double> ev0(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            min_ge2 = std::min(min_ge2, ev0[0]);
            if (ev0[0] < 0.02) {
                Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
                Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
                M2Data GMH2D, GMH3D, GMV; std::vector<double> GW4S(sub6.n_w4_params, 0.0);
                std::array<std::vector<double>, NQ> GMV1; for (int q = 0; q < NQ; ++q) GMV1[q].assign(d2, 0.0);
                double gwv = 0.0;
                for (int r = 0; r < d; ++r) {
                    gwv -= (rdm23_to_sub6[r] < 0) * H0[r] * H0[r];
                    for (int c = 0; c < d; ++c) {
                        double w0 = 0.5 * H0[r] * H0[c]; GMH2D.PQ[s1][r * d + c] += w0; GMV1[s2][r * d + c] += w0;
                    }
                }
                GMH2D.QQ[qq_idx(s2, s3)] += 0.5; GMH2D.QQ[qq_idx(s1, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) {
                    auto t1 = conj_d(pb.R90, GMV1[q], true);
                    for (int i = 0; i < d2; ++i) GMH2D.PQ[q][i] += t1[i];
                    proj1.project(GMH2D.PQ[q], false);
                }
                worsts.push_back({ev0[0], pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, gwv, -3.0, 0.0, 0.0)});
            }
        }
        // 4. L3_2D kQ=4
        for (int s0 = 0; s0 < NQ; ++s0) for (int s1 = 0; s1 < NQ; ++s1)
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            double val = 0.5 * (lMH.QQ[qq_idx(s0,s1)] + lMH.QQ[qq_idx(s2,s3)] + lMH.QQ[qq_idx(s0,s2)] + lMH.QQ[qq_idx(s1,s3)]) - 4.0 * lwq;
            min_ge2 = std::min(min_ge2, val);
            if (val < 0.02) {
                std::vector<double> g(N_P, 0.0);
                size_t om = off_MH2D + d4 + NQ * d2;
                g[om + qq_idx(s0,s1)] += 0.5; g[om + qq_idx(s2,s3)] += 0.5;
                g[om + qq_idx(s0,s2)] += 0.5; g[om + qq_idx(s1,s3)] += 0.5;
                g[off_wq] -= 4.0;
                worsts.push_back({val, std::move(g)});
            }
        }
        // 5. L4_2D k_Q^(6) >= 1 exact conditions
        {
            double val = 0.5 * lwv; min_ge2 = std::min(min_ge2, val);
            if (val < 0.02) { std::vector<double> g(N_P, 0.0); g[off_wv] = 0.5; worsts.push_back({val, std::move(g)}); }
            val = 0.5 * lwq; min_ge2 = std::min(min_ge2, val);
            if (val < 0.02) { std::vector<double> g(N_P, 0.0); g[off_wq] = 0.5; worsts.push_back({val, std::move(g)}); }
        }
        for (int S = 0; S <= 4; ++S) {
            int m = sub6.mults[S];
            std::vector<double> A(m * m);
            for (int r = 0; r < m; ++r) for (int c = 0; c < m; ++c) A[c * m + r] = lW4S[sub6.w4_off[S] + r * m + c];
            std::vector<double> ev(m); char jz = 'V', ul = 'U'; __LAPACK_int N = m, lw = -1, info = 0; double wk = 0;
            dsyev_(&jz, &ul, &N, A.data(), &N, ev.data(), &wk, &lw, &info);
            lw = static_cast<__LAPACK_int>(wk); std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, A.data(), &N, ev.data(), work.data(), &lw, &info);
            double val_v = 0.25 * (ev[0] + lwv), val_q = 0.25 * (ev[0] + lwq);
            min_ge2 = std::min({min_ge2, val_v, val_q});
            if (val_v < 0.02 || val_q < 0.02) {
                std::vector<double> GW4S(sub6.n_w4_params, 0.0);
                for (int r = 0; r < m; ++r) for (int c = 0; c < m; ++c)
                    GW4S[sub6.w4_off[S] + r * m + c] = 0.25 * A[r] * A[c];
                sub6.project_w4(GW4S);
                if (val_v < 0.02) {
                    std::vector<double> g(N_P, 0.0); std::copy(GW4S.begin(), GW4S.end(), g.begin() + off_W4S); g[off_wv] = 0.25;
                    worsts.push_back({val_v, std::move(g)});
                }
                if (val_q < 0.02) {
                    std::vector<double> g(N_P, 0.0); std::copy(GW4S.begin(), GW4S.end(), g.begin() + off_W4S); g[off_wq] = 0.25;
                    worsts.push_back({val_q, std::move(g)});
                }
            }
        }
        std::sort(worsts.begin(), worsts.end(), [](const SmallCut& a, const SmallCut& b) { return a.eval < b.eval; });
        if (worsts.size() > 8) worsts.resize(8);
        return std::make_pair(min_ge2, std::move(worsts));
    };

    auto eval_L33D_ge2 = [&](const M2Data& lMH3, const M2Data& lMV) {
        std::array<std::vector<double>, NQ> MH_top_PQ, MH_top_QP;
        for (int q = 0; q < NQ; ++q) {
            MH_top_PQ[q] = conj_d(pb.R90, lMH3.PQ[q], true);
            MH_top_QP[q] = conj_d(pb.R90, conj_d(pb.R180, lMH3.PQ[q], false), true);
        }
        std::vector<SmallCut> worsts; double min_ge2 = 1e30;
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = s2; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * lMH3.QQ[qq_idx(s2, s3)];
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * lMH3.PP[(a1 * d + b1) * d2 + (a2 * d + b2)];
                    if (b1 == b2) val += 0.5 * lMV.PQ[s2][a1 * d + a2];
                    if (a1 == a2) val += 0.5 * lMV.PQ[s3][b1 * d + b2];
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
                Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
                Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
                M2Data GMH2D, GMH3D, GMV; std::vector<double> GW4S(sub6.n_w4_params, 0.0);
                const double* v = &H[0];
                for (int r = 0; r < n_pp0; ++r) {
                    int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second; double vr = v[r];
                    for (int c = 0; c < n_pp0; ++c) {
                        int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second; double w = vr * v[c];
                        GMH3D.PP[(a1 * d + b1) * d2 + (a2 * d + b2)] += 0.5 * w;
                        if (b1 == b2) GMV.PQ[s2][a1 * d + a2] += 0.5 * w;
                        if (a1 == a2) GMV.PQ[s3][b1 * d + b2] += 0.5 * w;
                    }
                }
                GMH3D.QQ[qq_idx(s2, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) proj1.project(GMV.PQ[q], true);
                proj2.project_horiz(GMH3D.PP);
                worsts.push_back({ev[0], pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, 0.0, 0.0, 0.0, 0.0)});
            }
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H(n_pp0 * n_pp0, 0.0); double shift = 0.5 * lMV.QQ[qq_idx(s1, s3)];
            for (int r = 0; r < n_pp0; ++r) {
                int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second;
                for (int c = 0; c < n_pp0; ++c) {
                    int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second;
                    double val = 0.5 * lMV.PP[(a1 * d + b1) * d2 + (a2 * d + b2)];
                    if (b1 == b2) val += 0.5 * lMH3.PQ[s1][a1 * d + a2];
                    if (a1 == a2) val += 0.5 * MH_top_PQ[s3][b1 * d + b2];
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
                Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
                Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
                M2Data GMH2D, GMH3D, GMV; std::vector<double> GW4S(sub6.n_w4_params, 0.0), Gtop(d2, 0.0);
                const double* v = &H[0];
                for (int r = 0; r < n_pp0; ++r) {
                    int a1 = pp_sz0[r].first, b1 = pp_sz0[r].second; double vr = v[r];
                    for (int c = 0; c < n_pp0; ++c) {
                        int a2 = pp_sz0[c].first, b2 = pp_sz0[c].second; double w = vr * v[c];
                        GMV.PP[(a1 * d + b1) * d2 + (a2 * d + b2)] += 0.5 * w;
                        if (b1 == b2) GMH3D.PQ[s1][a1 * d + a2] += 0.5 * w;
                        if (a1 == a2) Gtop[b1 * d + b2] += 0.5 * w;
                    }
                }
                auto gt_rot = conj_d(pb.R90, Gtop, false);
                for (int i = 0; i < d2; ++i) GMH3D.PQ[s3][i] += gt_rot[i];
                GMV.QQ[qq_idx(s1, s3)] += 0.5;
                for (int q = 0; q < NQ; ++q) proj1.project(GMH3D.PQ[q], false);
                proj2.project_vert(GMV.PP);
                worsts.push_back({ev[0], pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, 0.0, 0.0, 0.0, 0.0)});
            }
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) {
            std::vector<double> H0(d2), H3(d2);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                H0[c * d + r] = 0.5 * (lMH3.PQ[s1][r * d + c] + lMV.PQ[s2][r * d + c]);
                H3[c * d + r] = 0.5 * (MH_top_QP[s2][r * d + c] + lMV.PQ[s1][r * d + c]);
            }
            std::vector<double> ev0(d), ev3(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            dsyev_(&jz, &ul, &N, H3.data(), &N, ev3.data(), work.data(), &lw, &info);
            double tot = ev0[0] + ev3[0]; min_ge2 = std::min(min_ge2, tot);
            if (tot < 0.02) {
                Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
                Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
                M2Data GMH2D, GMH3D, GMV; std::vector<double> GW4S(sub6.n_w4_params, 0.0), GtopQP(d2, 0.0);
                for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                    double w0 = 0.5 * H0[r] * H0[c], w3 = 0.5 * H3[r] * H3[c];
                    GMH3D.PQ[s1][r * d + c] += w0; GMV.PQ[s2][r * d + c] += w0;
                    GtopQP[r * d + c] += w3;       GMV.PQ[s1][r * d + c] += w3;
                }
                auto t3 = conj_d(pb.R180, conj_d(pb.R90, GtopQP, false), true);
                for (int i = 0; i < d2; ++i) GMH3D.PQ[s2][i] += t3[i];
                for (int q = 0; q < NQ; ++q) { proj1.project(GMH3D.PQ[q], false); proj1.project(GMV.PQ[q], true); }
                worsts.push_back({tot, pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, 0.0, 0.0, 0.0, 0.0)});
            }
        }
        for (int s1 = 0; s1 < NQ; ++s1) for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            std::vector<double> H0(d2); double shift = 0.5 * (lMH3.QQ[qq_idx(s2, s3)] + lMV.QQ[qq_idx(s1, s3)]);
            for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c)
                H0[c * d + r] = 0.5 * (lMH3.PQ[s1][r * d + c] + lMV.PQ[s2][r * d + c]) + (r == c ? shift : 0.0);
            std::vector<double> ev0(d), work(4 * d); char jz = 'V', ul = 'U'; __LAPACK_int N = d, lw = 4 * d, info = 0;
            dsyev_(&jz, &ul, &N, H0.data(), &N, ev0.data(), work.data(), &lw, &info);
            min_ge2 = std::min(min_ge2, ev0[0]);
            if (ev0[0] < 0.02) {
                Mat256 G4ev = mat256_zero(), G4od = mat256_zero(), GWP = mat256_zero(), GWB = mat256_zero(), GO4R = mat256_zero(), GWC = mat256_zero();
                Op12 G6, GW6; G6.init(pt12); GW6.init(pt12);
                M2Data GMH2D, GMH3D, GMV; std::vector<double> GW4S(sub6.n_w4_params, 0.0);
                for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) {
                    double w0 = 0.5 * H0[r] * H0[c]; GMH3D.PQ[s1][r * d + c] += w0; GMV.PQ[s2][r * d + c] += w0;
                }
                GMH3D.QQ[qq_idx(s2, s3)] += 0.5; GMV.QQ[qq_idx(s1, s3)] += 0.5;
                proj1.project(GMH3D.PQ[s1], false); proj1.project(GMV.PQ[s2], true);
                worsts.push_back({ev0[0], pack(G4ev, G4od, GWP, GWB, GO4R, GWC, GMH2D, GMH3D, GMV, G6, GW6, GW4S, 0.0, 0.0, 0.0, 0.0)});
            }
        }
        for (int s0 = 0; s0 < NQ; ++s0) for (int s1 = 0; s1 < NQ; ++s1)
        for (int s2 = 0; s2 < NQ; ++s2) for (int s3 = 0; s3 < NQ; ++s3) {
            double val = 0.5 * (lMH3.QQ[qq_idx(s0,s1)] + lMH3.QQ[qq_idx(s2,s3)] + lMV.QQ[qq_idx(s0,s2)] + lMV.QQ[qq_idx(s1,s3)]);
            min_ge2 = std::min(min_ge2, val);
            if (val < 0.02) {
                std::vector<double> g(N_P, 0.0);
                size_t omh = off_MH3D + d4 + NQ * d2, omv = off_MV + d4 + NQ * d2;
                g[omh + qq_idx(s0,s1)] += 0.5; g[omh + qq_idx(s2,s3)] += 0.5;
                g[omv + qq_idx(s0,s2)] += 0.5; g[omv + qq_idx(s1,s3)] += 0.5;
                worsts.push_back({val, std::move(g)});
            }
        }
        std::sort(worsts.begin(), worsts.end(), [](const SmallCut& a, const SmallCut& b) { return a.eval < b.eval; });
        if (worsts.size() > 6) worsts.resize(6);
        return std::make_pair(min_ge2, std::move(worsts));
    };

    // 14 Lanczos oracles:
    // [0]=L2_V(Cube8), [1..3]=L1(Se=0,1,2), [4]=L2_H(Rect2x4),
    // [5]=L3_2D_kQ0, [6..8]=L3_2D_kQ1(0..2), [9]=L4_2D(SuperRect4x6),
    // [10]=L3_3D_kQ0, [11..13]=L3_3D_kQ1(0..2)
    constexpr int N_RITZ = 16;
    struct OracleOut {
        std::array<RitzResult, N_RITZ> ritz;
        double min_ge2_2d, min_ge2_3d;
        std::vector<SmallCut> ge2_cuts;
        double f_min() const {
            double m = std::min(min_ge2_2d, min_ge2_3d);
            for (int k = 0; k < N_RITZ; ++k) m = std::min(m, ritz[k].lam_min);
            return m;
        }
    };

    auto eval_oracle = [&](const std::vector<double>& x, std::array<std::vector<double>, N_RITZ>& wv,
                           int max_it, int n_keep, uint64_t seed) {
        Mat256 lO4ev, lO4od, lWP, lWB, lO4R, lWC, lWV; Op12 lO6, lW6; lO6.init(pt12); lW6.init(pt12);
        M2Data lMH2, lMH3, lMV; std::vector<double> lW4S, lVred;
        double lwv = 0.0, lwq = 0.0, lcv0 = 0.0, lalpha = 0.0, lct1 = 0.0, lct2 = 0.0;
        unpack(x, lO4ev, lO4od, lWP, lWB, lO4R, lWC, lMH2, lMH3, lMV, lO6, lW6, lW4S, lwv, lwq, lcv0, lalpha, lWV, lct1, lct2, lVred);
        VsqOps lVsq = vsq8.expand(proj8, lVred);
        bool has_vsq = (mat256_norm(lVsq.Vz) > 1e-13 || mat256_norm(lVsq.Vp) > 1e-13);
        auto W4_sz = sub6.expand_sz(lW4S);

        std::vector<double> MHtot_PP0(n_pp0 * n_pp0, 0.0), MV_PP0(n_pp0 * n_pp0, 0.0);
        for (int r = 0; r < n_pp0; ++r) for (int c = 0; c < n_pp0; ++c) {
            int idx = (pp_sz0[r].first * d + pp_sz0[r].second) * d2 + (pp_sz0[c].first * d + pp_sz0[c].second);
            MHtot_PP0[r * n_pp0 + c] = lMH2.PP[idx] + lMH3.PP[idx];
            MV_PP0[r * n_pp0 + c]    = lMV.PP[idx];
        }
        std::array<std::vector<double>, NQ> MHtot_PQ, MHtot_QP;
        std::array<double, 6> MHtot_QQ{};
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

        // [0] L2_V = Cube8_3D
        SparseMat256 sm_WC = SparseMat256::from_dense(lWC);
        std::array<SparseMat256, 4> sm_WV_rot, sm_Vz_rot, sm_Vp_rot, sm_Vm_rot;
        for (int r = 0; r < 4; ++r) {
            sm_WV_rot[r] = SparseMat256::from_dense(proj8.apply_rot(r, lWV));
            if (has_vsq) {
                sm_Vz_rot[r] = SparseMat256::from_dense(proj8.apply_rot(r, lVsq.Vz));
                sm_Vp_rot[r] = SparseMat256::from_dense(proj8.apply_rot(r, lVsq.Vp));
                sm_Vm_rot[r] = SparseMat256::from_dense(proj8.apply_rot(r, lVsq.Vm));
            }
        }
        auto mv_L2V = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            const int dim = static_cast<int>(sp16.states.size()); vy.assign(dim, 0.0);
            std::array<std::vector<double>, 8> pt_vx;
            for (int dd = 0; dd < 8; ++dd) apply_pt_dimer16(dd, vx, pt_vx[dd]);
            int nt = 4; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
            const double hc = 0.25 * lalpha * h_tot;
            const double ha = -lct1, hd = -2.0 * lct2;
            for (int t = 0; t < nt; ++t) {
                int lo = t * ch, hi = std::min(dim, lo + ch); if (lo >= hi) break;
                ts.emplace_back([&, lo, hi]() {
                    for (int k = lo; k < hi; ++k) {
                        uint32_t s = sp16.states[k]; double acc = 0.0;
                        { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
                          for (const auto& [col, val] : sm_WC.rows[p]) acc += 0.5 * val * vx[sp16.state_to_idx[base | r2x4_A.scatter[col]]];
                          for (int r = 0; r < 4; ++r) {
                              const auto& pv = pt_vx[bot_partner_top[r]];
                              for (const auto& [col, val] : sm_WV_rot[r].rows[p])
                                  acc -= val * pv[sp16.state_to_idx[base | r2x4_A.scatter[col]]];
                          } }
                        { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
                          for (const auto& [col, val] : sm_WC.rows[p]) acc += 0.5 * val * vx[sp16.state_to_idx[base | r2x4_B.scatter[col]]];
                          for (int r = 0; r < 4; ++r) {
                              const auto& pv = pt_vx[top_partner_bot[r]];
                              for (const auto& [col, val] : sm_WV_rot[r].rows[p])
                                  acc -= val * pv[sp16.state_to_idx[base | r2x4_B.scatter[col]]];
                          } }
                        if (has_vsq) {
                            auto apply_vsq_cube = [&](const SquareEmbed& sq, const std::array<int, 4>& partners) {
                                int p = sq.extract(s); uint32_t base = s & sq.mask_clear;
                                for (int r = 0; r < 4; ++r) {
                                    int d_p = partners[r];
                                    int b0 = (s >> (2*d_p)) & 1, b1 = (s >> (2*d_p+1)) & 1;
                                    double tz = double(b0 + b1) - 1.0;
                                    uint32_t m0 = 1u << (2*d_p), m1 = 1u << (2*d_p+1);
                                    if (std::abs(tz) > 0.5) {
                                        for (const auto& [col, val] : sm_Vz_rot[r].rows[p])
                                            acc -= tz * val * vx[sp16.state_to_idx[base | sq.scatter[col]]];
                                    }
                                    if (!b0 || !b1) {
                                        for (const auto& [col, val] : sm_Vp_rot[r].rows[p]) {
                                            uint32_t sm = base | sq.scatter[col];
                                            if (!b0) acc -= 0.5 * val * vx[sp16.state_to_idx[sm | m0]];
                                            if (!b1) acc -= 0.5 * val * vx[sp16.state_to_idx[sm | m1]];
                                        }
                                    }
                                    if (b0 || b1) {
                                        for (const auto& [col, val] : sm_Vm_rot[r].rows[p]) {
                                            uint32_t sm = base | sq.scatter[col];
                                            if (b0) acc -= 0.5 * val * vx[sp16.state_to_idx[sm ^ m0]];
                                            if (b1) acc -= 0.5 * val * vx[sp16.state_to_idx[sm ^ m1]];
                                        }
                                    }
                                }
                            };
                            apply_vsq_cube(r2x4_A, bot_partner_top);
                            apply_vsq_cube(r2x4_B, top_partner_bot);
                        }
                        for (auto [u, v] : cube_vert_spins) {
                            bool bu = (s >> u) & 1, bv = (s >> v) & 1;
                            if (bu == bv) acc += 0.25 * hc * vx[k];
                            else { acc -= 0.25 * hc * vx[k]; acc += 0.5 * hc * vx[sp16.state_to_idx[s ^ ((1u << u) | (1u << v))]]; }
                        }
                        if (std::abs(ha) > 1e-15) {
                            for (auto [u, v] : cube_adj_spins) {
                                bool bu = (s >> u) & 1, bv = (s >> v) & 1;
                                if (bu == bv) acc += 0.25 * ha * vx[k];
                                else { acc -= 0.25 * ha * vx[k]; acc += 0.5 * ha * vx[sp16.state_to_idx[s ^ ((1u << u) | (1u << v))]]; }
                            }
                        }
                        if (std::abs(hd) > 1e-15) {
                            for (auto [u, v] : cube_diag_spins) {
                                bool bu = (s >> u) & 1, bv = (s >> v) & 1;
                                if (bu == bv) acc += 0.25 * hd * vx[k];
                                else { acc -= 0.25 * hd * vx[k]; acc += 0.5 * hd * vx[sp16.state_to_idx[s ^ ((1u << u) | (1u << v))]]; }
                            }
                        }
                        vy[k] = acc;
                    }
                });
            }
            for (auto& th : ts) th.join();
            apply_m2_16(vx, vy, MV_PP0, MV_PQ_pc, MV_PQ_pc, lMV.QQ, -0.5);
        };

        // [1..3, 14..15] L1 = D_2-sym Diamond11_3D (all 5 (Se, n_ud) sectors!)
        std::array<SparseMat256, 3> sm_sq_nud; // identical on all 4 squares since O4_ev == O4_od!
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
        auto make_mv1 = [&](int Se, int n_ud) {
            return [&, Se, n_ud](const std::vector<double>& vx, std::vector<double>& vy) {
                const auto& sp = sp_env[Se]; vy.assign(sp.dim, 0.0);
                double const_shift = double(n_ud) * lcv0;
                double pt0_coeff = -2.0 * lcv0;
                const auto& sm_cur = sm_sq_nud[n_ud];
                const double c_dim[9] = {0.5 * h_d11, lct1, lct2, lct1, lct1, lct2, lct1, lct2, lct2};
                int nt = 10; std::vector<std::thread> ts;
                for (int im = 0; im <= 2 * Se; ++im) {
                    int M_env = im - Se, off = sp.m_offset[im];
                    int n = static_cast<int>(sp.states_m[im].size()), ch = (n + nt - 1) / nt;
                    ts.clear();
                    for (int t = 0; t < nt; ++t) {
                        int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                        ts.emplace_back([&, im, M_env, off, lo, hi]() {
                            double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                            double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                            for (int k = lo; k < hi; ++k) {
                                uint32_t s = sp.states_m[im][k];
                                double acc = const_shift * vx[off + k];
                                for (int q = 0; q < 4; ++q) {
                                    int p = sqs[q].extract(s); uint32_t base = s & sqs[q].mask_clear;
                                    for (const auto& [col, val] : sm_cur.rows[p])
                                        acc += val * vx[off + sp.state_to_idx_18[base | sqs[q].scatter[col]]];
                                    if (Se > 0 && has_vsq) {
                                        if (M_env != 0) {
                                            for (const auto& [col, val] : sm_Vz_rot[0].rows[p])
                                                acc += double(M_env) * val * vx[off + sp.state_to_idx_18[base | sqs[q].scatter[col]]];
                                        }
                                        if (c_p > 0) {
                                            int off_p = sp.m_offset[im + 1];
                                            for (const auto& [col, val] : sm_Vp_rot[0].rows[p])
                                                acc += 0.5 * c_p * val * vx[off_p + sp.state_to_idx_18[base | sqs[q].scatter[col]]];
                                        }
                                        if (c_m > 0) {
                                            int off_m = sp.m_offset[im - 1];
                                            for (const auto& [col, val] : sm_Vm_rot[0].rows[p])
                                                acc += 0.5 * c_m * val * vx[off_m + sp.state_to_idx_18[base | sqs[q].scatter[col]]];
                                        }
                                    }
                                }
                                int b0 = s & 1, b1 = (s >> 1) & 1;
                                if (b0 == b1) acc += pt0_coeff * vx[off + k];
                                else acc += 0.5 * pt0_coeff * (vx[off + k] + vx[off + sp.state_to_idx_18[s ^ 3u]]);
                                if (Se > 0) {
                                    for (int did = 0; did < 9; ++did) {
                                        double cc = c_dim[did];
                                        if (std::abs(cc) < 1e-15) continue;
                                        int db0 = (s >> (2*did)) & 1, db1 = (s >> (2*did+1)) & 1;
                                        double tz = (db0 + db1) - 1.0;
                                        acc += cc * tz * M_env * vx[off + k];
                                        uint32_t m0 = 1u << (2*did), m1 = 1u << (2*did+1);
                                        if (c_m > 0) {
                                            int off_m = sp.m_offset[im - 1];
                                            if (!db0) acc += 0.5 * cc * c_m * vx[off_m + sp.state_to_idx_18[s | m0]];
                                            if (!db1) acc += 0.5 * cc * c_m * vx[off_m + sp.state_to_idx_18[s | m1]];
                                        }
                                        if (c_p > 0) {
                                            int off_p = sp.m_offset[im + 1];
                                            if (db0) acc += 0.5 * cc * c_p * vx[off_p + sp.state_to_idx_18[s ^ m0]];
                                            if (db1) acc += 0.5 * cc * c_p * vx[off_p + sp.state_to_idx_18[s ^ m1]];
                                        }
                                    }
                                }
                                vy[off + k] = acc;
                            }
                        });
                    }
                    for (auto& th : ts) th.join();
                }
                std::vector<double> Xbuf, Ybuf;
                for (int r = 0; r < 4; ++r) {
                    const Op12& op = (r < 2) ? R1_0 : R1_2;
                    for (const auto& sl : rects_env[Se][r].slices) {
                        Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0,
                                    op.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                        for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
                    }
                }
            };
        };

        // [4] L2_H = Rect2x4
        Mat256 M_rA = mat256_zero(), M_rB = mat256_zero(), lO4R_180 = proj8.apply_r180(lO4R);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            M_rA[i][j] = 0.25 * lWP[i][j] + lO4R[i][j];
            M_rB[i][j] = 0.25 * lWP[i][j] + lO4R_180[i][j];
        }
        SparseMat256 sm_rA = SparseMat256::from_dense(M_rA), sm_rB = SparseMat256::from_dense(M_rB), sm_WB = SparseMat256::from_dense(lWB);
        auto mv_L2H = [&](const std::vector<double>& vx, std::vector<double>& vy) {
            const int dim = static_cast<int>(sp16.states.size()); vy.assign(dim, 0.0);
            int nt = 4; std::vector<std::thread> ts; int ch = (dim + nt - 1) / nt;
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
            apply_m2_16(vx, vy, MHtot_PP0, MHtot_PQ_pc, MHtot_QP_pc, MHtot_QQ, -1.0);
        };

        auto make_mv4 = [&](const std::array<const std::vector<double>*, 4>& e_mats, bool with_w4) {
            std::array<std::array<std::vector<double>, 9>, 4> M4_blk;
            for (int e = 0; e < 4; ++e) {
                const auto& Mref = *e_mats[e];
                for (int sidx = 0; sidx < 9; ++sidx) {
                    int na = emaps4[e].n_act[sidx]; M4_blk[e][sidx].resize(na * na);
                    const auto& pc = emaps4[e].pair_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) M4_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * d2 + pc[c]];
                }
            }
            return [&, M4_blk, with_w4](const std::vector<double>& vx, std::vector<double>& vy) {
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
                if (with_w4) {
                    int dm0 = static_cast<int>(sub6_to_dim4.size());
                    std::vector<double> xs(dm0), ys(dm0, 0.0);
                    for (int i = 0; i < dm0; ++i) xs[i] = vx[sub6_to_dim4[i]];
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, dm0, dm0, -1.0, W4_sz[4].data(), dm0, xs.data(), 1, 0.0, ys.data(), 1);
                    for (int i = 0; i < dm0; ++i) vy[sub6_to_dim4[i]] += ys[i];
                    for (int i = 0; i < dim4; ++i) if (kv4[i] > 0) vy[i] -= kv4[i] * lwv * vx[i];
                }
            };
        };

        auto make_mv3 = [&](const std::vector<double>& E0, const std::vector<double>& E1,
                            const std::vector<double>& S0, const std::vector<double>& S1, bool with_w4) {
            std::array<std::array<std::vector<double>, 5>, 2> M3_blk, S3_blk;
            for (int e = 0; e < 2; ++e) {
                const auto& Mref = (e == 0) ? E0 : E1;
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = emaps3[e].n_act[sidx]; M3_blk[e][sidx].resize(na * na);
                    const auto& pc = emaps3[e].pair_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) M3_blk[e][sidx][r * na + c] = 0.5 * Mref[pc[r] * d2 + pc[c]];
                }
            }
            for (int ip = 0; ip < 2; ++ip) {
                const auto& Sref = (ip == 0) ? S0 : S1;
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = smaps3[ip].n_act[sidx]; S3_blk[ip][sidx].resize(na * na);
                    const auto& ac = smaps3[ip].act_codes[sidx];
                    for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) S3_blk[ip][sidx][r * na + c] = 0.5 * Sref[ac[r] * d + ac[c]];
                }
            }
            return [&, M3_blk, S3_blk, with_w4](const std::vector<double>& vx, std::vector<double>& vy) {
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
                if (with_w4) for (int i = 0; i < dim3; ++i) vy[i] -= (kv3[i] * lwv + lwq) * vx[i];
            };
        };

        auto mv_L4 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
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
        };

        auto MH2_V = conj_d2(R90_2, lMH2.PP, false);
        auto MH3_top = conj_d2(R90_2, lMH3.PP, true);
        auto mv_L32D_0 = make_mv4({&lMH2.PP, &lMH2.PP, &MH2_V, &MH2_V}, true);
        auto mv_L33D_0 = make_mv4({&lMH3.PP, &MH3_top, &lMV.PP, &lMV.PP}, false);

        std::array<std::vector<double>, NQ> MH2_PQ_V, MH3_PQ_top;
        for (int q = 0; q < NQ; ++q) {
            MH2_PQ_V[q]   = conj_d(pb.R90, lMH2.PQ[q], false);
            MH3_PQ_top[q] = conj_d(pb.R90, lMH3.PQ[q], true);
        }

        static bool checked_init = false;
        if (!checked_init) {
            std::vector<double> y0, y1, y2, y3(dim6, 0.0);
            mv_L2V(sp16.phi_d, y0);
            make_mv1(0, 0)(sp_env[0].phi_d, y1);
            mv_L2H(sp16.phi_d, y2);
            std::vector<double> e0_6(dim6, 0.0); e0_6[zero6] = 1.0; mv_L4(e0_6, y3);
            auto nrm = [](const std::vector<double>& v) { return std::sqrt(cblas_ddot(static_cast<int>(v.size()), v.data(), 1, v.data(), 1)); };
            std::cout << "Sanity ||H|Phi_D>||: L2_V=" << std::scientific << nrm(y0)
                      << " L1(S0)=" << nrm(y1) << " L2_H=" << nrm(y2) << " L4=" << nrm(y3) << std::fixed << std::endl;
            assert(nrm(y0) < 1e-12 && nrm(y1) < 1e-12 && nrm(y2) < 1e-12 && nrm(y3) < 1e-12);
            checked_init = true;
        }

        OracleOut out;
        // Phase A: L2_V + L2_H in parallel (4 threads each)
        {
            std::thread t_v([&]() { out.ritz[0] = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv_L2V, max_it, n_keep, wv[0].empty() ? nullptr : &wv[0], seed + 0); });
            out.ritz[4] = lanczos_vec(static_cast<int>(sp16.states.size()), &sp16.phi_d, -1, mv_L2H, max_it, n_keep, wv[4].empty() ? nullptr : &wv[4], seed + 4);
            t_v.join();
        }
        // Phase B: L1 all 5 (Se, n_ud) sectors sequentially (10 threads each)
        for (int Se = 0; Se < 3; ++Se)
            out.ritz[1 + Se] = lanczos_vec(sp_env[Se].dim, Se == 0 ? &sp_env[0].phi_d : nullptr, -1, make_mv1(Se, Se), max_it, n_keep, wv[1 + Se].empty() ? nullptr : &wv[1 + Se], seed + 1 + Se);
        out.ritz[14] = lanczos_vec(sp_env[0].dim, nullptr, -1, make_mv1(0, 2), std::min(max_it, 60), 2, wv[14].empty() ? nullptr : &wv[14], seed + 14);
        out.ritz[15] = lanczos_vec(sp_env[1].dim, nullptr, -1, make_mv1(1, 2), std::min(max_it, 60), 2, wv[15].empty() ? nullptr : &wv[15], seed + 15);
        // Phase C: L3_2D_0 + L3_3D_0 + L4_2D + L3_2D_kQ1 + L3_3D_kQ1 in parallel, small_sectors on main thread (safe stack!)
        {
            std::vector<std::thread> par;
            par.emplace_back([&]() { out.ritz[5] = lanczos_vec(dim4, nullptr, zero4, mv_L32D_0, max_it, n_keep, wv[5].empty() ? nullptr : &wv[5], seed + 5); });
            par.emplace_back([&]() { out.ritz[10] = lanczos_vec(dim4, nullptr, zero4, mv_L33D_0, max_it, n_keep, wv[10].empty() ? nullptr : &wv[10], seed + 10); });
            par.emplace_back([&]() { out.ritz[9] = lanczos_vec(dim6, nullptr, zero6, mv_L4, max_it, n_keep, wv[9].empty() ? nullptr : &wv[9], seed + 9); });
            for (int q = 0; q < NQ; ++q) {
                par.emplace_back([&, q]() {
                    out.ritz[6 + q] = lanczos_vec(dim3, nullptr, -1, make_mv3(lMH2.PP, MH2_V, lMH2.PQ[q], MH2_PQ_V[q], true), std::min(max_it, 55), 2, wv[6 + q].empty() ? nullptr : &wv[6 + q], seed + 6 + q);
                    out.ritz[11 + q] = lanczos_vec(dim3, nullptr, -1, make_mv3(lMH3.PP, lMV.PP, MH3_PQ_top[q], lMV.PQ[q], false), std::min(max_it, 55), 2, wv[11 + q].empty() ? nullptr : &wv[11 + q], seed + 11 + q);
                });
            }
            auto [m2d, cuts2d] = eval_L32D_L4_small(lMH2, lW4S, lwv, lwq);
            auto [m3d, cuts3d] = eval_L33D_ge2(lMH3, lMV);
            out.min_ge2_2d = m2d; out.min_ge2_3d = m3d;
            out.ge2_cuts = std::move(cuts2d);
            for (auto& c : cuts3d) out.ge2_cuts.push_back(std::move(c));
            for (auto& th : par) th.join();
        }
        return out;
    };

    std::cout << "\n=== PHASE 47a: EXACT 6-CLUSTER + FULL SU(2)-VECTOR V_sq.T_env + D_2 3D VICTORY (g=" << g_test << ", h=" << h_tot << ", N_P=" << N_P << ") ===" << std::endl;
    std::array<std::vector<double>, N_RITZ> wv;
    auto res0 = eval_oracle(theta_c, wv, 70, 4, 31415926535ULL);
    for (int k = 0; k < N_RITZ; ++k) wv[k] = res0.ritz[k].vecs[0];
    double f_c = res0.f_min();
    double best_fc = f_c;
    save_ckpt("phase47a_3d_vsq_best.bin", theta_c, best_fc);
    std::cout << "  init: C8=" << std::scientific << std::setprecision(3) << res0.ritz[0].lam_min
              << " S0=" << res0.ritz[1].lam_min << " S1=" << res0.ritz[2].lam_min << " S2=" << res0.ritz[3].lam_min
              << " L2H=" << res0.ritz[4].lam_min << " 2D0=" << res0.ritz[5].lam_min
              << " L4=" << res0.ritz[9].lam_min << " 3D0=" << res0.ritz[10].lam_min
              << " sm=" << std::min(res0.min_ge2_2d, res0.min_ge2_3d)
              << " f_c=" << f_c << " cv=" << std::fixed << std::setprecision(4) << (CV_SCALE * theta_c[off_CV])
              << " al=" << (ALPHA_SCALE * theta_c[off_ALPHA]) << " wv=" << theta_c[off_wv] << " wq=" << theta_c[off_wq] << std::endl;

    std::vector<Cut> bundle;
    auto add_cuts_from = [&](const std::vector<double>& x_eval, const OracleOut& res, double ref_min) {
        for (int k = 0; k < N_RITZ; ++k) {
            for (size_t r = 0; r < res.ritz[k].evals.size(); ++r) {
                if (r == 0 || res.ritz[k].evals[r] < ref_min + 0.015) {
                    if (r > 0 && bundle.size() > 110) continue;
                    Cut ct;
                    if (k == 0) ct.g = grad_L2V_Cube8(res.ritz[k].vecs[r]);
                    else if (k >= 1 && k <= 3) ct.g = grad_L1_Se(k - 1, k - 1, res.ritz[k].vecs[r]);
                    else if (k == 4) ct.g = grad_L2H_Rect(res.ritz[k].vecs[r]);
                    else if (k == 5) ct.g = grad_L32D_kQ0(res.ritz[k].vecs[r]);
                    else if (k >= 6 && k <= 8) ct.g = grad_L32D_kQ1(k - 6, res.ritz[k].vecs[r]);
                    else if (k == 9) ct.g = grad_L4_2D(res.ritz[k].vecs[r]);
                    else if (k == 10) ct.g = grad_L33D_kQ0(res.ritz[k].vecs[r]);
                    else if (k >= 11 && k <= 13) ct.g = grad_L33D_kQ1(k - 11, res.ritz[k].vecs[r]);
                    else if (k == 14) ct.g = grad_L1_Se(0, 2, res.ritz[k].vecs[r]);
                    else ct.g = grad_L1_Se(1, 2, res.ritz[k].vecs[r]);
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

    double mu = 10.0;
    int consec_null = 0;
    for (int it = 1; it <= max_iters; ++it) {
        int B = static_cast<int>(bundle.size());
        std::vector<double> val_at_c(B, 0.0);
        for (int i = 0; i < B; ++i) {
            val_at_c[i] = bundle[i].c + cblas_ddot(static_cast<int>(N_P), bundle[i].g.data(), 1, theta_c.data(), 1);
            if (val_at_c[i] < f_c - 1e-12) { f_c = val_at_c[i]; mu = std::min(mu, 15.0); consec_null = 0; }
        }
        std::vector<double> Q(B * B, 0.0), e(B, 0.0);
        for (int i = 0; i < B; ++i) {
            e[i] = std::max(0.0, val_at_c[i] - f_c);
            for (int j = i; j < B; ++j) {
                double qij = cblas_ddot(static_cast<int>(N_P), bundle[i].g.data(), 1, bundle[j].g.data(), 1);
                Q[i * B + j] = Q[j * B + i] = qij;
            }
        }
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

        if (delta_model < 3e-6 && mu < 250.0) {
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
            for (int k = 0; k < N_RITZ; ++k) wv[k] = res.ritz[k].vecs[0];
            consec_null = 0;
            if (gain > 0.35 * delta_model) mu = std::max(0.5, mu * 0.72);
            if (f_c > best_fc) {
                best_fc = f_c;
                save_ckpt("phase47a_3d_vsq_best.bin", theta_c, best_fc);
            }
        } else {
            consec_null++;
            if (consec_null >= 3) { mu = std::min(300.0, mu * 1.5); consec_null = 0; }
        }

        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  it " << std::setw(3) << it << (serious ? " [SER]" : " [nul]")
                  << " C8=" << std::scientific << std::setprecision(3) << res.ritz[0].lam_min
                  << " S0=" << res.ritz[1].lam_min << " S1=" << res.ritz[2].lam_min << " S2=" << res.ritz[3].lam_min
                  << " L2H=" << res.ritz[4].lam_min << " 2D0=" << res.ritz[5].lam_min
                  << " L4=" << res.ritz[9].lam_min << " 3D0=" << res.ritz[10].lam_min
                  << " sm=" << std::min(res.min_ge2_2d, res.min_ge2_3d)
                  << " f_c=" << f_c << " dm=" << delta_model
                  << " cv=" << std::fixed << std::setprecision(4) << (CV_SCALE * theta_c[off_CV])
                  << " al=" << (ALPHA_SCALE * theta_c[off_ALPHA])
                  << " ct1=" << (CT_SCALE * theta_c[off_CT1]) << " ct2=" << (CT_SCALE * theta_c[off_CT2])
                  << " s11=" << std::scientific << std::setprecision(2) << std::min(res.ritz[14].lam_min, res.ritz[15].lam_min)
                  << " mu=" << std::fixed << std::setprecision(1) << mu << " (t=" << el << "s)" << std::endl;

        if (bundle.size() >= 135) {
            std::vector<int> ord(B); std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int i, int j) {
                bool ai = alpha_qp[i] > 1e-6, aj = alpha_qp[j] > 1e-6;
                if (ai != aj) return ai > aj;
                return e[i] < e[j];
            });
            std::vector<Cut> nb; nb.reserve(85);
            nb.push_back({c_agg, std::move(g_agg)});
            for (int k = 0; k < std::min(B, 78); ++k) nb.push_back(std::move(bundle[ord[k]]));
            bundle = std::move(nb);
        }
        add_cuts_from(serious ? theta_c : theta_cand, res, f_new);

        if (f_c > 2.5e-4) {
            std::array<std::vector<double>, N_RITZ> dummy;
            auto vc = eval_oracle(theta_c, dummy, 95, 2, 987654321ULL);
            double vc_min = vc.f_min();
            if (vc_min > 5e-5) {
                save_ckpt("phase47a_3d_vsq_positive_630_090.bin", theta_c, vc_min);
                std::cout << "  >>> CONFIRMED PHASE 47a EXACT 3D V_sq.T_env COLD-95 POSITIVE AT (0.630, 0.090)!! "
                          << "(vc_min=" << std::scientific << vc_min << ") <<<" << std::endl;
                break;
            }
        }
    }
    std::cout << "  [FINAL] phase47a best f_c=" << std::scientific << best_fc << std::endl;
    return 0;
}
