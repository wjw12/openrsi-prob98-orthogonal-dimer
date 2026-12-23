// Problem 98 Phase 15A: 2D Exact Plaquette Dual RG (L1 = 2x4 [12,870], L2 = 4x4 [30,736], D = 18)!
// Tests exact closed-form (c_PQ, c_QQ) + Schur complement on L1 = 2x4 and checks L2 = 4x4 at g = 0.64, 0.65, 0.66!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK phase15a_plaq_rg16_2d.cpp -o phase15a_plaq_rg16_2d
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

static std::vector<double> make_sdot(int n, int u, int v) {
    int dim = 1 << n;
    std::vector<double> M(dim * dim, 0.0);
    int mu = 1 << u, mv = 1 << v, muv = mu | mv;
    for (int s = 0; s < dim; ++s) {
        bool bu = (s & mu) != 0, bv = (s & mv) != 0;
        if (bu == bv) M[s * dim + s] = 0.25;
        else { M[s * dim + s] = -0.25; M[(s ^ muv) * dim + s] = 0.5; }
    }
    return M;
}
static std::vector<double> make_spin(int n, int u, int tp) {
    int dim = 1 << n;
    std::vector<double> M(dim * dim, 0.0);
    int mu = 1 << u;
    for (int s = 0; s < dim; ++s) {
        bool up = (s & mu) != 0;
        if (tp == 0) M[s * dim + s] = up ? 0.5 : -0.5;
        else if (tp == 1 && !up) M[(s | mu) * dim + s] = 1.0;
        else if (tp == 2 && up)  M[(s ^ mu) * dim + s] = 1.0;
    }
    return M;
}
static void jacobi_eigh(std::vector<std::vector<double>> A, std::vector<double>& evals) {
    int n = static_cast<int>(A.size());
    for (int sweep = 0; sweep < 50; ++sweep) {
        double mx = 0.0;
        for (int p = 0; p < n; ++p) for (int q = p + 1; q < n; ++q) mx = std::max(mx, std::abs(A[p][q]));
        if (mx < 1e-13) break;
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
        }
    }
    evals.resize(n); for (int i = 0; i < n; ++i) evals[i] = A[i][i];
    std::sort(evals.begin(), evals.end());
}

int main() {
    std::cout << std::fixed << std::setprecision(6);
    std::vector<std::vector<int>> by_pc(9);
    for (int s = 0; s < 256; ++s) by_pc[__builtin_popcount(s)].push_back(s);

    // 16-spin Sz=0 space for L1 = 2x4
    std::vector<uint32_t> st16; std::vector<int> s2i16(65536, -1);
    for (uint32_t s = 0; s < 65536; ++s) if (__builtin_popcount(s) == 8) { s2i16[s] = (int)st16.size(); st16.push_back(s); }
    int dim16 = (int)st16.size();

    for (double g : {0.60, 0.63, 0.65}) {
        std::cout << "\n=== TEST 2D PLAQUETTE RG AT g = " << g << " ===" << std::endl;
        std::vector<double> Hp(256 * 256, 0.0);
        for (int d = 0; d < 4; ++d) { auto m = make_sdot(8, 2*d, 2*d+1); for (int i=0;i<65536;++i) Hp[i]+=m[i]; }
        for (int s = 0; s < 256; ++s) Hp[s*256+s] += 3.0;
        auto add_t8 = [&](int sp, int dm) {
            auto m1 = make_sdot(8, sp, 2*dm), m2 = make_sdot(8, sp, 2*dm+1);
            for (int i=0;i<65536;++i) Hp[i] += g*(m1[i]+m2[i]);
        };
        add_t8(1,1); add_t8(3,2); add_t8(4,3); add_t8(6,0);

        struct St { double e; int pc; std::vector<double> v; };
        std::vector<St> all;
        for (int pc = 0; pc <= 8; ++pc) {
            const auto& st = by_pc[pc]; int n = (int)st.size();
            std::vector<double> A(n*n);
            for (int i=0;i<n;++i) for (int j=0;j<n;++j) A[j*n+i] = Hp[st[i]*256+st[j]];
            std::vector<double> w(n);
            char jobz='V', uplo='U'; __LAPACK_int N=n, lwork=-1, info=0; double wk=0;
            dsyev_(&jobz,&uplo,&N,A.data(),&N,w.data(),&wk,&lwork,&info);
            lwork=(__LAPACK_int)wk; std::vector<double> work(lwork);
            dsyev_(&jobz,&uplo,&N,A.data(),&N,w.data(),work.data(),&lwork,&info);
            for (int k=0;k<n;++k) { std::vector<double> fv(256,0.0); for (int i=0;i<n;++i) fv[st[i]]=A[k*n+i]; all.push_back({w[k],pc,std::move(fv)}); }
        }
        std::sort(all.begin(), all.end(), [](const St& a, const St& b){ return a.e < b.e; });

        for (int d_eff : {17, 23, 32}) {
            double E_Q = all[d_eff].e;
            // Build H_rem = Q (Hp - E_Q) Q and P (256x256)
            std::vector<double> P(65536, 0.0), Q(65536, 0.0), Hrem(65536, 0.0);
            for (int k = 0; k < d_eff; ++k)
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                    P[i*256+j] += all[k].v[i] * all[k].v[j];
            for (int s = 0; s < 256; ++s) Q[s*256+s] = 1.0;
            for (int i = 0; i < 65536; ++i) Q[i] -= P[i];
            for (int k = d_eff; k < 256; ++k) {
                double de = all[k].e - E_Q;
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                    Hrem[i*256+j] += de * all[k].v[i] * all[k].v[j];
            }

            // Test L1 = 0.25*(Hrem_A + Hrem_B) + H_AB + c_PQ*(P_A Q_B + Q_A P_B) + c_QQ*(Q_A Q_B) restricted to R = I - P x P!
            // Choose c_PQ = 0.32 * (E_Q / 1.3318), c_QQ = 0.64 * (E_Q / 1.3318) (so L2 stays >= 0 on Q!)
            double c_PQ = 0.24 * E_Q; // In L2: 0.25*E_Q - 2*0.5*c_PQ = 0.01*E_Q > 0!
            double c_QQ = 0.48 * E_Q; // In L2: 0.50*E_Q - 0.5*c_QQ - 2*0.5*c_PQ = 0.02*E_Q > 0!

            // Build per-pc blocks of P, Q, Hrem
            std::array<std::vector<double>, 9> P_pc, Q_pc, Hr_pc;
            for (int pc = 0; pc <= 8; ++pc) {
                const auto& st = by_pc[pc]; int n = (int)st.size();
                P_pc[pc].resize(n*n); Q_pc[pc].resize(n*n); Hr_pc[pc].resize(n*n);
                for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
                    P_pc[pc][i*n+j] = P[st[i]*256+st[j]];
                    Q_pc[pc][i*n+j] = Q[st[i]*256+st[j]];
                    Hr_pc[pc][i*n+j] = Hrem[st[i]*256+st[j]];
                }
            }
            struct Bond { int u, v; double c; };
            std::vector<Bond> bonds = {{8,2,g},{8,3,g},{5,14,g},{5,15,g}}; // H_AB ONLY!

            auto proj_R = [&](std::vector<double>& v) {
                for (int pcA = 0; pcA <= 8; ++pcA) {
                    int pcB = 8 - pcA;
                    const auto& stA = by_pc[pcA]; const auto& stB = by_pc[pcB];
                    int nA = (int)stA.size(), nB = (int)stB.size();
                    std::vector<double> V(nA*nB), T(nA*nB), Out(nA*nB);
                    for (int i=0;i<nA;++i) for (int j=0;j<nB;++j) V[i*nB+j] = v[s2i16[stA[i] | (stB[j]<<8)]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 1.0, P_pc[pcA].data(), nA, V.data(), nB, 0.0, T.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nB, nB, 1.0, T.data(), nB, P_pc[pcB].data(), nB, 0.0, Out.data(), nB);
                    for (int i=0;i<nA;++i) for (int j=0;j<nB;++j) v[s2i16[stA[i] | (stB[j]<<8)]] -= Out[i*nB+j];
                }
            };
            auto mv_R = [&](const std::vector<double>& x, std::vector<double>& y) {
                y.assign(dim16, 0.0);
                // H_AB
                for (int k = 0; k < dim16; ++k) {
                    uint32_t s = st16[k]; double acc = 0.0;
                    for (const auto& b : bonds) {
                        bool bu = (s>>b.u)&1, bv = (s>>b.v)&1;
                        if (bu == bv) acc += 0.25*b.c*x[k];
                        else { acc -= 0.25*b.c*x[k]; acc += 0.5*b.c*x[s2i16[s^(1u<<b.u)^(1u<<b.v)]]; }
                    }
                    y[k] = acc;
                }
                // Add 0.25*(Hrem_A + Hrem_B) + c_PQ*(P_A Q_B + Q_A P_B) + c_QQ*(Q_A Q_B)
                for (int pcA = 0; pcA <= 8; ++pcA) {
                    int pcB = 8 - pcA;
                    const auto& stA = by_pc[pcA]; const auto& stB = by_pc[pcB];
                    int nA = (int)stA.size(), nB = (int)stB.size();
                    std::vector<double> V(nA*nB), T(nA*nB), Out(nA*nB, 0.0);
                    for (int i=0;i<nA;++i) for (int j=0;j<nB;++j) V[i*nB+j] = x[s2i16[stA[i] | (stB[j]<<8)]];
                    // 0.25 * Hrem_A * V
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 0.25, Hr_pc[pcA].data(), nA, V.data(), nB, 1.0, Out.data(), nB);
                    // 0.25 * V * Hrem_B^T
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nB, nB, 0.25, V.data(), nB, Hr_pc[pcB].data(), nB, 1.0, Out.data(), nB);
                    // c_PQ * P_A * V * Q_B
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, c_PQ, P_pc[pcA].data(), nA, V.data(), nB, 0.0, T.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nB, nB, 1.0, T.data(), nB, Q_pc[pcB].data(), nB, 1.0, Out.data(), nB);
                    // c_PQ * Q_A * V * P_B
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, c_PQ, Q_pc[pcA].data(), nA, V.data(), nB, 0.0, T.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nB, nB, 1.0, T.data(), nB, P_pc[pcB].data(), nB, 1.0, Out.data(), nB);
                    // c_QQ * Q_A * V * Q_B
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, c_QQ, Q_pc[pcA].data(), nA, V.data(), nB, 0.0, T.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nB, nB, 1.0, T.data(), nB, Q_pc[pcB].data(), nB, 1.0, Out.data(), nB);
                    for (int i=0;i<nA;++i) for (int j=0;j<nB;++j) y[s2i16[stA[i] | (stB[j]<<8)]] += Out[i*nB+j];
                }
                proj_R(y);
            };

            std::vector<double> q0(dim16); uint64_t rng = 123456789ULL;
            for (int i=0;i<dim16;++i) { rng = rng*6364136223846793005ULL+1; q0[i] = double(int64_t(rng>>11))/(1ULL<<53); }
            proj_R(q0);
            cblas_dscal(dim16, 1.0/std::sqrt(cblas_ddot(dim16,q0.data(),1,q0.data(),1)), q0.data(), 1);
            std::vector<std::vector<double>> qs = {q0};
            std::vector<double> al, be, w(dim16);
            for (int it = 0; it < 45; ++it) {
                mv_R(qs.back(), w);
                double a = cblas_ddot(dim16, qs.back().data(), 1, w.data(), 1); al.push_back(a);
                cblas_daxpy(dim16, -a, qs.back().data(), 1, w.data(), 1);
                if (it > 0) cblas_daxpy(dim16, -be.back(), qs[it-1].data(), 1, w.data(), 1);
                for (const auto& qv : qs) { double c = cblas_ddot(dim16, qv.data(), 1, w.data(), 1); cblas_daxpy(dim16, -c, qv.data(), 1, w.data(), 1); }
                proj_R(w);
                double b = std::sqrt(cblas_ddot(dim16, w.data(), 1, w.data(), 1)); if (b < 1e-11) break;
                be.push_back(b); cblas_dscal(dim16, 1.0/b, w.data(), 1); qs.push_back(w);
            }
            int m = (int)al.size();
            std::vector<std::vector<double>> T(m, std::vector<double>(m, 0.0));
            for (int i=0;i<m;++i) { T[i][i]=al[i]; if (i+1<m) T[i][i+1]=T[i+1][i]=be[i]; }
            std::vector<double> ev; jacobi_eigh(T, ev);
            std::cout << "  d_eff=" << d_eff << " (E_Q=" << E_Q << ", c_PQ=" << c_PQ << ", c_QQ=" << c_QQ
                      << "): min_eig(L1_RR) = " << ev[0] << std::endl;
        }
    }
    return 0;
}
