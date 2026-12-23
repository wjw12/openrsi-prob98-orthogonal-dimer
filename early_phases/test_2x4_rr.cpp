// 2-second test: On 2x4 (two 2x2 plaquettes, dim_Sz0 = 12,870), is H_L1 restricted to R = (I - P x P) PSD?!
// With boundary-weighted PT (0.5 on the 4 boundary dimers, 0.0 on the 4 outer dimers) vs uniform 0.25*H_plaq!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK test_2x4_rr.cpp -o test_2x4_rr
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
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
    double g = 0.65;
    // Plaquette A: 0=(0,0)H, 1=(1,0)V, 2=(1,-1)H, 3=(0,-1)V (boundary with B: 1, 2)
    // Plaquette B: 4=(2,0)H, 5=(3,0)V, 6=(3,-1)H, 7=(2,-1)V (boundary with A: 4, 7)
    // Intra-A triangles: (1,1), (3,2), (4,3), (6,0)
    // Intra-B triangles: (9,5), (11,6), (12,7), (14,4)
    // Inter-AB triangles: S_{4,0}.T_1 = (8, 1) and S_{2,1}.T_7 = (5, 7)
    std::vector<double> Hp(256 * 256, 0.0);
    for (int d = 0; d < 4; ++d) { auto m = make_sdot(8, 2*d, 2*d+1); for (int i=0;i<65536;++i) Hp[i]+=m[i]; }
    for (int s = 0; s < 256; ++s) Hp[s*256+s] += 3.0;
    auto add_t8 = [&](int sp, int dm) {
        auto m1 = make_sdot(8, sp, 2*dm), m2 = make_sdot(8, sp, 2*dm+1);
        for (int i=0;i<65536;++i) Hp[i] += g*(m1[i]+m2[i]);
    };
    add_t8(1,1); add_t8(3,2); add_t8(4,3); add_t8(6,0);

    std::vector<std::vector<int>> by_pc(9);
    for (int s = 0; s < 256; ++s) by_pc[__builtin_popcount(s)].push_back(s);
    struct St { double e; int pc; std::vector<double> v; };
    std::vector<St> all;
    for (int pc = 0; pc <= 8; ++pc) {
        const auto& st = by_pc[pc]; int n = static_cast<int>(st.size());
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

    // Build 16-spin Sz=0 space
    std::vector<uint32_t> states; std::vector<int> s2i(65536, -1);
    for (uint32_t s = 0; s < 65536; ++s) if (__builtin_popcount(s) == 8) { s2i[s] = (int)states.size(); states.push_back(s); }
    int dim = (int)states.size();

    // Test both uniform (w_bnd=0.25, w_out=0.25) and boundary-weighted (w_bnd=0.50, w_out=0.00)
    // and also with w_tri_intra = 0.25 vs 0.50 (wait: intra-plaquette triangles appear in 4 edges -> 0.25 each,
    // EXCEPT the 2 triangles touching boundary dimers? No, all 4 intra-plaquette triangles are in 4 edges -> 0.25 each).
    for (double w_bnd : {0.25, 0.50}) {
        double w_out = 0.50 - w_bnd;
        // Build sparse bonds for H_2x4
        struct Bond { int u, v; double c; };
        std::vector<Bond> bonds;
        double const_shift = 0.0;
        double w_pt[8] = {w_out, w_bnd, w_bnd, w_out, w_bnd, w_out, w_out, w_bnd};
        for (int d = 0; d < 8; ++d) if (w_pt[d] > 0) { bonds.push_back({2*d, 2*d+1, w_pt[d]}); const_shift += 0.75 * w_pt[d]; }
        auto add_t16 = [&](int sp, int dm, double c) { bonds.push_back({sp, 2*dm, c}); bonds.push_back({sp, 2*dm+1, c}); };
        // Intra-A (w=0.25)
        add_t16(1,1,0.25*g); add_t16(3,2,0.25*g); add_t16(4,3,0.25*g); add_t16(6,0,0.25*g);
        // Intra-B (w=0.25)
        add_t16(9,5,0.25*g); add_t16(11,6,0.25*g); add_t16(12,7,0.25*g); add_t16(14,4,0.25*g);
        // Inter-AB (w=1.0)
        add_t16(8,1,g); add_t16(5,7,g);

        for (int d_eff : {17, 23, 32}) {
            // Build P_A (256x256)
            std::vector<double> P(65536, 0.0);
            for (int k = 0; k < d_eff; ++k)
                for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                    P[i*256+j] += all[k].v[i] * all[k].v[j];
            // Project out P x P: R v = v - (P x P) v
            // Note: s = sA + 256 * sB, pc(sA) + pc(sB) = 8
            auto proj_R = [&](std::vector<double>& v) {
                std::vector<double> pv(dim, 0.0);
                for (int pcA = 0; pcA <= 8; ++pcA) {
                    int pcB = 8 - pcA;
                    const auto& stA = by_pc[pcA]; const auto& stB = by_pc[pcB];
                    int nA = (int)stA.size(), nB = (int)stB.size();
                    std::vector<double> PA(nA*nA), PB(nB*nB), V(nA*nB), T(nA*nB), Out(nA*nB);
                    for (int i=0;i<nA;++i) for (int j=0;j<nA;++j) PA[i*nA+j] = P[stA[i]*256+stA[j]];
                    for (int i=0;i<nB;++i) for (int j=0;j<nB;++j) PB[i*nB+j] = P[stB[i]*256+stB[j]];
                    for (int i=0;i<nA;++i) for (int j=0;j<nB;++j) V[i*nB+j] = v[s2i[stA[i] | (stB[j] << 8)]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, nA, 1.0, PA.data(), nA, V.data(), nB, 0.0, T.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nB, nB, 1.0, T.data(), nB, PB.data(), nB, 0.0, Out.data(), nB);
                    for (int i=0;i<nA;++i) for (int j=0;j<nB;++j) v[s2i[stA[i] | (stB[j] << 8)]] -= Out[i*nB+j];
                }
            };
            auto mv = [&](const std::vector<double>& x, std::vector<double>& y) {
                y.assign(dim, 0.0);
                for (int k = 0; k < dim; ++k) {
                    uint32_t s = states[k]; double acc = const_shift * x[k];
                    for (const auto& b : bonds) {
                        bool bu = (s >> b.u) & 1, bv = (s >> b.v) & 1;
                        if (bu == bv) acc += 0.25 * b.c * x[k];
                        else { acc -= 0.25 * b.c * x[k]; acc += 0.5 * b.c * x[s2i[s ^ (1u<<b.u) ^ (1u<<b.v)]]; }
                    }
                    y[k] = acc;
                }
                proj_R(y);
            };
            std::vector<double> q0(dim); uint64_t rng = 123456789ULL;
            for (int i=0;i<dim;++i) { rng = rng*6364136223846793005ULL+1; q0[i] = double(int64_t(rng>>11))/(1ULL<<53); }
            proj_R(q0);
            cblas_dscal(dim, 1.0/std::sqrt(cblas_ddot(dim,q0.data(),1,q0.data(),1)), q0.data(), 1);
            std::vector<std::vector<double>> qs = {q0};
            std::vector<double> al, be, w(dim);
            for (int it = 0; it < 45; ++it) {
                mv(qs.back(), w);
                double a = cblas_ddot(dim, qs.back().data(), 1, w.data(), 1); al.push_back(a);
                cblas_daxpy(dim, -a, qs.back().data(), 1, w.data(), 1);
                if (it > 0) cblas_daxpy(dim, -be.back(), qs[it-1].data(), 1, w.data(), 1);
                for (const auto& qv : qs) { double c = cblas_ddot(dim, qv.data(), 1, w.data(), 1); cblas_daxpy(dim, -c, qv.data(), 1, w.data(), 1); }
                proj_R(w);
                double b = std::sqrt(cblas_ddot(dim, w.data(), 1, w.data(), 1)); if (b < 1e-11) break;
                be.push_back(b); cblas_dscal(dim, 1.0/b, w.data(), 1); qs.push_back(w);
            }
            int m = (int)al.size();
            std::vector<std::vector<double>> T(m, std::vector<double>(m, 0.0));
            for (int i=0;i<m;++i) { T[i][i]=al[i]; if (i+1<m) T[i][i+1]=T[i+1][i]=be[i]; }
            std::vector<double> ev; jacobi_eigh(T, ev);
            std::cout << "w_bnd=" << w_bnd << ", d_eff=" << d_eff << " (E_Q=" << all[d_eff].e
                      << "): min_eig(R H_2x4 R) = " << ev[0] << std::endl;
        }
    }
    return 0;
}
