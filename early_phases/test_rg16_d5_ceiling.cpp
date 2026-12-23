// 3-second test: 2D 4x4 (16 dimers = 8 blocks of 2 dimers) compressed to D=4 (|ss> + lower triplet)
// and 4x4 OBC (4 plaquettes of 2x2, D=17) ceiling check!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK test_rg16_d5_ceiling.cpp -o test_rg16_d5_ceiling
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

// Check 2D 4x4 PBC with 8 2-dimer blocks (D=4: |ss> + lower triplet) AND 4x4 OBC (4 plaquettes, D=17)
int main() {
    std::cout << std::fixed << std::setprecision(6);

    // Part 1: 4x4 OBC (4 plaquettes of 2x2, D=17) with H = 0.25 sum H_plaq + 0.5 sum H_edge (4 internal edges)
    // Wait: on 4x4 OBC, there are 4 plaquettes and 4 internal edges: (0,1)H, (2,3)H, (0,2)V, (1,3)V.
    // H_OBC = 0.25*(Hp0+Hp1+Hp2+Hp3) + 0.5*(H01+H23+H02+H13) -> same ratio (1 plaq : 2 edges) as 4x4 PBC!
    std::cout << "=== Part 1: 4x4 OBC (4 plaquettes, D=17) ===" << std::endl;
    for (double g : {0.64, 0.65, 0.66, 0.67}) {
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
        const int D = 17;
        std::vector<double> E(D); std::vector<int> sz(D);
        std::vector<double> V(D * 256);
        for (int k=0;k<D;++k) { E[k]=all[k].e; sz[k]=all[k].pc-4; for (int s=0;s<256;++s) V[k*256+s]=all[k].v[s]; }

        // Spin operators on 8 spins projected to D x D
        auto proj_spin = [&](int sp, int tp) {
            std::vector<double> M(256*256, 0.0);
            int mask = 1 << sp;
            for (int s=0;s<256;++s) {
                bool up = (s & mask) != 0;
                if (tp == 0) M[s*256+s] = up ? 0.5 : -0.5;
                else if (tp == 1 && !up) M[(s|mask)*256+s] = 1.0;
                else if (tp == 2 && up)  M[(s^mask)*256+s] = 1.0;
            }
            std::vector<double> tmp(D*256, 0.0), out(D*D, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, 256, 256, 1.0, V.data(), 256, M.data(), 256, 0.0, tmp.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, D, D, 256, 1.0, tmp.data(), 256, V.data(), 256, 0.0, out.data(), D);
            return out;
        };
        auto proj_T = [&](int dm, int tp) {
            auto a = proj_spin(2*dm, tp), b = proj_spin(2*dm+1, tp);
            for (int i=0;i<D*D;++i) a[i] += b[i];
            return a;
        };
        // H_horiz(A, B): g * (S_{B.0,0} . T_{A.1} + S_{A.2,1} . T_{B.3})
        // H_vert(A, C) [A above C]: g * (S_{C.0,1}? wait: A=(0,0)H,(1,0)V,(1,-1)H,(0,-1)V, C=(0,-2)H,(1,-2)V,(1,-3)H,(0,-3)V)
        // Between A (bottom: 3=(0,-1)V, 2=(1,-1)H) and C (top: 0=(0,-2)H, 1=(1,-2)V):
        //   3(V) bottom spin 7 interacts with C.0(H) = T_{C.0}: S_{A.3,1}.T_{C.0} -> (7, 0)
        //   C.1(V) top spin 2 interacts with A.2(H) = T_{A.2}: S_{C.1,0}.T_{A.2} -> (2, 2)
        auto make_edge = [&](int spA, int dmB, int dmA, int spB) {
            std::vector<double> H(D*D * D*D, 0.0);
            auto add_dot = [&](const std::array<std::vector<double>,3>& A, const std::array<std::vector<double>,3>& B, double c) {
                for (int i1=0;i1<D;++i1) for (int i2=0;i2<D;++i2)
                for (int j1=0;j1<D;++j1) for (int j2=0;j2<D;++j2) {
                    double v = A[0][i1*D+i2]*B[0][j1*D+j2] + 0.5*(A[1][i1*D+i2]*B[2][j1*D+j2] + A[2][i1*D+i2]*B[1][j1*D+j2]);
                    H[(i1*D+j1)*D*D + (i2*D+j2)] += c * v;
                }
            };
            std::array<std::vector<double>,3> sA, tB, tA, sB;
            for (int tp=0;tp<3;++tp) { sA[tp]=proj_spin(spA,tp); tB[tp]=proj_T(dmB,tp); tA[tp]=proj_T(dmA,tp); sB[tp]=proj_spin(spB,tp); }
            add_dot(sA, tB, g);
            add_dot(tA, sB, g);
            return H;
        };
        auto H_horiz = make_edge(5, 3, 1, 0); // A.d2 spin 5 . T_{B.d3} + T_{A.d1} . S_{B.d0,0}
        auto H_vert  = make_edge(7, 0, 2, 2); // A.d3 spin 7 . T_{C.d0} + T_{A.d2} . S_{C.d1,0}

        std::vector<std::array<uint8_t,4>> st; std::vector<int> s2i(D*D*D*D, -1);
        for (int a=0;a<D;++a) for (int b=0;b<D;++b) for (int c=0;c<D;++c) for (int d=0;d<D;++d)
            if (sz[a]+sz[b]+sz[c]+sz[d]==0) { s2i[((a*D+b)*D+c)*D+d]=(int)st.size(); st.push_back({(uint8_t)a,(uint8_t)b,(uint8_t)c,(uint8_t)d}); }
        int dim = (int)st.size();

        auto apply_edge = [&](const std::vector<double>& He, int u, int v, double w, const std::vector<double>& x, std::vector<double>& y) {
            for (int k=0;k<dim;++k) {
                int cfg[4] = {st[k][0], st[k][1], st[k][2], st[k][3]};
                int r = cfg[u]*D + cfg[v];
                int sz_uv = sz[cfg[u]] + sz[cfg[v]];
                double acc = 0.0;
                for (int a=0;a<D;++a) for (int b=0;b<D;++b) {
                    if (sz[a]+sz[b] != sz_uv) continue;
                    double val = He[r*D*D + a*D+b];
                    if (std::abs(val) < 1e-13) continue;
                    int ncfg[4] = {cfg[0],cfg[1],cfg[2],cfg[3]}; ncfg[u]=a; ncfg[v]=b;
                    acc += val * x[s2i[((ncfg[0]*D+ncfg[1])*D+ncfg[2])*D+ncfg[3]]];
                }
                y[k] += w * acc;
            }
        };
        auto mv = [&](const std::vector<double>& x, std::vector<double>& y) {
            y.assign(dim, 0.0);
            for (int k=0;k<dim;++k) y[k] = 0.25 * (E[st[k][0]] + E[st[k][1]] + E[st[k][2]] + E[st[k][3]]) * x[k];
            apply_edge(H_horiz, 0, 1, 0.5, x, y);
            apply_edge(H_horiz, 2, 3, 0.5, x, y);
            apply_edge(H_vert,  0, 2, 0.5, x, y);
            apply_edge(H_vert,  1, 3, 0.5, x, y);
            y[0] = 0.0;
        };
        std::vector<double> q0(dim); uint64_t rng=999;
        for (int i=1;i<dim;++i) { rng=rng*6364136223846793005ULL+1; q0[i]=double(int64_t(rng>>11))/(1ULL<<53); }
        q0[0]=0.0; cblas_dscal(dim, 1.0/std::sqrt(cblas_ddot(dim,q0.data(),1,q0.data(),1)), q0.data(), 1);
        std::vector<std::vector<double>> qs={q0}; std::vector<double> al, be, w(dim);
        for (int it=0;it<45;++it) {
            mv(qs.back(), w);
            double a=cblas_ddot(dim,qs.back().data(),1,w.data(),1); al.push_back(a);
            cblas_daxpy(dim,-a,qs.back().data(),1,w.data(),1);
            if (it>0) cblas_daxpy(dim,-be.back(),qs[it-1].data(),1,w.data(),1);
            for (const auto& qv : qs) { double c=cblas_ddot(dim,qv.data(),1,w.data(),1); cblas_daxpy(dim,-c,qv.data(),1,w.data(),1); }
            w[0]=0.0;
            double b=std::sqrt(cblas_ddot(dim,w.data(),1,w.data(),1)); if (b<1e-11) break;
            be.push_back(b); cblas_dscal(dim,1.0/b,w.data(),1); qs.push_back(w);
        }
        int m=(int)al.size(); std::vector<std::vector<double>> T(m, std::vector<double>(m,0.0));
        for (int i=0;i<m;++i) { T[i][i]=al[i]; if (i+1<m) T[i][i+1]=T[i+1][i]=be[i]; }
        std::vector<double> ev; jacobi_eigh(T, ev);
        std::cout << "  g=" << g << " (dim_Sz0=" << dim << "): 4x4 OBC E1 = " << ev[0] << std::endl;
    }
    return 0;
}
