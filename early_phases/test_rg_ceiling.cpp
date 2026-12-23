// Quick 5-second diagnostic: What is the EXACT compressed-space (P H P) excitation gap of
// 2D 4x4 (16 dimers = 4 2x2-plaquettes, D=18, dim_Sz0=30,736) at g = 0.64, 0.65, 0.66, 0.67?
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK test_rg_ceiling.cpp -o test_rg_ceiling
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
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
static std::vector<double> make_spin(int n, int u, int tp) { // 0=Sz, 1=S+, 2=S-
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
    // 2x2 plaquette: 0=(0,0)H, 1=(1,0)V, 2=(1,-1)H, 3=(0,-1)V
    // Intra-plaquette triangles: S_{0,1}.T_1, S_{1,1}.T_2, S_{2,0}.T_3, S_{3,0}.T_0
    // Inter-plaquette horizontal edge (A at left, B at right):
    //   S_{B0, 0} . T_{A1}  +  S_{A2, 1} . T_{B3}
    // Inter-plaquette vertical edge (A at top, B at bottom, y_B = y_A - 2):
    //   S_{A2, ...}? Wait: A's bottom dimers are 2=(1,-1)H and 3=(0,-1)V.
    //   B's top dimers are 0'=(0,-2)H and 1'=(1,-2)V.
    //   Triangles between A(top) and B(bottom):
    //     V-dimer A3=(0,-1) bit 1 (S) -> H-dimer B0=(0,-2): S_{A3, 1} . T_{B0}
    //     V-dimer B1=(1,-2) bit 0 (N) -> H-dimer A2=(1,-1): S_{B1, 0} . T_{A2}
    const int d_eff = 17; // 1 |ssss> + 12 triplets + 4 singlets (E_Q = 1.3318)
    for (double g : {0.64, 0.65, 0.66, 0.67, 0.68, 0.69}) {
        std::vector<double> Hp(256 * 256, 0.0);
        for (int d = 0; d < 4; ++d) {
            auto m = make_sdot(8, 2*d, 2*d+1);
            for (int i = 0; i < 65536; ++i) Hp[i] += m[i];
        }
        for (int s = 0; s < 256; ++s) Hp[s * 256 + s] += 3.0;
        auto add_tri = [&](int sp, int dm) {
            auto m1 = make_sdot(8, sp, 2*dm), m2 = make_sdot(8, sp, 2*dm+1);
            for (int i = 0; i < 65536; ++i) Hp[i] += g * (m1[i] + m2[i]);
        };
        add_tri(1, 1); add_tri(3, 2); add_tri(4, 3); add_tri(6, 0);

        // Diagonalize Hp by Sz sector
        std::vector<std::vector<int>> by_pc(9);
        for (int s = 0; s < 256; ++s) by_pc[__builtin_popcount(s)].push_back(s);
        struct St { double e; int sz; std::vector<double> v; };
        std::vector<St> all;
        for (int pc = 0; pc <= 8; ++pc) {
            const auto& st = by_pc[pc]; int n = static_cast<int>(st.size());
            std::vector<double> A(n * n);
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A[j * n + i] = Hp[st[i] * 256 + st[j]];
            std::vector<double> w(n);
            char jobz = 'V', uplo = 'U'; __LAPACK_int N = n, lwork = -1, info = 0; double wkopt = 0.0;
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
            lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
            dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
            for (int k = 0; k < n; ++k) {
                std::vector<double> fv(256, 0.0);
                for (int i = 0; i < n; ++i) fv[st[i]] = A[k * n + i];
                all.push_back({w[k], pc - 4, std::move(fv)});
            }
        }
        std::sort(all.begin(), all.end(), [](const St& a, const St& b) {
            if (std::abs(a.e - b.e) > 1e-10) return a.e < b.e;
            return a.sz < b.sz;
        });

        // Build W (d_eff x 256)
        std::vector<double> W(d_eff * 256, 0.0), E_diag(d_eff, 0.0);
        std::vector<int> sz(d_eff);
        for (int k = 0; k < d_eff; ++k) {
            E_diag[k] = all[k].e; sz[k] = all[k].sz;
            for (int s = 0; s < 256; ++s) W[k * 256 + s] = all[k].v[s];
        }

        auto proj_op = [&](const std::vector<double>& O256) {
            std::vector<double> tmp(d_eff * 256, 0.0), out(d_eff * d_eff, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d_eff, 256, 256, 1.0, W.data(), 256, O256.data(), 256, 0.0, tmp.data(), 256);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, d_eff, d_eff, 256, 1.0, tmp.data(), 256, W.data(), 256, 0.0, out.data(), d_eff);
            return out;
        };
        auto proj_S = [&](int sp, int tp) { return proj_op(make_spin(8, sp, tp)); };
        auto proj_T = [&](int dm, int tp) {
            auto a = make_spin(8, 2*dm, tp), b = make_spin(8, 2*dm+1, tp);
            for (int i = 0; i < 65536; ++i) a[i] += b[i];
            return proj_op(a);
        };

        // Build 2-plaquette interaction matrices H_H (left A, right B) and H_V (top A, bottom B)
        // H_H = g * (T_{A1} . S_{B0,0} + S_{A2,1} . T_{B3})
        // H_V = g * (S_{A3,1} . T_{B0} + T_{A2} . S_{B1,0})
        auto build_pair = [&](const std::array<std::vector<double>,3>& A1, const std::array<std::vector<double>,3>& B1,
                              const std::array<std::vector<double>,3>& A2, const std::array<std::vector<double>,3>& B2) {
            int dd = d_eff * d_eff;
            std::vector<double> M(dd * dd, 0.0);
            auto add_dot = [&](const std::array<std::vector<double>,3>& X, const std::array<std::vector<double>,3>& Y) {
                for (int i1 = 0; i1 < d_eff; ++i1) for (int j1 = 0; j1 < d_eff; ++j1)
                for (int i2 = 0; i2 < d_eff; ++i2) for (int j2 = 0; j2 < d_eff; ++j2) {
                    double v = X[0][i1*d_eff+i2]*Y[0][j1*d_eff+j2]
                             + 0.5*(X[1][i1*d_eff+i2]*Y[2][j1*d_eff+j2] + X[2][i1*d_eff+i2]*Y[1][j1*d_eff+j2]);
                    M[(i1*d_eff+j1)*dd + (i2*d_eff+j2)] += g * v;
                }
            };
            add_dot(A1, B1); add_dot(A2, B2);
            return M;
        };
        std::array<std::vector<double>,3> TA1, SB0, SA2, TB3, SA3, TB0, TA2, SB1;
        for (int tp = 0; tp < 3; ++tp) {
            TA1[tp] = proj_T(1, tp); SB0[tp] = proj_S(0, tp); SA2[tp] = proj_S(5, tp); TB3[tp] = proj_T(3, tp);
            SA3[tp] = proj_S(7, tp); TB0[tp] = proj_T(0, tp); TA2[tp] = proj_T(2, tp); SB1[tp] = proj_S(2, tp);
        }
        auto H_H = build_pair(TA1, SB0, SA2, TB3);
        auto H_V = build_pair(SA3, TB0, TA2, SB1);

        // 4 plaquettes on 2x2 torus (PBC, 16 dimers = 32 spins!):
        // 0=(0,0), 1=(2,0), 2=(0,-2), 3=(2,-2)
        // H edges (with PBC): (0,1), (1,0), (2,3), (3,2)
        // V edges (with PBC): (0,2), (2,0), (1,3), (3,1)
        std::vector<std::array<int,4>> st4;
        std::vector<int> map4(d_eff*d_eff*d_eff*d_eff, -1);
        for (int a=0;a<d_eff;++a) for (int b=0;b<d_eff;++b) for (int c=0;c<d_eff;++c) for (int d=0;d<d_eff;++d) {
            if (sz[a]+sz[b]+sz[c]+sz[d] == 0) {
                int code = ((a*d_eff+b)*d_eff+c)*d_eff+d;
                map4[code] = static_cast<int>(st4.size());
                st4.push_back({a,b,c,d});
            }
        }
        int dim = static_cast<int>(st4.size()), zero_idx = map4[0];

        // Edge maps for PBC (8 edges) vs OBC (4 edges)
        struct EMap { std::array<std::vector<int>,5> tab, pc; std::array<int,5> na{}, ne{}; };
        const int eu[8] = {0,1,2,3, 0,2,1,3}, ev[8] = {1,0,3,2, 2,0,3,1};
        const int et[8] = {0,0,0,0, 1,1,1,1};
        std::array<EMap, 8> em;
        for (int e = 0; e < 8; ++e) {
            int u = eu[e], v = ev[e];
            int ep[2], p = 0; for (int k = 0; k < 4; ++k) if (k != u && k != v) ep[p++] = k;
            for (int sp = -2; sp <= 2; ++sp) {
                int sidx = sp + 2;
                std::vector<std::pair<int,int>> act, env;
                for (int a = 0; a < d_eff; ++a) for (int b = 0; b < d_eff; ++b) {
                    if (sz[a]+sz[b] == sp) act.emplace_back(a, b);
                    if (sz[a]+sz[b] == -sp) env.emplace_back(a, b);
                }
                em[e].na[sidx] = static_cast<int>(act.size()); em[e].ne[sidx] = static_cast<int>(env.size());
                em[e].pc[sidx].resize(act.size());
                for (size_t a = 0; a < act.size(); ++a) em[e].pc[sidx][a] = act[a].first * d_eff + act[a].second;
                em[e].tab[sidx].resize(act.size() * env.size());
                for (size_t a = 0; a < act.size(); ++a) for (size_t b = 0; b < env.size(); ++b) {
                    int cfg[4]; cfg[u]=act[a].first; cfg[v]=act[a].second; cfg[ep[0]]=env[b].first; cfg[ep[1]]=env[b].second;
                    em[e].tab[sidx][a*env.size()+b] = map4[((cfg[0]*d_eff+cfg[1])*d_eff+cfg[2])*d_eff+cfg[3]];
                }
            }
        }
        std::array<std::array<std::vector<double>, 5>, 2> Hblk;
        int dd = d_eff * d_eff;
        for (int tp = 0; tp < 2; ++tp) {
            const auto& Href = (tp == 0) ? H_H : H_V;
            for (int sidx = 0; sidx < 5; ++sidx) {
                int na = em[tp == 0 ? 0 : 4].na[sidx];
                const auto& pc = em[tp == 0 ? 0 : 4].pc[sidx];
                Hblk[tp][sidx].resize(na * na);
                for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c)
                    Hblk[tp][sidx][r*na+c] = Href[pc[r]*dd + pc[c]];
            }
        }

        // Lanczos (PBC 4x4 = 16 dimers!)
        auto mv = [&](const std::vector<double>& x, std::vector<double>& y) {
            for (int k = 0; k < dim; ++k)
                y[k] = (E_diag[st4[k][0]] + E_diag[st4[k][1]] + E_diag[st4[k][2]] + E_diag[st4[k][3]]) * x[k];
            std::vector<double> Xb, Yb;
            for (int e = 0; e < 8; ++e) {
                int tp = et[e];
                for (int sidx = 0; sidx < 5; ++sidx) {
                    int na = em[e].na[sidx], ne = em[e].ne[sidx];
                    if (na == 0 || ne == 0) continue;
                    const auto& tab = em[e].tab[sidx];
                    Xb.resize(na*ne); Yb.resize(na*ne);
                    for (int i = 0; i < na*ne; ++i) Xb[i] = x[tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, na, ne, na, 1.0, Hblk[tp][sidx].data(), na, Xb.data(), ne, 0.0, Yb.data(), ne);
                    for (int i = 0; i < na*ne; ++i) y[tab[i]] += Yb[i];
                }
            }
        };
        std::vector<double> q0(dim); uint64_t rng = 123456789ULL;
        for (int i = 0; i < dim; ++i) { rng = rng*6364136223846793005ULL+1; q0[i] = double(int64_t(rng>>11))/(1ULL<<53); }
        q0[zero_idx] = 0.0;
        double n0 = std::sqrt(cblas_ddot(dim, q0.data(), 1, q0.data(), 1));
        cblas_dscal(dim, 1.0/n0, q0.data(), 1);
        std::vector<std::vector<double>> qs = {q0};
        std::vector<double> al, be, w(dim);
        for (int it = 0; it < 50; ++it) {
            mv(qs.back(), w); w[zero_idx] = 0.0;
            double a = cblas_ddot(dim, qs.back().data(), 1, w.data(), 1); al.push_back(a);
            cblas_daxpy(dim, -a, qs.back().data(), 1, w.data(), 1);
            if (it > 0) cblas_daxpy(dim, -be.back(), qs[it-1].data(), 1, w.data(), 1);
            for (const auto& qv : qs) { double c = cblas_ddot(dim, qv.data(), 1, w.data(), 1); cblas_daxpy(dim, -c, qv.data(), 1, w.data(), 1); }
            w[zero_idx] = 0.0;
            double b = std::sqrt(cblas_ddot(dim, w.data(), 1, w.data(), 1)); if (b < 1e-11) break;
            be.push_back(b); cblas_dscal(dim, 1.0/b, w.data(), 1); qs.push_back(w);
        }
        int m = static_cast<int>(al.size());
        std::vector<std::vector<double>> T(m, std::vector<double>(m, 0.0));
        for (int i = 0; i < m; ++i) { T[i][i] = al[i]; if (i+1 < m) T[i][i+1] = T[i+1][i] = be[i]; }
        std::vector<double> evals_T; jacobi_eigh(T, evals_T);
        std::cout << "2D 4x4 PBC (16 dimers, D=17, dim=" << dim << ") g=" << g
                  << ": E_1 = " << evals_T[0] << ", E_2 = " << evals_T[1] << ", E_3 = " << evals_T[2] << std::endl;
    }
    return 0;
}
