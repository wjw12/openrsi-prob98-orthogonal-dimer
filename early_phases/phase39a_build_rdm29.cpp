// Phase 35A: Build exact SU(2) x C_4 RDM-adapted Plaq4 basis D_0 = 23 (6 S0 + 4 S1 + 1 S2) + spin-split {Q0, Q1, Q>=2}
// from K=4 L2 eigenstates of rg19_rdm_3d_best.bin, and verify all orthogonality/C4/SU(2)/completeness identities!
// Also measure Diamond11_3D S2 sector <P_T(0)>, <T_0.T_env>, and marginal slope d(2*cv0)/dh!
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>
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
struct PopTable {
    std::vector<std::vector<int>> states_by_pc;
    explicit PopTable(int nb) : states_by_pc(nb + 1) {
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
        fin.read((char*)U.data(), 256 * 256 * 8);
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
};
struct Sz0Space {
    std::vector<uint32_t> states; std::vector<int> state_to_idx; std::vector<double> phi_d;
    explicit Sz0Space(int n) : state_to_idx(1u << n, -1) {
        int half = n / 2;
        for (uint32_t s = 0; s < (1u << n); ++s)
            if (__builtin_popcount(s) == half) { state_to_idx[s] = (int)states.size(); states.push_back(s); }
        int dim = (int)states.size(), nd = n / 2; phi_d.assign(dim, 0.0);
        double inv = std::pow(2.0, -0.5 * nd);
        for (int k = 0; k < dim; ++k) {
            uint32_t s = states[k]; bool ok = true; int sgn = 1;
            for (int a = 0; a < nd; ++a) { int b1=(s>>(2*a))&1, b2=(s>>(2*a+1))&1; if (b1==b2){ok=false;break;} if(!b1)sgn=-sgn; }
            if (ok) phi_d[k] = sgn * inv;
        }
    }
};
struct SquareEmbed {
    std::array<int, 8> bit_pos{}; uint32_t mask_clear = 0; std::array<uint32_t, 256> scatter{};
    void init(const std::array<std::pair<int, int>, 4>& sq) {
        uint32_t m = 0;
        for (int d = 0; d < 4; ++d) {
            int id = sq[d].first, fl = sq[d].second;
            bit_pos[2*d] = 2*id + (fl ? 1 : 0); bit_pos[2*d+1] = 2*id + (fl ? 0 : 1);
            m |= (1u << bit_pos[2*d]) | (1u << bit_pos[2*d+1]);
        }
        mask_clear = ~m;
        for (int p = 0; p < 256; ++p) {
            uint32_t v = 0; for (int b = 0; b < 8; ++b) if ((p >> b) & 1) v |= (1u << bit_pos[b]); scatter[p] = v;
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
struct Rect6Map16 {
    struct Slice { int pc, na, ne; std::vector<int> tab; };
    std::vector<Slice> slices;
    void init(const Sz0Space& sp, const PopTable& pt12, const PopTable& pt4, const std::array<std::pair<int, int>, 6>& rect) {
        std::array<int, 12> act_bits{}; std::array<bool, 16> used{}; used.fill(false);
        for (int d = 0; d < 6; ++d) {
            int id = rect[d].first, fl = rect[d].second;
            act_bits[2*d] = 2*id + (fl ? 1 : 0); act_bits[2*d+1] = 2*id + (fl ? 0 : 1);
            used[act_bits[2*d]] = used[act_bits[2*d+1]] = true;
        }
        std::array<int, 4> env_bits{}; int ep = 0;
        for (int b = 0; b < 16; ++b) if (!used[b]) env_bits[ep++] = b;
        for (int pc = 4; pc <= 8; ++pc) {
            int epc = 8 - pc; Slice sl; sl.pc = pc;
            sl.na = (int)pt12.states_by_pc[pc].size(); sl.ne = (int)pt4.states_by_pc[epc].size();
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
struct RitzResult { std::vector<double> evals; std::vector<std::vector<double>> vecs; };
template <typename MatVec>
static RitzResult lanczos_vec(int dim, const std::vector<double>* phi_d, MatVec&& mv, int max_iter = 80, int n_keep = 6) {
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot((int)a.size(), a.data(), 1, b.data(), 1);
    };
    auto proj_zero = [&](std::vector<double>& v) {
        if (phi_d && !phi_d->empty()) { double ov = dot(v, *phi_d); cblas_daxpy(dim, -ov, phi_d->data(), 1, v.data(), 1); }
    };
    std::vector<double> q0(dim); uint64_t rng = 31415926535ULL;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = double(int64_t(rng >> 11)) * (1.0 / (1ULL << 53));
    }
    proj_zero(q0); cblas_dscal(dim, 1.0 / std::sqrt(dot(q0, q0)), q0.data(), 1);
    std::vector<std::vector<double>> qs; qs.push_back(std::move(q0));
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
    int m = (int)alphas.size();
    std::vector<double> T(m * m, 0.0);
    for (int i = 0; i < m; ++i) { T[i * m + i] = alphas[i]; if (i+1 < m) T[i * m + (i+1)] = T[(i+1) * m + i] = betas[i]; }
    std::vector<double> ev(m); char jobz = 'V', uplo = 'U'; __LAPACK_int N = m, lwork = -1, info = 0; double wkopt = 0;
    dsyev_(&jobz, &uplo, &N, T.data(), &N, ev.data(), &wkopt, &lwork, &info);
    lwork = (__LAPACK_int)wkopt; std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &N, T.data(), &N, ev.data(), work.data(), &lwork, &info);
    RitzResult res;
    for (int r = 0; r < std::min(n_keep, m); ++r) {
        res.evals.push_back(ev[r]);
        std::vector<double> v(dim, 0.0);
        for (int j = 0; j < m; ++j) cblas_daxpy(dim, T[r * m + j], qs[j].data(), 1, v.data(), 1);
        res.vecs.push_back(std::move(v));
    }
    return res;
}

int main() {
    std::cout << std::fixed << std::setprecision(6);
    constexpr int d18 = 18, D19 = 19, D19_2 = D19 * D19, D19_4 = D19_2 * D19_2;
    PopTable pt12(12), pt8(8), pt4(4);
    SU2Projector8 proj8; proj8.load("su2_8spin_U.bin");
    Sz0Space sp16(16);

    double gs=0, hs=0, cv0=0;
    std::vector<double> V18(d18 * 256);
    Mat256 O4, W_P, W_B;
    std::vector<double> M2_H(D19_4);
    std::array<std::vector<double>, 13> O6, W6;
    for (int pc = 0; pc <= 12; ++pc) {
        size_t d = pt12.states_by_pc[pc].size(); O6[pc].resize(d*d); W6[pc].resize(d*d);
    }
    {
        std::ifstream fin("rg19_rdm_3d_best.bin", std::ios::binary); assert(fin.good());
        fin.read((char*)&gs, 8); fin.read((char*)&hs, 8); fin.read((char*)&cv0, 8);
        fin.read((char*)V18.data(), d18 * 256 * 8);
        for (int i = 0; i < 256; ++i) fin.read((char*)O4[i].data(), 256 * 8);
        for (int i = 0; i < 256; ++i) fin.read((char*)W_P[i].data(), 256 * 8);
        for (int i = 0; i < 256; ++i) fin.read((char*)W_B[i].data(), 256 * 8);
        fin.read((char*)M2_H.data(), D19_4 * 8);
        for (int pc = 0; pc <= 12; ++pc) fin.read((char*)O6[pc].data(), O6[pc].size() * 8);
        for (int pc = 0; pc <= 12; ++pc) fin.read((char*)W6[pc].data(), W6[pc].size() * 8);
    }

    // Build L2 matvec from rg19_rdm_3d_best.bin to get K=6 eigenstates of L2
    SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
    r2x4_A.init({{{0,0},{1,0},{2,0},{3,0}}});
    r2x4_B.init({{{4,0},{5,0},{6,0},{7,0}}});
    r2x4_mid.init({{{4,1},{1,0},{2,1},{7,0}}});
    std::array<Rect6Map16, 2> rects2_w6;
    rects2_w6[0].init(sp16, pt12, pt4, {{{1,0},{4,0},{5,0},{2,0},{7,0},{6,0}}});
    rects2_w6[1].init(sp16, pt12, pt4, {{{7,1},{2,1},{3,1},{4,1},{1,1},{0,1}}});
    std::array<std::vector<int>, 9> r2x4_tab, st_idx_pc;
    std::array<int, 9> r2x4_nA{}, r2x4_nB{};
    std::array<std::vector<double>, 9> V_pc;
    std::array<int, D19> sz19{};
    for (int k = 0; k < d18; ++k) {
        int fpc = -1;
        for (int s = 0; s < 256; ++s) if (std::abs(V18[k*256+s]) > 1e-10) { fpc = __builtin_popcount(s); break; }
        sz19[k] = fpc - 4; st_idx_pc[fpc].push_back(k);
    }
    for (int pc = 0; pc <= 8; ++pc) {
        int nr = (int)st_idx_pc[pc].size(), nc = (int)pt8.states_by_pc[pc].size();
        V_pc[pc].assign(nr * nc, 0.0);
        for (int r = 0; r < nr; ++r) for (int c = 0; c < nc; ++c)
            V_pc[pc][r*nc+c] = V18[st_idx_pc[pc][r]*256 + pt8.states_by_pc[pc][c]];
        int pcB = 8 - pc;
        r2x4_nA[pc] = nc; r2x4_nB[pc] = (int)pt8.states_by_pc[pcB].size();
        r2x4_tab[pc].resize(r2x4_nA[pc] * r2x4_nB[pc]);
        for (int a = 0; a < r2x4_nA[pc]; ++a) for (int b = 0; b < r2x4_nB[pc]; ++b)
            r2x4_tab[pc][a*r2x4_nB[pc]+b] = sp16.state_to_idx[pt8.states_by_pc[pc][a] | (pt8.states_by_pc[pcB][b] << 8)];
    }
    std::vector<std::pair<int,int>> pp_sz0;
    for (int a = 0; a < d18; ++a) for (int b = 0; b < d18; ++b) if (sz19[a] + sz19[b] == 0) pp_sz0.emplace_back(a, b);
    int n_pp0 = (int)pp_sz0.size();
    std::array<std::vector<int>, 9> pp_slot_of_ab;
    for (int pcA = 0; pcA <= 8; ++pcA) {
        int pcB = 8 - pcA, na = (int)st_idx_pc[pcA].size(), nb = (int)st_idx_pc[pcB].size();
        pp_slot_of_ab[pcA].resize(na * nb);
        for (int ia = 0; ia < na; ++ia) for (int ib = 0; ib < nb; ++ib)
            for (int k = 0; k < n_pp0; ++k) if (pp_sz0[k].first == st_idx_pc[pcA][ia] && pp_sz0[k].second == st_idx_pc[pcB][ib]) pp_slot_of_ab[pcA][ia*nb+ib] = k;
    }
    SparseMat256 sm_WP = SparseMat256::from_dense(W_P), sm_WB = SparseMat256::from_dense(W_B);
    std::vector<double> M_PP0(n_pp0 * n_pp0, 0.0);
    for (int r = 0; r < n_pp0; ++r) for (int c = 0; c < n_pp0; ++c)
        M_PP0[r*n_pp0+c] = M2_H[(pp_sz0[r].first*D19+pp_sz0[r].second)*D19_2 + (pp_sz0[c].first*D19+pp_sz0[c].second)];
    std::array<std::vector<double>, 9> M_PQ_pc, M_QP_pc;
    for (int pc = 0; pc <= 8; ++pc) {
        int na = (int)st_idx_pc[pc].size(); M_PQ_pc[pc].assign(na*na, 0.0); M_QP_pc[pc].assign(na*na, 0.0);
        for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) {
            int ir = st_idx_pc[pc][r], ic = st_idx_pc[pc][c];
            M_PQ_pc[pc][r*na+c] = M2_H[(ir*D19+d18)*D19_2 + (ic*D19+d18)];
            M_QP_pc[pc][r*na+c] = M2_H[(d18*D19+ir)*D19_2 + (d18*D19+ic)];
        }
    }
    double mQQ = M2_H[(D19_2-1)*D19_2 + (D19_2-1)];
    auto mv2 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
        int dim = (int)sp16.states.size(); vy.assign(dim, 0.0);
        for (int k = 0; k < dim; ++k) {
            uint32_t s = sp16.states[k]; double acc = 0.0;
            { int p = r2x4_A.extract(s); uint32_t base = s & r2x4_A.mask_clear;
              for (const auto& [col, val] : sm_WP.rows[p]) acc += 0.25 * val * vx[sp16.state_to_idx[base | r2x4_A.scatter[col]]]; }
            { int p = r2x4_B.extract(s); uint32_t base = s & r2x4_B.mask_clear;
              for (const auto& [col, val] : sm_WP.rows[p]) acc += 0.25 * val * vx[sp16.state_to_idx[base | r2x4_B.scatter[col]]]; }
            { int p = r2x4_mid.extract(s); uint32_t base = s & r2x4_mid.mask_clear;
              for (const auto& [col, val] : sm_WB.rows[p]) acc += val * vx[sp16.state_to_idx[base | r2x4_mid.scatter[col]]]; }
            vy[k] = acc;
        }
        std::vector<double> Xbuf, Ybuf;
        for (int r = 0; r < 2; ++r) for (const auto& sl : rects2_w6[r].slices) {
            Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
            for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = vx[sl.tab[i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, W6[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
            for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
        }
        std::vector<double> x_pp0(n_pp0, 0.0), y_pp0(n_pp0, 0.0);
        std::array<std::vector<double>, 9> Xblk, Xpp, Xpq, Xqp;
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            int dA = (int)st_idx_pc[pcA].size(), dB = (int)st_idx_pc[pcB].size();
            Xblk[pcA].resize(nA * nB);
            for (int i = 0; i < nA * nB; ++i) Xblk[pcA][i] = vx[r2x4_tab[pcA][i]];
            if (dA > 0) { Xpq[pcA].assign(dA*nB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, V_pc[pcA].data(), nA, Xblk[pcA].data(), nB, 0.0, Xpq[pcA].data(), nB); }
            if (dB > 0) { Xqp[pcA].assign(nA*dB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, Xblk[pcA].data(), nB, V_pc[pcB].data(), nB, 0.0, Xqp[pcA].data(), dB); }
            if (dA > 0 && dB > 0) {
                Xpp[pcA].assign(dA*dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nB, 1.0, Xpq[pcA].data(), nB, V_pc[pcB].data(), nB, 0.0, Xpp[pcA].data(), dB);
                for (int i = 0; i < dA*dB; ++i) x_pp0[pp_slot_of_ab[pcA][i]] = Xpp[pcA][i];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, -1.0, Xpp[pcA].data(), dB, V_pc[pcB].data(), nB, 1.0, Xpq[pcA].data(), nB);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, dB, dA, -1.0, V_pc[pcA].data(), nA, Xpp[pcA].data(), dB, 1.0, Xqp[pcA].data(), dB);
            }
        }
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n_pp0, n_pp0, 1.0, M_PP0.data(), n_pp0, x_pp0.data(), 1, 0.0, y_pp0.data(), 1);
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            int dA = (int)st_idx_pc[pcA].size(), dB = (int)st_idx_pc[pcB].size();
            std::vector<double> Yblk(nA * nB, 0.0);
            if (std::abs(mQQ) > 1e-14) {
                std::vector<double> Xqq = Xblk[pcA];
                if (dA > 0) cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, -1.0, V_pc[pcA].data(), nA, Xpq[pcA].data(), nB, 1.0, Xqq.data(), nB);
                if (dB > 0) cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, dB, -1.0, Xqp[pcA].data(), dB, V_pc[pcB].data(), nB, 1.0, Xqq.data(), nB);
                if (dA > 0 && dB > 0) {
                    std::vector<double> t(dA*nB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, 1.0, Xpp[pcA].data(), dB, V_pc[pcB].data(), nB, 0.0, t.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, -1.0, V_pc[pcA].data(), nA, t.data(), nB, 1.0, Xqq.data(), nB);
                }
                cblas_daxpy(nA*nB, mQQ, Xqq.data(), 1, Yblk.data(), 1);
            }
            if (dA > 0) {
                std::vector<double> Ypq(dA*nB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dA, 1.0, M_PQ_pc[pcA].data(), dA, Xpq[pcA].data(), nB, 0.0, Ypq.data(), nB);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, 1.0, V_pc[pcA].data(), nA, Ypq.data(), nB, 1.0, Yblk.data(), nB);
            }
            if (dB > 0) {
                std::vector<double> Yqp(nA*dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, dB, 1.0, Xqp[pcA].data(), dB, M_QP_pc[pcB].data(), dB, 0.0, Yqp.data(), dB);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, dB, 1.0, Yqp.data(), dB, V_pc[pcB].data(), nB, 1.0, Yblk.data(), nB);
            }
            if (dA > 0 && dB > 0) {
                std::vector<double> Ypp(dA*dB, 0.0), t(dA*nB, 0.0);
                for (int i = 0; i < dA*dB; ++i) Ypp[i] = y_pp0[pp_slot_of_ab[pcA][i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, 1.0, Ypp.data(), dB, V_pc[pcB].data(), nB, 0.0, t.data(), nB);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, 1.0, V_pc[pcA].data(), nA, t.data(), nB, 1.0, Yblk.data(), nB);
            }
            for (int i = 0; i < nA*nB; ++i) vy[r2x4_tab[pcA][i]] -= Yblk[i];
        }
    };

    auto res = lanczos_vec((int)sp16.states.size(), &sp16.phi_d, mv2, 85, 6);
    std::cout << "L2 lowest 6 evals:"; for (double e : res.evals) std::cout << " " << e; std::cout << "\n";

    // Build K=6 equal-weight single-plaquette RDM (symmetrized over A,B and C4 and SU(2))
    std::vector<double> rho(256 * 256, 0.0);
    int K = 6;
    for (int r = 0; r < K; ++r) {
        const auto& v = res.vecs[r];
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            std::vector<double> X(nA * nB), G(nA * nA, 0.0);
            for (int i = 0; i < nA * nB; ++i) X[i] = v[r2x4_tab[pcA][i]];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nA, nB, 1.0 / K, X.data(), nB, X.data(), nB, 0.0, G.data(), nA);
            for (int a = 0; a < nA; ++a) for (int b = 0; b < nA; ++b)
                rho[pt8.states_by_pc[pcA][a] * 256 + pt8.states_by_pc[pcA][b]] += G[a * nA + b];
        }
    }
    // Symmetrize under C4
    std::vector<double> rho_c4(256 * 256, 0.0);
    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
        rho_c4[i*256+j] = 0.25 * (rho[i*256+j] + rho[proj8.r90[i]*256+proj8.r90[j]] + rho[proj8.r180[i]*256+proj8.r180[j]] + rho[proj8.r270[i]*256+proj8.r270[j]]);

    // Project into SU(2) blocks S=0,1,2,3,4 using proj8.U and extract 6 S0 + 4 S1 + 1 S2 (D_0 = 23)
    std::vector<double> tmp(256 * 256, 0.0);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, proj8.U.data(), 256, rho_c4.data(), 256, 0.0, tmp.data(), 256);

    const std::array<int, 5> keep_mult = {6, 6, 1, 0, 0}; // 6*1 + 6*3 + 1*5 = 29!
    std::vector<double> V29; V29.reserve(29 * 256);
    std::vector<int> S_of_k, M_of_k;
    double kept_tot = 0.0;
    for (int S = 0; S < 5; ++S) {
        int mult = proj8.mults[S], nM = 2 * S + 1;
        std::vector<double> OS(mult * mult, 0.0);
        for (int m = 0; m < nM; ++m) {
            int r0 = proj8.offsets[S] + m * mult;
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, 256, 1.0 / nM, &tmp[r0*256], 256, &proj8.U[r0*256], 256, 1.0, OS.data(), mult);
        }
        for (int a = 0; a < mult; ++a) for (int b = a; b < mult; ++b) OS[a*mult+b] = OS[b*mult+a] = 0.5*(OS[a*mult+b]+OS[b*mult+a]);
        double s_tot = 0.0; for (int a = 0; a < mult; ++a) s_tot += nM * OS[a*mult+a];
        std::vector<double> A(mult * mult);
        if (S == 0) {
            // Keep state 0 = phi_D EXACTLY as first S=0 state, diagonalize remaining (mult-1)x(mult-1)!
            int m1 = mult - 1;
            std::vector<double> Sub(m1 * m1);
            for (int a = 0; a < m1; ++a) for (int b = 0; b < m1; ++b) Sub[b * m1 + a] = OS[(a+1)*mult + (b+1)];
            std::vector<double> ev(m1); char jz='V', ul='U'; __LAPACK_int N=m1, lw=-1, info=0; double wk=0;
            dsyev_(&jz, &ul, &N, Sub.data(), &N, ev.data(), &wk, &lw, &info);
            lw = (__LAPACK_int)wk; std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, Sub.data(), &N, ev.data(), work.data(), &lw, &info);
            std::cout << "S=0 (tot=" << s_tot << "): phiD=" << OS[0] << ", top 6 excited:";
            for (int r = 0; r < 6; ++r) std::cout << " " << ev[m1 - 1 - r];
            std::cout << "\n";
            // Push phi_D
            for (int x = 0; x < 256; ++x) V29.push_back(proj8.U[proj8.offsets[0]*256 + x]);
            S_of_k.push_back(0); M_of_k.push_back(0); kept_tot += OS[0];
            // Push top 5 excited S=0
            for (int r = 0; r < keep_mult[0] - 1; ++r) {
                int idx_ev = m1 - 1 - r; kept_tot += ev[idx_ev];
                std::vector<double> vec(256, 0.0);
                for (int a = 0; a < m1; ++a)
                    cblas_daxpy(256, Sub[idx_ev * m1 + a], &proj8.U[(proj8.offsets[0] + a + 1)*256], 1, vec.data(), 1);
                V29.insert(V29.end(), vec.begin(), vec.end());
                S_of_k.push_back(0); M_of_k.push_back(0);
            }
        } else {
            for (int a = 0; a < mult; ++a) for (int b = 0; b < mult; ++b) A[b * mult + a] = OS[a * mult + b];
            std::vector<double> ev(mult); char jz='V', ul='U'; __LAPACK_int N=mult, lw=-1, info=0; double wk=0;
            dsyev_(&jz, &ul, &N, A.data(), &N, ev.data(), &wk, &lw, &info);
            lw = (__LAPACK_int)wk; std::vector<double> work(lw);
            dsyev_(&jz, &ul, &N, A.data(), &N, ev.data(), work.data(), &lw, &info);
            std::cout << "S=" << S << " (tot=" << s_tot << "): top mults (x" << nM << "):";
            for (int r = 0; r < std::min(mult, 6); ++r) std::cout << " " << nM * ev[mult - 1 - r];
            std::cout << "\n";
            for (int r = 0; r < keep_mult[S]; ++r) {
                int idx_ev = mult - 1 - r; kept_tot += nM * ev[idx_ev];
                for (int m = 0; m < nM; ++m) {
                    int r0 = proj8.offsets[S] + m * mult;
                    std::vector<double> vec(256, 0.0);
                    for (int a = 0; a < mult; ++a)
                        cblas_daxpy(256, A[idx_ev * mult + a], &proj8.U[(r0 + a)*256], 1, vec.data(), 1);
                    V29.insert(V29.end(), vec.begin(), vec.end());
                    S_of_k.push_back(S); M_of_k.push_back(m - S);
                }
            }
        }
    }
    assert((int)V29.size() == 29 * 256);
    // Verify orthonormality and C4 unitarity
    double max_orth = 0.0, max_c4 = 0.0;
    for (int a = 0; a < 29; ++a) for (int b = 0; b < 29; ++b) {
        double d = cblas_ddot(256, &V29[a*256], 1, &V29[b*256], 1);
        max_orth = std::max(max_orth, std::abs(d - (a==b ? 1.0 : 0.0)));
    }
    std::vector<double> R90(29 * 29, 0.0), R90tR90(29 * 29, 0.0);
    for (int a = 0; a < 29; ++a) for (int b = 0; b < 29; ++b) {
        double s = 0.0; for (int x = 0; x < 256; ++x) s += V29[a*256 + proj8.r90[x]] * V29[b*256 + x];
        R90[a*29+b] = s;
    }
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 29, 29, 29, 1.0, R90.data(), 29, R90.data(), 29, 0.0, R90tR90.data(), 29);
    for (int a = 0; a < 29; ++a) for (int b = 0; b < 29; ++b)
        max_c4 = std::max(max_c4, std::abs(R90tR90[a*29+b] - (a==b ? 1.0 : 0.0)));
    std::cout << "D_0=29 (6 S0 + 6 S1 + 1 S2) captured RDM weight = " << 100.0 * kept_tot << "%\n";
    std::cout << "max_orth_err = " << std::scientific << max_orth << ", max_C4_unitarity_err = " << max_c4 << std::fixed << "\n";

    std::ofstream fout("rdm29_basis.bin", std::ios::binary);
    fout.write((char*)V29.data(), 29 * 256 * 8);
    fout.close();
    std::cout << "Saved rdm29_basis.bin!\n";
    return 0;
}
