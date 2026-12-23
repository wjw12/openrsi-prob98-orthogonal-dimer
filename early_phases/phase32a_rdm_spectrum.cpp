// Phase 32A: Compute exact SU(2) x C_4-symmetrized single-plaquette RDM rho_A from L2 (rg18_3d_best.bin)
// and print its eigenvalue spectrum by spin sector S=0..4, plus cumulative weight captured for D=18, 20, 24!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase32a_rdm_spectrum.cpp -o phase32a_rdm_spectrum
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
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
    int n_bits;
    std::vector<std::vector<int>> states_by_pc;
    explicit PopTable(int nb) : n_bits(nb), states_by_pc(nb + 1) {
        for (int s = 0; s < (1 << nb); ++s) states_by_pc[__builtin_popcount(s)].push_back(s);
    }
};
struct Op12 {
    std::array<std::vector<double>, 13> blk;
    void init(const PopTable& pt12) {
        for (int pc = 0; pc <= 12; ++pc) {
            int d = static_cast<int>(pt12.states_by_pc[pc].size());
            blk[pc].assign(d * d, 0.0);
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
template <typename MatVec>
static std::pair<std::vector<double>, std::vector<std::vector<double>>> lanczos_k(
    int dim, const std::vector<double>* phi_d, MatVec&& mv, int max_iter = 95, int n_keep = 6) {
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
    };
    auto proj_zero = [&](std::vector<double>& v) {
        if (phi_d) { double ov = dot(v, *phi_d); cblas_daxpy(dim, -ov, phi_d->data(), 1, v.data(), 1); }
    };
    std::vector<double> q0(dim); uint64_t rng = 987654321ULL;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
    }
    proj_zero(q0); double n0 = std::sqrt(dot(q0, q0)); cblas_dscal(dim, 1.0 / n0, q0.data(), 1);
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
    int m = static_cast<int>(alphas.size());
    std::vector<double> T(m * m, 0.0);
    for (int i = 0; i < m; ++i) { T[i * m + i] = alphas[i]; if (i+1 < m) T[i * m + (i+1)] = T[(i+1) * m + i] = betas[i]; }
    std::vector<double> ev(m); char jobz = 'V', uplo = 'U'; __LAPACK_int N = m, lwork = -1, info = 0; double wkopt = 0;
    dsyev_(&jobz, &uplo, &N, T.data(), &N, ev.data(), &wkopt, &lwork, &info);
    lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &N, T.data(), &N, ev.data(), work.data(), &lwork, &info);
    std::vector<double> evals; std::vector<std::vector<double>> vecs;
    for (int r = 0; r < std::min(n_keep, m); ++r) {
        evals.push_back(ev[r]);
        std::vector<double> v(dim, 0.0);
        for (int j = 0; j < m; ++j) cblas_daxpy(dim, T[r * m + j], qs[j].data(), 1, v.data(), 1);
        vecs.push_back(std::move(v));
    }
    return {evals, vecs};
}

int main() {
    constexpr int d_eff = 17, D = 18, D2 = D * D, D4 = D2 * D2;
    PopTable pt12(12), pt8(8), pt4(4);
    Sz0Space sp16(16);

    // Load su2_8spin_U.bin
    std::vector<double> U8(256 * 256);
    { std::ifstream fin("su2_8spin_U.bin", std::ios::binary); assert(fin.good()); fin.read(reinterpret_cast<char*>(U8.data()), 256 * 256 * sizeof(double)); }
    std::array<int, 5> mults = {14, 28, 20, 7, 1};
    std::array<int, 5> offsets{};
    int pos = 0; for (int S = 0; S < 5; ++S) { offsets[S] = pos; pos += (2 * S + 1) * mults[S]; }
    std::array<int, 256> r90{}, r180{}, r270{};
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

    // Load rg18_3d_best.bin
    double gs = 0, hs = 0, cv0 = 0;
    Mat256 O4 = mat256_zero(), W_P = mat256_zero(), W_B = mat256_zero();
    Op12 O6, W6; O6.init(pt12); W6.init(pt12);
    std::vector<double> M2_H(D4, 0.0);
    {
        std::ifstream f3d("rg18_3d_best.bin", std::ios::binary); assert(f3d.good());
        f3d.read(reinterpret_cast<char*>(&gs), sizeof(double));
        f3d.read(reinterpret_cast<char*>(&hs), sizeof(double));
        f3d.read(reinterpret_cast<char*>(&cv0), sizeof(double));
        for (int i = 0; i < 256; ++i) f3d.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) f3d.read(reinterpret_cast<char*>(W_P[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) f3d.read(reinterpret_cast<char*>(W_B[i].data()), 256 * sizeof(double));
        f3d.read(reinterpret_cast<char*>(M2_H.data()), D4 * sizeof(double));
        for (int pc = 0; pc <= 12; ++pc) f3d.read(reinterpret_cast<char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
        for (int pc = 0; pc <= 12; ++pc) f3d.read(reinterpret_cast<char*>(W6.blk[pc].data()), W6.blk[pc].size() * sizeof(double));
    }

    // Build old Plaq4Basis (d_eff=17)
    Mat256 H = mat256_zero();
    for (int d = 0; d < 4; ++d) {
        Mat256 pt = mat256_sdot(2*d, 2*d+1);
        for (int i = 0; i < 256; ++i) { pt[i][i] += 0.75; for (int j = 0; j < 256; ++j) H[i][j] += pt[i][j]; }
    }
    int tris[4][2] = {{1, 1}, {3, 2}, {4, 3}, {6, 0}};
    for (auto& tr : tris) {
        Mat256 m1 = mat256_sdot(tr[0], 2*tr[1]), m2 = mat256_sdot(tr[0], 2*tr[1]+1);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) H[i][j] += 0.650 * (m1[i][j] + m2[i][j]);
    }
    struct St { double e; int pc; std::vector<double> v; };
    std::vector<St> all;
    for (int pc = 0; pc <= 8; ++pc) {
        const auto& st = pt8.states_by_pc[pc]; int n = static_cast<int>(st.size());
        std::vector<double> A(n * n);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A[j * n + i] = H[st[i]][st[j]];
        std::vector<double> w(n); char jobz = 'V', uplo = 'U'; __LAPACK_int N = n, lwork = -1, info = 0; double wkopt = 0;
        dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), &wkopt, &lwork, &info);
        lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
        dsyev_(&jobz, &uplo, &N, A.data(), &N, w.data(), work.data(), &lwork, &info);
        for (int k = 0; k < n; ++k) {
            std::vector<double> fv(256, 0.0);
            for (int i = 0; i < n; ++i) fv[st[i]] = A[k * n + i];
            all.push_back({w[k], pc, std::move(fv)});
        }
    }
    std::sort(all.begin(), all.end(), [](const St& a, const St& b) {
        if (std::abs(a.e - b.e) > 1e-8) return a.e < b.e;
        return a.pc < b.pc;
    });
    std::array<int, D> sz{};
    std::array<std::vector<int>, 9> st_idx_pc;
    std::array<std::vector<double>, 9> V_pc;
    std::vector<double> V(d_eff * 256, 0.0);
    for (int k = 0; k < d_eff; ++k) {
        sz[k] = all[k].pc - 4;
        for (int s = 0; s < 256; ++s) V[k * 256 + s] = all[k].v[s];
        st_idx_pc[all[k].pc].push_back(k);
    }
    sz[d_eff] = 0;
    for (int pc = 0; pc <= 8; ++pc) {
        int nr = static_cast<int>(st_idx_pc[pc].size()), nc = static_cast<int>(pt8.states_by_pc[pc].size());
        V_pc[pc].assign(nr * nc, 0.0);
        for (int r = 0; r < nr; ++r) {
            int k = st_idx_pc[pc][r];
            for (int c = 0; c < nc; ++c) V_pc[pc][r * nc + c] = V[k * 256 + pt8.states_by_pc[pc][c]];
        }
    }

    SquareEmbed r2x4_A, r2x4_B, r2x4_mid;
    r2x4_A.init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    r2x4_B.init({{{4,0}, {5,0}, {6,0}, {7,0}}});
    r2x4_mid.init({{{4,1}, {1,0}, {2,1}, {7,0}}});
    std::array<Rect6Map16, 2> rects2_w6;
    rects2_w6[0].init(sp16, pt12, pt4, {{{1,0},{4,0},{5,0},{2,0},{7,0},{6,0}}});
    rects2_w6[1].init(sp16, pt12, pt4, {{{7,1},{2,1},{3,1},{4,1},{1,1},{0,1}}});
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
    std::vector<std::pair<int,int>> pp_sz0;
    for (int a = 0; a < d_eff; ++a) for (int b = 0; b < d_eff; ++b)
        if (sz[a] + sz[b] == 0) pp_sz0.emplace_back(a, b);
    int n_pp0 = static_cast<int>(pp_sz0.size());
    std::array<std::vector<int>, 9> pp_slot_of_ab;
    for (int pcA = 0; pcA <= 8; ++pcA) {
        int pcB = 8 - pcA;
        int na = static_cast<int>(st_idx_pc[pcA].size()), nb = static_cast<int>(st_idx_pc[pcB].size());
        pp_slot_of_ab[pcA].resize(na * nb);
        for (int ia = 0; ia < na; ++ia) for (int ib = 0; ib < nb; ++ib) {
            int a = st_idx_pc[pcA][ia], b = st_idx_pc[pcB][ib];
            for (int k = 0; k < n_pp0; ++k) if (pp_sz0[k].first == a && pp_sz0[k].second == b) pp_slot_of_ab[pcA][ia * nb + ib] = k;
        }
    }
    SparseMat256 sm_WP = SparseMat256::from_dense(W_P), sm_WB = SparseMat256::from_dense(W_B);
    std::vector<double> M_PP0(n_pp0 * n_pp0, 0.0);
    for (int r = 0; r < n_pp0; ++r) for (int c = 0; c < n_pp0; ++c)
        M_PP0[r * n_pp0 + c] = M2_H[(pp_sz0[r].first * D + pp_sz0[r].second) * D2 + (pp_sz0[c].first * D + pp_sz0[c].second)];
    std::array<std::vector<double>, 9> M_PQ_pc, M_QP_pc;
    for (int pc = 0; pc <= 8; ++pc) {
        int na = static_cast<int>(st_idx_pc[pc].size());
        M_PQ_pc[pc].assign(na * na, 0.0); M_QP_pc[pc].assign(na * na, 0.0);
        for (int r = 0; r < na; ++r) for (int c = 0; c < na; ++c) {
            int ir = st_idx_pc[pc][r], ic = st_idx_pc[pc][c];
            M_PQ_pc[pc][r * na + c] = M2_H[(ir * D + d_eff) * D2 + (ic * D + d_eff)];
            M_QP_pc[pc][r * na + c] = M2_H[(d_eff * D + ir) * D2 + (d_eff * D + ic)];
        }
    }
    double mQQ = M2_H[(D2 - 1) * D2 + (D2 - 1)];
    auto mv2 = [&](const std::vector<double>& vx, std::vector<double>& vy) {
        const int dim = static_cast<int>(sp16.states.size()); vy.assign(dim, 0.0);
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
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, 1.0, W6.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
            for (int i = 0; i < sl.na * sl.ne; ++i) vy[sl.tab[i]] += Ybuf[i];
        }
        std::vector<double> x_pp0(n_pp0, 0.0), y_pp0(n_pp0, 0.0);
        std::array<std::vector<double>, 9> Xblk, Xpp, Xpq, Xqp;
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            int dA = static_cast<int>(st_idx_pc[pcA].size()), dB = static_cast<int>(st_idx_pc[pcB].size());
            Xblk[pcA].resize(nA * nB);
            for (int i = 0; i < nA * nB; ++i) Xblk[pcA][i] = vx[r2x4_tab[pcA][i]];
            if (dA > 0) { Xpq[pcA].assign(dA * nB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, nA, 1.0, V_pc[pcA].data(), nA, Xblk[pcA].data(), nB, 0.0, Xpq[pcA].data(), nB); }
            if (dB > 0) { Xqp[pcA].assign(nA * dB, 0.0); cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, nB, 1.0, Xblk[pcA].data(), nB, V_pc[pcB].data(), nB, 0.0, Xqp[pcA].data(), dB); }
            if (dA > 0 && dB > 0) {
                Xpp[pcA].assign(dA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dA, dB, nB, 1.0, Xpq[pcA].data(), nB, V_pc[pcB].data(), nB, 0.0, Xpp[pcA].data(), dB);
                for (int i = 0; i < dA * dB; ++i) x_pp0[pp_slot_of_ab[pcA][i]] = Xpp[pcA][i];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, -1.0, Xpp[pcA].data(), dB, V_pc[pcB].data(), nB, 1.0, Xpq[pcA].data(), nB);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, dB, dA, -1.0, V_pc[pcA].data(), nA, Xpp[pcA].data(), dB, 1.0, Xqp[pcA].data(), dB);
            }
        }
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n_pp0, n_pp0, 1.0, M_PP0.data(), n_pp0, x_pp0.data(), 1, 0.0, y_pp0.data(), 1);
        for (int pcA = 0; pcA <= 8; ++pcA) {
            int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
            int dA = static_cast<int>(st_idx_pc[pcA].size()), dB = static_cast<int>(st_idx_pc[pcB].size());
            std::vector<double> Yblk(nA * nB, 0.0);
            if (std::abs(mQQ) > 1e-14) {
                std::vector<double> Xqq = Xblk[pcA];
                if (dA > 0) cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, -1.0, V_pc[pcA].data(), nA, Xpq[pcA].data(), nB, 1.0, Xqq.data(), nB);
                if (dB > 0) cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, dB, -1.0, Xqp[pcA].data(), dB, V_pc[pcB].data(), nB, 1.0, Xqq.data(), nB);
                if (dA > 0 && dB > 0) {
                    std::vector<double> t(dA * nB, 0.0);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, 1.0, Xpp[pcA].data(), dB, V_pc[pcB].data(), nB, 0.0, t.data(), nB);
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, -1.0, V_pc[pcA].data(), nA, t.data(), nB, 1.0, Xqq.data(), nB);
                }
                cblas_daxpy(nA * nB, mQQ, Xqq.data(), 1, Yblk.data(), 1);
            }
            if (dA > 0) {
                std::vector<double> Ypq(dA * nB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dA, 1.0, M_PQ_pc[pcA].data(), dA, Xpq[pcA].data(), nB, 0.0, Ypq.data(), nB);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, 1.0, V_pc[pcA].data(), nA, Ypq.data(), nB, 1.0, Yblk.data(), nB);
            }
            if (dB > 0) {
                std::vector<double> Yqp(nA * dB, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, dB, dB, 1.0, Xqp[pcA].data(), dB, M_QP_pc[pcB].data(), dB, 0.0, Yqp.data(), dB);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nA, nB, dB, 1.0, Yqp.data(), dB, V_pc[pcB].data(), nB, 1.0, Yblk.data(), nB);
            }
            if (dA > 0 && dB > 0) {
                std::vector<double> Ypp(dA * dB, 0.0), t(dA * nB, 0.0);
                for (int i = 0; i < dA * dB; ++i) Ypp[i] = y_pp0[pp_slot_of_ab[pcA][i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dA, nB, dB, 1.0, Ypp.data(), dB, V_pc[pcB].data(), nB, 0.0, t.data(), nB);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nA, nB, dA, 1.0, V_pc[pcA].data(), nA, t.data(), nB, 1.0, Yblk.data(), nB);
            }
            for (int i = 0; i < nA * nB; ++i) vy[r2x4_tab[pcA][i]] -= Yblk[i];
        }
    };

    auto [evals, vecs] = lanczos_k(static_cast<int>(sp16.states.size()), &sp16.phi_d, mv2, 95, 6);
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "L2 lowest 6 eigenvalues: ";
    for (double e : evals) std::cout << e << " ";
    std::cout << std::endl;

    // Build exact RDM rho_A = avg over top 4 eigenvectors of 0.5*(Tr_B |v><v| + Tr_A |v><v|)
    // Also compute rho_A0 for just the ground state v[0]
    auto compute_rdm = [&](int K) {
        std::vector<double> rho(256 * 256, 0.0);
        for (int r = 0; r < K; ++r) {
            const auto& v = vecs[r];
            for (int pcA = 0; pcA <= 8; ++pcA) {
                int pcB = 8 - pcA, nA = r2x4_nA[pcA], nB = r2x4_nB[pcA];
                std::vector<double> X(nA * nB), RA(nA * nA, 0.0), RB(nB * nB, 0.0);
                for (int i = 0; i < nA * nB; ++i) X[i] = v[r2x4_tab[pcA][i]];
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nA, nA, nB, 0.5 / K, X.data(), nB, X.data(), nB, 0.0, RA.data(), nA);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nB, nB, nA, 0.5 / K, X.data(), nB, X.data(), nB, 0.0, RB.data(), nB);
                for (int a = 0; a < nA; ++a) for (int b = 0; b < nA; ++b)
                    rho[pt8.states_by_pc[pcA][a] * 256 + pt8.states_by_pc[pcA][b]] += RA[a * nA + b];
                for (int a = 0; a < nB; ++a) for (int b = 0; b < nB; ++b)
                    rho[pt8.states_by_pc[pcB][a] * 256 + pt8.states_by_pc[pcB][b]] += RB[a * nB + b];
            }
        }
        // Symmetrize under C4
        std::vector<double> rho_c4(256 * 256, 0.0);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
            rho_c4[i * 256 + j] = 0.25 * (rho[i * 256 + j] + rho[r90[i] * 256 + r90[j]] + rho[r180[i] * 256 + r180[j]] + rho[r270[i] * 256 + r270[j]]);
        return rho_c4;
    };

    for (int K : {1, 4}) {
        auto rho = compute_rdm(K);
        // Project into SU(2) spin blocks S=0..4 (preserving phi_D explicitly!)
        std::vector<double> tmp(256 * 256, 0.0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, U8.data(), 256, rho.data(), 256, 0.0, tmp.data(), 256);
        struct MultEig { int S; double wt_per_m; double wt_tot; int deg; };
        std::vector<MultEig> eigs;
        double tr_by_S[5] = {0,0,0,0,0};
        double w_phiD = 0.0;
        for (int S = 0; S < 5; ++S) {
            int mult = mults[S], nM = 2 * S + 1;
            std::vector<double> OS(mult * mult, 0.0);
            for (int m = 0; m < nM; ++m) {
                int r0 = offsets[S] + m * mult;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mult, mult, 256, 1.0 / nM, &tmp[r0 * 256], 256, &U8[r0 * 256], 256, 1.0, OS.data(), mult);
            }
            for (int a = 0; a < mult; ++a) for (int b = a + 1; b < mult; ++b)
                OS[a * mult + b] = OS[b * mult + a] = 0.5 * (OS[a * mult + b] + OS[b * mult + a]);
            for (int a = 0; a < mult; ++a) tr_by_S[S] += nM * OS[a * mult + a];
            if (S == 0) {
                w_phiD = OS[0];
                // Project orthogonal to state 0 (phi_D)
                int m1 = mult - 1;
                std::vector<double> sub(m1 * m1);
                for (int a = 0; a < m1; ++a) for (int b = 0; b < m1; ++b) sub[b * m1 + a] = OS[(a+1)*mult + (b+1)];
                std::vector<double> w(m1); char jobz = 'N', uplo = 'U'; __LAPACK_int N = m1, lwork = -1, info = 0; double wkopt = 0;
                dsyev_(&jobz, &uplo, &N, sub.data(), &N, w.data(), &wkopt, &lwork, &info);
                lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
                dsyev_(&jobz, &uplo, &N, sub.data(), &N, w.data(), work.data(), &lwork, &info);
                for (double v : w) eigs.push_back({0, v, v, 1});
            } else {
                std::vector<double> sub(mult * mult);
                for (int a = 0; a < mult; ++a) for (int b = 0; b < mult; ++b) sub[b * mult + a] = OS[a*mult + b];
                std::vector<double> w(mult); char jobz = 'N', uplo = 'U'; __LAPACK_int N = mult, lwork = -1, info = 0; double wkopt = 0;
                dsyev_(&jobz, &uplo, &N, sub.data(), &N, w.data(), &wkopt, &lwork, &info);
                lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
                dsyev_(&jobz, &uplo, &N, sub.data(), &N, w.data(), work.data(), &lwork, &info);
                for (double v : w) eigs.push_back({S, v, v * nM, nM});
            }
        }
        std::sort(eigs.begin(), eigs.end(), [](const MultEig& a, const MultEig& b) { return a.wt_per_m > b.wt_per_m; });
        std::cout << "\n=== RDM Spectrum (K=" << K << " lowest L2 states, C4+SU2 symmetrized) ===" << std::endl;
        std::cout << "Spin sector totals: S0=" << tr_by_S[0] << " (phiD=" << w_phiD << ")  S1=" << tr_by_S[1]
                  << "  S2=" << tr_by_S[2] << "  S3=" << tr_by_S[3] << "  S4=" << tr_by_S[4] << std::endl;
        int cum_dim = 1; double cum_wt = w_phiD;
        std::cout << "  0: S=0 (phiD)  wt_per_m=" << w_phiD << "  wt_tot=" << w_phiD << "  cum_dim=1  cum_wt=" << cum_wt << std::endl;
        for (int i = 0; i < 20; ++i) {
            cum_dim += eigs[i].deg;
            cum_wt += eigs[i].wt_tot;
            std::cout << "  " << std::setw(2) << (i+1) << ": S=" << eigs[i].S << " (deg=" << eigs[i].deg << ")"
                      << "  wt_per_m=" << eigs[i].wt_per_m << "  wt_tot=" << eigs[i].wt_tot
                      << "  cum_dim=" << std::setw(2) << cum_dim << "  cum_wt=" << cum_wt << std::endl;
        }
    }
    return 0;
}
