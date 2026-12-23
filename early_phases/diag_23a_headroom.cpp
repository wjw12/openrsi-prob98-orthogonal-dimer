// 5-second diagnostic: Test how much 2D headroom (g_eff) Diamond11_3D (Se=0,1,2) needs at h=0.090!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -pthread -framework Accelerate -DACCELERATE_NEW_LAPACK diag_23a_headroom.cpp -o diag_23a_headroom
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
struct Op12 {
    std::array<std::vector<double>, 13> blk;
    void init(const PopTable& pt12) {
        for (int pc = 0; pc <= 12; ++pc) {
            int d = static_cast<int>(pt12.states_by_pc[pc].size());
            blk[pc].assign(d * d, 0.0);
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
            uint32_t v = 0; for (int b = 0; b < 8; ++b) if ((p >> b) & 1) v |= (1u << bit_pos[b]);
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
            for (uint32_t s = 0; s < (1u << 18); ++s)
                if (__builtin_popcount(s) == pc18) { state_to_idx_18[s] = static_cast<int>(states_m[im].size()); states_m[im].push_back(s); }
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
static std::pair<double, std::vector<double>> lanczos_min_vec(int dim, const std::vector<double>* phi_d, auto&& mv, int max_iter = 60) {
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
    };
    auto proj = [&](std::vector<double>& v) {
        if (phi_d && !phi_d->empty()) { double ov = dot(v, *phi_d); cblas_daxpy(dim, -ov, phi_d->data(), 1, v.data(), 1); }
    };
    std::vector<double> q0(dim); uint64_t rng = 123456789ULL;
    for (int i = 0; i < dim; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        q0[i] = static_cast<double>(static_cast<int64_t>(rng >> 11)) * (1.0 / (1ULL << 53));
    }
    proj(q0); double n0 = std::sqrt(dot(q0, q0)); cblas_dscal(dim, 1.0 / n0, q0.data(), 1);
    std::vector<std::vector<double>> qs; qs.push_back(std::move(q0));
    std::vector<double> alphas, betas, w(dim);
    for (int it = 0; it < max_iter; ++it) {
        mv(qs.back(), w); proj(w);
        double a = dot(qs.back(), w); alphas.push_back(a);
        cblas_daxpy(dim, -a, qs.back().data(), 1, w.data(), 1);
        if (it > 0) cblas_daxpy(dim, -betas.back(), qs[it-1].data(), 1, w.data(), 1);
        for (const auto& qv : qs) { double c = dot(qv, w); cblas_daxpy(dim, -c, qv.data(), 1, w.data(), 1); }
        proj(w); double b = std::sqrt(dot(w, w)); if (b < 1e-11) break;
        betas.push_back(b); cblas_dscal(dim, 1.0 / b, w.data(), 1); qs.push_back(w);
    }
    int m = static_cast<int>(alphas.size());
    std::vector<double> T(m * m, 0.0);
    for (int i = 0; i < m; ++i) { T[i*m+i] = alphas[i]; if (i+1<m) T[i*m+i+1] = T[(i+1)*m+i] = betas[i]; }
    std::vector<double> ev(m); char jobz='V', uplo='U'; __LAPACK_int N=m, lwork=-1, info=0; double wkopt=0;
    dsyev_(&jobz, &uplo, &N, T.data(), &N, ev.data(), &wkopt, &lwork, &info);
    lwork = static_cast<__LAPACK_int>(wkopt); std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &N, T.data(), &N, ev.data(), work.data(), &lwork, &info);
    std::vector<double> v0(dim, 0.0);
    for (int j = 0; j < m; ++j) cblas_daxpy(dim, T[j], qs[j].data(), 1, v0.data(), 1);
    return {ev[0], std::move(v0)};
}

int main() {
    PopTable pt12(12), pt6(6);
    Mat256 O4 = mat256_zero(), W_P = mat256_zero(), W_B = mat256_zero();
    Op12 O6; O6.init(pt12);
    std::vector<double> M2_H(65536, 0.0);
    {
        std::ifstream fin("rg16_2d_best.bin", std::ios::binary); assert(fin.good());
        double g_saved = 0; fin.read(reinterpret_cast<char*>(&g_saved), sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(O4[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_P[i].data()), 256 * sizeof(double));
        for (int i = 0; i < 256; ++i) fin.read(reinterpret_cast<char*>(W_B[i].data()), 256 * sizeof(double));
        fin.read(reinterpret_cast<char*>(M2_H.data()), 65536 * sizeof(double));
        for (int pc = 0; pc <= 12; ++pc) fin.read(reinterpret_cast<char*>(O6.blk[pc].data()), O6.blk[pc].size() * sizeof(double));
    }
    std::array<SquareEmbed, 4> sqs;
    sqs[0].init({{{0,0}, {1,0}, {2,0}, {3,0}}});
    sqs[1].init({{{0,1}, {4,1}, {5,1}, {6,1}}});
    sqs[2].init({{{0,1}, {4,0}, {7,1}, {3,0}}});
    sqs[3].init({{{0,0}, {1,1}, {8,0}, {6,1}}});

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

    std::array<EnvSpace18, 3> sp_env = {EnvSpace18(0), EnvSpace18(1), EnvSpace18(2)};
    std::array<std::array<Rect6MapEnv, 4>, 3> rects;
    for (int Se = 0; Se < 3; ++Se) {
        rects[Se][0].init(sp_env[Se], pt12, pt6, {{{4,0},{0,0},{1,0},{7,0},{3,0},{2,0}}}, +1.0);
        rects[Se][1].init(sp_env[Se], pt12, pt6, {{{1,1},{0,1},{4,1},{8,1},{6,1},{5,1}}}, +1.0);
        rects[Se][2].init(sp_env[Se], pt12, pt6, {{{8,1},{1,0},{2,1},{6,0},{0,1},{3,0}}}, -1.0);
        rects[Se][3].init(sp_env[Se], pt12, pt6, {{{7,0},{4,1},{5,0},{3,1},{0,0},{6,1}}}, -1.0);
    }

    double h = 0.090;
    // Test adding delta_PT * PT(i) per dimer (simulating stronger 2D RG: g_2D = 0.640 / (1 - delta_PT))
    for (double delta_pt : {0.0, 0.02, 0.04, 0.06}) {
        double g = 0.630;
        Mat256 M_sq[4];
        for (int q = 0; q < 4; ++q)
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j)
                M_sq[q][i][j] = (1.0 + delta_pt) * H_pt_sq[i][j] + g * H_tri_sq[i][j] + O4[i][j];
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
            M_sq[0][i][j] -= 0.25 * W_P[i][j];
            M_sq[2][i][j] -= 0.25 * W_B[i][j];
            M_sq[3][i][j] -= 0.25 * W_B[i][j];
        }
        SparseMat256 sm_sq[4];
        for (int q = 0; q < 4; ++q) sm_sq[q] = SparseMat256::from_dense(M_sq[q]);

        double cv0 = 0.020 + 0.5 * delta_pt;
        std::cout << "\n--- delta_pt=" << std::fixed << std::setprecision(3) << delta_pt
                  << " (equiv g_2D=" << 0.640 * (1.0 + delta_pt) << "), cv0=" << cv0 << " ---" << std::endl;
        for (int Se : {0, 1, 2}) {
            const auto& sp = sp_env[Se];
            auto mv = [&](const std::vector<double>& x, std::vector<double>& y) {
                y.assign(sp.dim, 0.0);
                double const_shift = (Se == 0 ? 0.0 : (Se == 1 ? cv0 : 2.0 * cv0));
                int nt = 10; std::vector<std::thread> ts;
                for (int im = 0; im <= 2 * Se; ++im) {
                    int M_env = im - Se, off = sp.m_offset[im], n = static_cast<int>(sp.states_m[im].size());
                    int ch = (n + nt - 1) / nt; ts.clear();
                    for (int t = 0; t < nt; ++t) {
                        int lo = t * ch, hi = std::min(n, lo + ch); if (lo >= hi) break;
                        ts.emplace_back([&, im, M_env, off, lo, hi]() {
                            double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                            double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                            for (int k = lo; k < hi; ++k) {
                                uint32_t s = sp.states_m[im][k];
                                double acc = const_shift * x[off + k];
                                for (int q = 0; q < 4; ++q) {
                                    int p = sqs[q].extract(s); uint32_t base = s & sqs[q].mask_clear;
                                    for (const auto& [col, val] : sm_sq[q].rows[p])
                                        acc += val * x[off + sp.state_to_idx_18[base | sqs[q].scatter[col]]];
                                }
                                int b0 = s & 1, b1 = (s >> 1) & 1;
                                if (b0 == b1) acc -= 2.0 * cv0 * x[off + k];
                                else acc -= cv0 * (x[off + k] + x[off + sp.state_to_idx_18[s ^ 3u]]);
                                if (Se > 0) {
                                    double t0z = (b0 + b1) - 1.0;
                                    acc += 0.5 * h * t0z * M_env * x[off + k];
                                    if (c_m > 0) {
                                        int off_m = sp.m_offset[im - 1];
                                        if (!b0) acc += 0.25 * h * c_m * x[off_m + sp.state_to_idx_18[s | 1u]];
                                        if (!b1) acc += 0.25 * h * c_m * x[off_m + sp.state_to_idx_18[s | 2u]];
                                    }
                                    if (c_p > 0) {
                                        int off_p = sp.m_offset[im + 1];
                                        if (b0) acc += 0.25 * h * c_p * x[off_p + sp.state_to_idx_18[s ^ 1u]];
                                        if (b1) acc += 0.25 * h * c_p * x[off_p + sp.state_to_idx_18[s ^ 2u]];
                                    }
                                }
                                y[off + k] = acc;
                            }
                        });
                    }
                    for (auto& th : ts) th.join();
                }
                std::vector<double> Xbuf, Ybuf;
                for (int r = 0; r < 4; ++r) for (const auto& sl : rects[Se][r].slices) {
                    Xbuf.resize(sl.na * sl.ne); Ybuf.resize(sl.na * sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) Xbuf[i] = x[sl.tab[i]];
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sl.na, sl.ne, sl.na, rects[Se][r].sign,
                                O6.blk[sl.pc].data(), sl.na, Xbuf.data(), sl.ne, 0.0, Ybuf.data(), sl.ne);
                    for (int i = 0; i < sl.na * sl.ne; ++i) y[sl.tab[i]] += Ybuf[i];
                }
            };
            auto [lam, v0] = lanczos_min_vec(sp.dim, Se == 0 ? &sp.phi_d : nullptr, mv, 55);
            // Compute <PT(0)> and <sum PT(1..8)> and <0.5*h*T0.Te>
            double pt0 = 0.0, pt_out = 0.0, h_z = 0.0;
            for (int im = 0; im <= 2 * Se; ++im) {
                int M_env = im - Se, off = sp.m_offset[im], n = static_cast<int>(sp.states_m[im].size());
                double c_p = (M_env < Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env+1))) : 0.0;
                double c_m = (M_env > -Se) ? std::sqrt(double(Se*(Se+1) - M_env*(M_env-1))) : 0.0;
                for (int k = 0; k < n; ++k) {
                    double vk = v0[off + k]; uint32_t s = sp.states_m[im][k];
                    for (int d = 0; d < 9; ++d) {
                        int b0 = (s >> (2*d)) & 1, b1 = (s >> (2*d+1)) & 1;
                        double v = (b0 == b1) ? vk * vk : 0.5 * vk * (vk + v0[off + sp.state_to_idx_18[s ^ (3u << (2*d))]]);
                        if (d == 0) pt0 += v; else pt_out += v;
                    }
                    if (Se > 0) {
                        int b0 = s & 1, b1 = (s >> 1) & 1;
                        h_z += 0.5 * h * ((b0 + b1) - 1.0) * M_env * vk * vk;
                        if (c_m > 0) {
                            int off_m = sp.m_offset[im - 1];
                            if (!b0) h_z += 0.25 * h * c_m * vk * v0[off_m + sp.state_to_idx_18[s | 1u]];
                            if (!b1) h_z += 0.25 * h * c_m * vk * v0[off_m + sp.state_to_idx_18[s | 2u]];
                        }
                        if (c_p > 0) {
                            int off_p = sp.m_offset[im + 1];
                            if (b0) h_z += 0.25 * h * c_p * vk * v0[off_p + sp.state_to_idx_18[s ^ 1u]];
                            if (b1) h_z += 0.25 * h * c_p * vk * v0[off_p + sp.state_to_idx_18[s ^ 2u]];
                        }
                    }
                }
            }
            std::cout << "  Se=" << Se << ": lam=" << std::scientific << std::setprecision(4) << lam
                      << " <PT0>=" << std::fixed << std::setprecision(3) << pt0
                      << " <PT_out>=" << pt_out << " <Hz>=" << std::setprecision(4) << h_z << std::endl;
        }
    }
    return 0;
}
