// Quick diagnostic: inspect RDM of L2 and L3 in rg19_rdm_3d_best.bin + check S0, S1, S2, L2, L3 exact gaps & expectations!
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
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

int main() {
    std::cout << std::fixed << std::setprecision(6);
    constexpr int d_eff = 18, D = 19, D2 = D * D, D4 = D2 * D2;
    PopTable pt12(12), pt8(8), pt4(4);
    double gs=0, hs=0, cv0=0;
    std::vector<double> V(d_eff * 256);
    Mat256 O4, W_P, W_B;
    std::vector<double> M2_H(D4);
    std::array<std::vector<double>, 13> O6, W6;
    for (int pc = 0; pc <= 12; ++pc) {
        size_t d = pt12.states_by_pc[pc].size();
        O6[pc].resize(d * d); W6[pc].resize(d * d);
    }
    std::ifstream fin("rg19_rdm_3d_best.bin", std::ios::binary); assert(fin.good());
    fin.read((char*)&gs, 8); fin.read((char*)&hs, 8); fin.read((char*)&cv0, 8);
    fin.read((char*)V.data(), d_eff * 256 * 8);
    for (int i = 0; i < 256; ++i) fin.read((char*)O4[i].data(), 256 * 8);
    for (int i = 0; i < 256; ++i) fin.read((char*)W_P[i].data(), 256 * 8);
    for (int i = 0; i < 256; ++i) fin.read((char*)W_B[i].data(), 256 * 8);
    fin.read((char*)M2_H.data(), D4 * 8);
    for (int pc = 0; pc <= 12; ++pc) fin.read((char*)O6[pc].data(), O6[pc].size() * 8);
    for (int pc = 0; pc <= 12; ++pc) fin.read((char*)W6[pc].data(), W6[pc].size() * 8);

    std::cout << "Loaded rg19_rdm_3d_best.bin: g=" << gs << " h=" << hs << " cv0=" << cv0 << "\n";
    std::cout << "g_eff(S0) = g / (1 - 2*cv0) = " << gs / (1.0 - 2.0 * cv0) << "\n";
    std::cout << "M2_H[QQ,QQ] = " << M2_H[(D2-1)*D2 + (D2-1)] << "\n";
    double wp_norm = 0, wb_norm = 0, o4_norm = 0, m_norm = 0, o6_norm = 0, w6_norm = 0;
    for (int i = 0; i < 256; ++i) for (int j = 0; j < 256; ++j) {
        o4_norm += O4[i][j]*O4[i][j]; wp_norm += W_P[i][j]*W_P[i][j]; wb_norm += W_B[i][j]*W_B[i][j];
    }
    for (double v : M2_H) m_norm += v*v;
    for (int pc = 0; pc <= 12; ++pc) {
        for (double v : O6[pc]) o6_norm += v*v;
        for (double v : W6[pc]) w6_norm += v*v;
    }
    std::cout << "Frob norms: O4=" << std::sqrt(o4_norm) << " W_P=" << std::sqrt(wp_norm)
              << " W_B=" << std::sqrt(wb_norm) << " M2_H=" << std::sqrt(m_norm)
              << " O6=" << std::sqrt(o6_norm) << " W6=" << std::sqrt(w6_norm) << "\n";
    return 0;
}
