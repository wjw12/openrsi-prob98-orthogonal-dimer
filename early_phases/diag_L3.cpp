// Quick diagnostic: inspect L3 (SuperPlaq4x4) lowest eigenstate weights in rg16_2d_best.bin
// and test L3 with d_eff=17 or 2x3 plaquettes feasibility!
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

int main() {
    PopTable pt8(8);
    // Build r90
    std::array<int, 256> r90{};
    int src_slot[4] = {1, 2, 3, 0}, src_flip[4] = {0, 1, 0, 1};
    for (int s = 0; s < 256; ++s) {
        int ns = 0;
        for (int d = 0; d < 4; ++d) {
            int od = src_slot[d], b0 = (s >> (2*od)) & 1, b1 = (s >> (2*od+1)) & 1;
            if (src_flip[d]) std::swap(b0, b1);
            if (b0) ns |= (1 << (2*d));
            if (b1) ns |= (1 << (2*d+1));
        }
        r90[s] = ns;
    }
    // Diagonalize H_plaq(0.650)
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
    const int d_eff = 15, D = 16;
    std::array<int, 16> sz16{};
    std::vector<double> V(d_eff * 256, 0.0);
    for (int k = 0; k < d_eff; ++k) {
        sz16[k] = all[k].pc - 4;
        for (int s = 0; s < 256; ++s) V[k * 256 + s] = all[k].v[s];
        std::cout << "state " << std::setw(2) << k << ": E=" << std::fixed << std::setprecision(5) << all[k].e << " sz=" << sz16[k] << "\n";
    }
    sz16[15] = 0;
    std::vector<double> R90_16(256, 0.0);
    for (int a = 0; a < d_eff; ++a) for (int b = 0; b < d_eff; ++b) {
        double s = 0.0; for (int x = 0; x < 256; ++x) s += V[a * 256 + r90[x]] * V[b * 256 + x];
        R90_16[a * 16 + b] = s;
    }
    R90_16[15 * 16 + 15] = 1.0;

    // Load M2_H from rg16_2d_best.bin
    std::vector<double> M2_H(65536, 0.0);
    {
        std::ifstream fin("rg16_2d_best.bin", std::ios::binary); assert(fin.good());
        double g_saved = 0; fin.read(reinterpret_cast<char*>(&g_saved), sizeof(double));
        std::vector<double> skip(3 * 65536);
        fin.read(reinterpret_cast<char*>(skip.data()), skip.size() * sizeof(double));
        fin.read(reinterpret_cast<char*>(M2_H.data()), 65536 * sizeof(double));
        std::cout << "Loaded M2_H (g=" << g_saved << "), mQQ=" << M2_H[255*256+255] << "\n";
    }
    // Check diagonal of M2_H on (a, b) for key states!
    std::cout << "M2_H diag samples:\n";
    for (int a : {0, 1, 13, 14, 15}) {
        for (int b : {0, 1, 13, 14, 15}) {
            if (sz16[a] + sz16[b] == 0)
                std::cout << "  M2(" << a << "," << b << ")=" << std::setprecision(5) << M2_H[(a*16+b)*256 + (a*16+b)];
        }
        std::cout << "\n";
    }
    return 0;
}
