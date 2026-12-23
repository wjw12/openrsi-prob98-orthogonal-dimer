// Problem 98 Phase 13A: Exact Schur-Complement RG Compression of 4-dimer Black Squares (8 spins -> d_eff=14)!
// Tests BOTH 2D planar 2-block bond (A, B) AND 3D vertical 2-block bond (A, A') on 16 spins (dim_Sz0 = 12,870).
// Checks exact M_QQ > 0 via Accelerate LAPACK dpotrf_ and computes exact Schur complement h_eff = M_PP - M_PQ M_QQ^{-1} M_QP!
// Compile: clang++ -O3 -std=c++20 -mcpu=native -framework Accelerate -DACCELERATE_NEW_LAPACK -Wl,-stack_size,0x4000000 phase13a_rg_schur_test.cpp -o phase13a_rg_schur_test
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

struct PopTable {
    int n_bits;
    std::vector<std::vector<int>> states_by_pc;
    std::vector<int> state_to_local;
    explicit PopTable(int nb) : n_bits(nb), states_by_pc(nb + 1), state_to_local(1 << nb, -1) {
        for (int s = 0; s < (1 << nb); ++s) {
            int pc = __builtin_popcount(s);
            state_to_local[s] = static_cast<int>(states_by_pc[pc].size());
            states_by_pc[pc].push_back(s);
        }
    }
};

static std::vector<double> make_sdot_256(int u, int v) {
    std::vector<double> M(256 * 256, 0.0);
    int mu = 1 << u, mv = 1 << v, muv = mu | mv;
    for (int s = 0; s < 256; ++s) {
        bool bu = (s & mu) != 0, bv = (s & mv) != 0;
        if (bu == bv) M[s * 256 + s] = 0.25;
        else { M[s * 256 + s] = -0.25; M[(s ^ muv) * 256 + s] = 0.5; }
    }
    return M;
}

static std::vector<double> make_pt_256(int d) {
    auto M = make_sdot_256(2 * d, 2 * d + 1);
    for (int s = 0; s < 256; ++s) M[s * 256 + s] += 0.75;
    return M;
}

// Diagonalize 256x256 symmetric matrix by Sz (popcount) blocks so every eigenvector has exact Sz!
struct BlockBasis {
    std::vector<double> evals;       // length 256, sorted ascending
    std::vector<int> pc;             // popcount (Sz + 4) of each eigenstate
    std::vector<double> V;           // 256 x 256 row-major: row k is eigenstate k
    std::array<std::vector<int>, 9> eig_by_pc;
};

static BlockBasis diag_block_by_sz(const std::vector<double>& H, const PopTable& pt8) {
    struct State { double e; int pc; std::vector<double> vec; };
    std::vector<State> all;
    all.reserve(256);
    for (int pc = 0; pc <= 8; ++pc) {
        const auto& st = pt8.states_by_pc[pc];
        int n = static_cast<int>(st.size());
        std::vector<double> A(n * n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                A[j * n + i] = H[st[i] * 256 + st[j]]; // col-major for LAPACK
        std::vector<double> w(n);
        char jobz = 'V', uplo = 'U';
        __LAPACK_int N = n, lda = n, lwork = -1, info = 0;
        double wkopt = 0.0;
        dsyev_(&jobz, &uplo, &N, A.data(), &lda, w.data(), &wkopt, &lwork, &info);
        lwork = static_cast<__LAPACK_int>(wkopt);
        std::vector<double> work(lwork);
        dsyev_(&jobz, &uplo, &N, A.data(), &lda, w.data(), work.data(), &lwork, &info);
        assert(info == 0);
        for (int k = 0; k < n; ++k) {
            std::vector<double> full(256, 0.0);
            for (int i = 0; i < n; ++i) full[st[i]] = A[k * n + i];
            all.push_back({w[k], pc, std::move(full)});
        }
    }
    std::sort(all.begin(), all.end(), [](const State& a, const State& b) {
        if (std::abs(a.e - b.e) > 1e-10) return a.e < b.e;
        return a.pc < b.pc;
    });
    BlockBasis bb;
    bb.evals.resize(256);
    bb.pc.resize(256);
    bb.V.assign(256 * 256, 0.0);
    for (int k = 0; k < 256; ++k) {
        bb.evals[k] = all[k].e;
        bb.pc[k] = all[k].pc;
        bb.eig_by_pc[all[k].pc].push_back(k);
        for (int s = 0; s < 256; ++s) bb.V[k * 256 + s] = all[k].vec[s];
    }
    return bb;
}

// Compute matrix of operator M (256x256) in eigenbasis V: M_eig = V M V^T
static std::vector<double> to_eig(const std::vector<double>& V, const std::vector<double>& M) {
    std::vector<double> tmp(256 * 256, 0.0), out(256 * 256, 0.0);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256, 1.0, V.data(), 256, M.data(), 256, 0.0, tmp.data(), 256);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 256, 256, 256, 1.0, tmp.data(), 256, V.data(), 256, 0.0, out.data(), 256);
    return out;
}

// Spin operator S_{spin}^{alpha} on 8 spins (256x256): alpha=0 (Sz), 1 (S+), 2 (S-)
static std::vector<double> make_spin_op(int spin, int type) {
    std::vector<double> M(256 * 256, 0.0);
    int mask = 1 << spin;
    for (int s = 0; s < 256; ++s) {
        bool up = (s & mask) != 0;
        if (type == 0) M[s * 256 + s] = up ? 0.5 : -0.5;
        else if (type == 1 && !up) M[(s | mask) * 256 + s] = 1.0; // S+
        else if (type == 2 && up)  M[(s ^ mask) * 256 + s] = 1.0; // S-
    }
    return M;
}

static std::vector<double> make_T_op(int d, int type) {
    auto a = make_spin_op(2 * d, type);
    auto b = make_spin_op(2 * d + 1, type);
    for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
    return a;
}

// Test 2-block bond M_AB = K_A x I + I x K_B + sum_t (O_A[t] x O_B[t])
// in Sz_tot = 0 sector (pc_A + pc_B == 8, dim = 12,870)!
// Checks exact Cholesky of M_QQ and computes exact Schur complement h_eff on P_A x P_B!
static void test_bond(const std::string& label, const BlockBasis& bbA, const BlockBasis& bbB,
                      const std::vector<double>& KA_eig, const std::vector<double>& KB_eig,
                      const std::vector<std::pair<std::vector<double>, std::vector<double>>>& V_terms,
                      int d_eff) {
    auto t0 = std::chrono::steady_clock::now();
    // Build index list of (i, j) with pcA[i] + pcB[j] == 8, split into P (i < d_eff && j < d_eff) and Q (otherwise)
    std::vector<std::pair<int, int>> idxP, idxQ;
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 256; ++j)
            if (bbA.pc[i] + bbB.pc[j] == 8) {
                if (i < d_eff && j < d_eff) idxP.emplace_back(i, j);
                else idxQ.emplace_back(i, j);
            }
    int nP = static_cast<int>(idxP.size());
    int nQ = static_cast<int>(idxQ.size());
    assert(nP + nQ == 12870);

    auto eval_entry = [&](int i1, int j1, int i2, int j2) -> double {
        double val = 0.0;
        if (j1 == j2) val += KA_eig[i1 * 256 + i2];
        if (i1 == i2) val += KB_eig[j1 * 256 + j2];
        for (const auto& [OA, OB] : V_terms) {
            double a = OA[i1 * 256 + i2];
            if (std::abs(a) > 1e-14) val += a * OB[j1 * 256 + j2];
        }
        return val;
    };

    // Assemble M_QQ (col-major for LAPACK dpotrf_ / dpotrs_) and M_QP (nQ x nP col-major) and M_PP (nP x nP col-major)
    std::vector<double> MQQ(static_cast<size_t>(nQ) * nQ, 0.0);
    for (int c = 0; c < nQ; ++c) {
        auto [i2, j2] = idxQ[c];
        for (int r = 0; r <= c; ++r) {
            auto [i1, j1] = idxQ[r];
            MQQ[static_cast<size_t>(c) * nQ + r] = eval_entry(i1, j1, i2, j2);
        }
    }
    // Check M_QQ > 0 via Cholesky!
    char uplo = 'U';
    __LAPACK_int NQ = nQ, info = 0;
    std::vector<double> LQQ = MQQ;
    dpotrf_(&uplo, &NQ, LQQ.data(), &NQ, &info);
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (info != 0) {
        // Compute min eigenvalue of M_QQ? No, just report failure & min diag!
        double min_d = 1e9;
        for (int c = 0; c < nQ; ++c) min_d = std::min(min_d, MQQ[static_cast<size_t>(c) * nQ + c]);
        std::cout << "  [" << label << "] d_eff=" << d_eff << " (nP=" << nP << ", nQ=" << nQ
                  << "): M_QQ NOT PD! dpotrf info=" << info << " min_diag=" << min_d
                  << " (" << el << "s)" << std::endl;
        return;
    }

    // M_QQ IS STRICTLY POSITIVE DEFINITE! Compute exact Schur complement h_eff = M_PP - M_PQ M_QQ^{-1} M_QP!
    std::vector<double> MQP(static_cast<size_t>(nQ) * nP, 0.0);
    for (int c = 0; c < nP; ++c) {
        auto [i2, j2] = idxP[c];
        for (int r = 0; r < nQ; ++r) {
            auto [i1, j1] = idxQ[r];
            MQP[static_cast<size_t>(c) * nQ + r] = eval_entry(i1, j1, i2, j2);
        }
    }
    std::vector<double> X = MQP; // will hold M_QQ^{-1} M_QP
    __LAPACK_int NP = nP;
    dpotrs_(&uplo, &NQ, &NP, LQQ.data(), &NQ, X.data(), &NQ, &info);
    assert(info == 0);

    std::vector<double> MPP(static_cast<size_t>(nP) * nP, 0.0);
    for (int c = 0; c < nP; ++c) {
        auto [i2, j2] = idxP[c];
        for (int r = 0; r < nP; ++r) {
            auto [i1, j1] = idxP[r];
            MPP[static_cast<size_t>(c) * nP + r] = eval_entry(i1, j1, i2, j2);
        }
    }
    // h_eff = M_PP - MQP^T * X
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, nP, nP, nQ, -1.0, MQP.data(), nQ, X.data(), nQ, 1.0, MPP.data(), nP);
    // Symmetrize & diagonalize h_eff
    for (int i = 0; i < nP; ++i)
        for (int j = i + 1; j < nP; ++j) {
            double v = 0.5 * (MPP[j * nP + i] + MPP[i * nP + j]);
            MPP[j * nP + i] = MPP[i * nP + j] = v;
        }
    std::vector<double> w(nP);
    char jobz = 'N';
    __LAPACK_int lwork = -1; double wkopt = 0.0;
    dsyev_(&jobz, &uplo, &NP, MPP.data(), &NP, w.data(), &wkopt, &lwork, &info);
    lwork = static_cast<__LAPACK_int>(wkopt);
    std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &NP, MPP.data(), &NP, w.data(), work.data(), &lwork, &info);
    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  [" << label << "] d_eff=" << d_eff << " (nP=" << nP << ", nQ=" << nQ
              << "): M_QQ > 0 EXACT!! h_eff eigs[0..4] = "
              << w[0] << ", " << w[1] << ", " << w[2] << ", " << w[3] << ", " << w[4]
              << " (" << el << "s)" << std::endl;
}

int main() {
    std::cout << std::fixed << std::setprecision(6);
    PopTable pt8(8);
    const double g = 0.63, h = 0.09;

    // Build internal black-square Hamiltonian H_int = sum PT_a + g * H_tri_in
    std::array<std::vector<double>, 4> PT;
    for (int d = 0; d < 4; ++d) PT[d] = make_pt_256(d);
    std::vector<double> H_pt(256 * 256, 0.0), H_tri(256 * 256, 0.0), H_int(256 * 256, 0.0);
    for (int d = 0; d < 4; ++d) for (size_t i = 0; i < H_pt.size(); ++i) H_pt[i] += PT[d][i];
    auto add_sd = [&](int u, int v) {
        auto m = make_sdot_256(u, v);
        for (size_t i = 0; i < m.size(); ++i) H_tri[i] += m[i];
    };
    // 0->1 (S_1.T_1), 1->2 (S_3.T_2), 2->3 (S_4.T_3), 3->0 (S_6.T_0)
    add_sd(1,2); add_sd(1,3); add_sd(3,4); add_sd(3,5);
    add_sd(4,6); add_sd(4,7); add_sd(6,0); add_sd(6,1);
    for (size_t i = 0; i < H_int.size(); ++i) H_int[i] = H_pt[i] + g * H_tri[i];

    BlockBasis bb = diag_block_by_sz(H_int, pt8);
    std::cout << "Black square H_int (g=" << g << "): E[0]=" << bb.evals[0]
              << " E[1]=" << bb.evals[1] << " E[13]=" << bb.evals[13]
              << " E[14]=" << bb.evals[14] << " E[20]=" << bb.evals[20] << std::endl;

    // 1. Test 2D planar bond (A, B) along +x:
    //    V_2D = g * (S_{4,0} . T_1 + S_{2,1} . T_7)
    //    In local indices of A (0..3) and B (0..3):
    //      A's right edge = dimers 1, 2; B's left edge = dimers 0, 3!
    //      Triangle 1: B's dimer 0 (spin 0 = left) -> A's dimer 1 (T_1):  T_1^A . S_{0,0}^B
    //      Triangle 2: A's dimer 2 (spin 1 = right) -> B's dimer 3 (T_3): S_{2,1}^A . T_3^B
    auto add_dot_terms = [&](std::vector<std::pair<std::vector<double>, std::vector<double>>>& terms,
                             const std::array<std::vector<double>, 3>& OA,
                             const std::array<std::vector<double>, 3>& OB, double coeff) {
        // OA[0]=Sz, OA[1]=S+, OA[2]=S- => Sz.Sz + 0.5*(S+ S- + S- S+)
        auto OA0 = to_eig(bb.V, OA[0]), OB0 = to_eig(bb.V, OB[0]);
        auto OA1 = to_eig(bb.V, OA[1]), OB2 = to_eig(bb.V, OB[2]);
        auto OA2 = to_eig(bb.V, OA[2]), OB1 = to_eig(bb.V, OB[1]);
        for (double& x : OA0) x *= coeff;
        for (double& x : OA1) x *= 0.5 * coeff;
        for (double& x : OA2) x *= 0.5 * coeff;
        terms.push_back({std::move(OA0), std::move(OB0)});
        terms.push_back({std::move(OA1), std::move(OB2)});
        terms.push_back({std::move(OA2), std::move(OB1)});
    };

    std::vector<std::pair<std::vector<double>, std::vector<double>>> V2D;
    add_dot_terms(V2D, {make_T_op(1,0), make_T_op(1,1), make_T_op(1,2)},
                       {make_spin_op(0,0), make_spin_op(0,1), make_spin_op(0,2)}, g);
    add_dot_terms(V2D, {make_spin_op(5,0), make_spin_op(5,1), make_spin_op(5,2)},
                       {make_T_op(3,0), make_T_op(3,1), make_T_op(3,2)}, g);

    // Edge-directed K_A and K_B for 2D bond (+x edge gets 0.45*(PT1+PT2) + 0.225*g*H_tri, leaving 0.10*H_int for vertical!)
    // Wait: let's test f_2D = 0.90 (0.45 per edge-dimer, 0.225*g*H_tri per edge) so 10% of H_int is left for 3D vertical bonds!
    std::vector<double> KA_2d(256 * 256, 0.0), KB_2d(256 * 256, 0.0);
    for (size_t i = 0; i < KA_2d.size(); ++i) {
        KA_2d[i] = 0.45 * (PT[1][i] + PT[2][i]) + 0.225 * g * H_tri[i];
        KB_2d[i] = 0.45 * (PT[0][i] + PT[3][i]) + 0.225 * g * H_tri[i];
    }
    auto KA_2d_eig = to_eig(bb.V, KA_2d);
    auto KB_2d_eig = to_eig(bb.V, KB_2d);

    std::cout << "\n=== 2D Planar 2-Block Bond (f_2D = 0.90, g = 0.63) ===" << std::endl;
    for (int d_eff : {14, 20, 30})
        test_bond("2D_planar", bb, bb, KA_2d_eig, KB_2d_eig, V2D, d_eff);

    // 2. Test 3D Vertical 2-Block Bond (A, A') with remaining 0.10 * H_int (0.05 per vertical bond per block!)
    //    V_vert = h * sum_{d=0}^3 T_d^A . T_d^{A'}
    //    (Note: H_int on A' is rotated 90 deg, which is unitary-equivalent to A; T_d is invariant under spin swap!)
    std::vector<std::pair<std::vector<double>, std::vector<double>>> V3D;
    for (int d = 0; d < 4; ++d)
        add_dot_terms(V3D, {make_T_op(d,0), make_T_op(d,1), make_T_op(d,2)},
                           {make_T_op(d,0), make_T_op(d,1), make_T_op(d,2)}, h);
    // Give each vertical bond 0.05 * H_int on A and 0.05 * H_int on A' (2 vertical bonds per block = 0.10 * H_int total!)
    std::vector<double> K_v_eig(256 * 256, 0.0);
    for (int k = 0; k < 256; ++k) K_v_eig[k * 256 + k] = 0.05 * bb.evals[k];
    std::cout << "\n=== 3D Vertical 2-Block Bond (f_vert = 0.10 -> 0.05/bond, h = 0.09) ===" << std::endl;
    for (int d_eff : {14, 20})
        test_bond("3D_vert_0.05", bb, bb, K_v_eig, K_v_eig, V3D, d_eff);

    // Also test 0.10 per vertical bond (f_vert = 0.20)
    for (int k = 0; k < 256; ++k) K_v_eig[k * 256 + k] = 0.10 * bb.evals[k];
    std::cout << "\n=== 3D Vertical 2-Block Bond (f_vert = 0.20 -> 0.10/bond, h = 0.09) ===" << std::endl;
    for (int d_eff : {14, 20})
        test_bond("3D_vert_0.10", bb, bb, K_v_eig, K_v_eig, V3D, d_eff);

    return 0;
}
