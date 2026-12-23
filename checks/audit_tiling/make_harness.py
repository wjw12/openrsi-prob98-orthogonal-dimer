"""Build harness.cpp from phase49_3d_victory.cpp: same operator code, run serially, writing matrix-vector products to disk."""
import re
src = open('../phase49_3d_victory.cpp').read()

def sub1(old, new, count=1):
    global src
    assert src.count(old) == count, (old, src.count(old))
    src = src.replace(old, new)

src = src.replace('std::thread', 'SyncThread').replace('#include <SyncThread>', '')
sub1('using Mat256 =', r'''#include <random>
#include <functional>
#include <cstdlib>
struct SyncThread { template <class F> SyncThread(F f) { f(); } void join() {} };
static FILE* sec = nullptr;
static double audit_rec(double m, double v) { fprintf(sec, "S %.17g\n", v); return std::min(m, v); }
static int audit_cnt = 0;
static bool audit_pick() { return (++audit_cnt % 60) == 7; }
using Mat256 =''')
src = src.replace('min_ge2 = std::min(min_ge2, ', 'min_ge2 = audit_rec(min_ge2, ')
a, b = src.index('auto eval_L32D_L42D_small'), src.index('auto eval_L43D_ge2')
src = src[:a] + re.sub(r'if \((ev\[0\]|tot|ev0\[0\]|val|shift) < 0\.02\)', 'if (audit_pick())', src[a:b]) + src[b:]
sub1('evals[oi] = ev[0];', 'evals[oi] = ev[0]; fprintf(sec, "D %d %d", k, mask); for (int s = 0; s < 8; ++s) fprintf(sec, " %d", orb.q_at[s]); fprintf(sec, " %.17g\\n", ev[0]);')
sub1('if (n_act == 0) { evals[oi] = shift; continue; }',
     'if (n_act == 0) { evals[oi] = shift; fprintf(sec, "D %d %d", k, mask); for (int s = 0; s < 8; ++s) fprintf(sec, " %d", orb.q_at[s]); fprintf(sec, " %.17g\\n", shift); continue; }')
sub1('auto rr = lanczos_vec(dimA, nullptr, -1, mv, max_it, 1, nullptr, seed + 1000 * k + oi);', r'''{
    std::vector<double> xx(dimA), yy; for (int i = 0; i < dimA; ++i) xx[i] = std::sin(1.0 + i * 0.7);
    mv(xx, yy);
    fprintf(sec, "Q %d %d", k, cm.mask); for (int s = 0; s < 8; ++s) fprintf(sec, " %d", orb.q_at[s]);
    fprintf(sec, " %.17g %.17g\n", cblas_ddot(dimA, xx.data(), 1, yy.data(), 1), cblas_ddot(dimA, yy.data(), 1, yy.data(), 1)); }
    auto rr = lanczos_vec(dimA, nullptr, -1, mv, max_it, 1, nullptr, seed + 1000 * k + oi);''')

sub1('    // ==================== INITIALIZATION ====================', r'''
    std::mt19937_64 rng(98); std::normal_distribution<double> nd;
    auto fill = [&](std::vector<double>& v, double s) { for (double& x : v) x = s * nd(rng); };
    if (argc > 1 && std::string(argv[1]) == "--gen") {
        Params P; P.init(pt12, sub6.n_w4_params, sub5.n_w4_params);
        auto r256 = [&]() { Mat256 M; for (auto& r : M) for (double& x : r) x = 0.05 * nd(rng); return M; };
        P.O4ev = proj8.project_c4_traceless(r256()); P.O4od = P.O4ev; P.O4R = proj8.project_c4_traceless(r256());
        P.WP = proj8.project_c4_sym(r256()); P.WC = proj8.project_c4_sym(r256()); P.WB = proj8.project_c2_sym(r256());
        P.WV = proj8.project_su2_keep_vac(r256());
        for (int pc = 0; pc <= 12; ++pc) { fill(P.O6.blk[pc], 0.03); fill(P.W6.blk[pc], 0.03); }
        proj12.project_su2_mx(P.O6); proj12.project_su2_mx(P.W6);
        for (M2Data* m : {&P.MH2D, &P.MH3D, &P.MV}) {
            fill(m->PP, 0.05); for (auto& q : m->PQ) { fill(q, 0.1); proj1.project(q, m == &P.MV); }
            for (double& x : m->QQ) x = 0.2 * nd(rng);
            if (m == &P.MV) proj2.project_vert(m->PP); else proj2.project_horiz(m->PP);
        }
        fill(P.U2D.PP, 0.1); proj6_2.project_2body(P.U2D.PP, false); for (auto& q : P.U2D.PQ) { fill(q, 0.1); proj6_2.project_1body(q, false); }
        fill(P.UH3D.PP, 0.1); proj5_2.project_2body(P.UH3D.PP, false); for (auto& q : P.UH3D.PQ) { fill(q, 0.1); proj5_2.project_1body(q, false); }
        fill(P.UV3D.PP, 0.1); proj5_2.project_2body(P.UV3D.PP, true); for (auto& q : P.UV3D.PQ) { fill(q, 0.1); proj5_2.project_1body(q, true); }
        for (auto* q : {&P.U2D.QQ, &P.UH3D.QQ, &P.UV3D.QQ}) for (double& x : *q) x = 0.2 * nd(rng);
        fill(P.W4_2D, 0.1); sub6.project_w4_horiz(P.W4_2D); fill(P.W4_H3D, 0.1); sub5.project_w4_horiz(P.W4_H3D); fill(P.W4_V3D, 0.1); sub5.project_w4_vert(P.W4_V3D);
        P.cv0 = 0.21; P.alpha = 0.37; P.ct1 = -0.13; P.ct2 = 0.29;
        auto x = pack_params(P, false);
        std::ofstream f("theta.bin", std::ios::binary); double h3[3] = {0.63, 0.09, 0.0}; uint64_t np = N_P;
        f.write((const char*)h3, 24); f.write((const char*)&np, 8); f.write((const char*)x.data(), N_P * 8);
        return 0;
    }
    // ==================== INITIALIZATION ====================''')
src = src.replace('"phase49_3d_best.bin"', '"theta.bin"')
sub1('        static bool checked_init = false;', r'''
        {
            sec = fopen("sectors.txt", "w");
            { std::ofstream f("w4.bin", std::ios::binary);
              auto wr = [&](const std::array<std::vector<double>, 9>& W) { for (const auto& b : W) f.write((const char*)b.data(), b.size() * 8); };
              wr(sub6.expand_sz(P.W4_2D, 4)); wr(W4_H3D_sz); wr(W4_V3D_sz); }
            std::ofstream f("matvec.bin", std::ios::binary);
            using MV = std::function<void(const std::vector<double>&, std::vector<double>&)>;
            using GR = std::function<std::vector<double>(const std::vector<double>&)>;
            auto dump = [&](const std::string& name, uint64_t dim, const MV& mv, const GR& gr) {
                std::vector<double> vx(dim), vy; for (double& a : vx) a = nd(rng);
                double s = 1.0 / std::sqrt(cblas_ddot((int)dim, vx.data(), 1, vx.data(), 1)); for (double& a : vx) a *= s;
                mv(vx, vy);
                auto g = gr(vx);
                double ex[2] = {cblas_ddot((int)dim, vx.data(), 1, vy.data(), 1), cblas_ddot((int)N_P, g.data(), 1, x.data(), 1)};
                char nm[32] = {}; std::strncpy(nm, name.c_str(), 31);
                f.write(nm, 32); f.write((const char*)&dim, 8); f.write((const char*)ex, 16);
                f.write((const char*)vx.data(), dim * 8); f.write((const char*)vy.data(), dim * 8);
            };
            dump("L2V", sp16.states.size(), mv_L2V, grad_L2V_Cube8);
            dump("L2H", sp16.states.size(), mv_L2H, grad_L2H_Rect);
            for (auto [Se, n] : std::vector<std::pair<int, int>>{{0,0},{1,1},{2,2},{0,2},{1,2}})
                dump("L1_" + std::to_string(Se) + "_" + std::to_string(n), sp_env[Se].dim, make_mv1(Se, n), [&, Se = Se, n = n](const std::vector<double>& v) { return grad_L1_Se(Se, n, v); });
            dump("L32D_k0", dim4, mv_L32D_0, grad_L32D_kQ0); dump("L33D_k0", dim4, mv_L33D_0, grad_L33D_kQ0);
            for (int q = 0; q < NQ; ++q) {
                std::string qs = std::to_string(q);
                dump("L32D_k1_" + qs, dim3, make_mv3(P.MH2D.PP, MH2_V, P.MH2D.PQ[q], MH2_PQ_V[q]), [&](const std::vector<double>& v) { return grad_L32D_kQ1(q, v); });
                dump("L33D_k1_" + qs, dim3, make_mv3(P.MH3D.PP, P.MV.PP, MH3_PQ_top[q], P.MV.PQ[q]), [&](const std::vector<double>& v) { return grad_L33D_kQ1(q, v); });
                for (int ip = 0; ip < 2; ++ip)
                    dump("L42D_k1_" + std::to_string(ip) + "_" + qs, dim5_6, make_mv_L42D_k1(ip, q), [&](const std::vector<double>& v) { return grad_L4_2D_k1(ip, q, v); });
                dump("L43D_k1_" + qs, dim7_5, make_mv_L43D_k1(q), [&](const std::vector<double>& v) { return grad_L4_3D_sub(cube_submaps[1][0], cube_orbits[1][q].q_at, v); });
            }
            dump("L42D_k0", dim6, mv_L42D_k0, grad_L4_2D_k0); dump("L43D_k0", dim8_5, mv_L43D_k0, grad_L4_3D_k0);
            f.close();
            auto cuts = [&](const char* tag, const std::vector<SmallCut>& cs) {
                for (const auto& c : cs) fprintf(sec, "G %s %.17g %.17g\n", tag, c.eval, cblas_ddot((int)N_P, c.g.data(), 1, x.data(), 1)); };
            fprintf(sec, "B 2D\n"); { auto r = eval_L32D_L42D_small(P, W4_2D_sz); cuts("2D", r.second); }
            fprintf(sec, "B 3D\n"); { auto r = eval_L33D_ge2(P); cuts("3D", r.second); }
            fprintf(sec, "B C8\n"); { auto r = eval_L43D_ge2(P, W4_cube_sz, UH3D_1, seed); cuts("C8", r.second); }
            for (auto& o : cube_orbits[1]) { fprintf(sec, "O1 %d", o.mask); for (int q : o.q_at) fprintf(sec, " %d", q); fprintf(sec, "\n"); }
            fclose(sec); std::cout << "harness done" << std::endl; std::exit(0);
        }
        static bool checked_init = false;''')
open('harness.cpp', 'w').write(src)
