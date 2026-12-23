# Builds a reference program from phase49_3d_victory.cpp that writes H*x for a fixed x in all 26 Lanczos sectors
# plus the minima of the small dense sectors, at the parameters in p4/snap_test.bin.
import numpy as np
from math import comb
import shutil
shutil.copy('snap49_cur.bin','snap_test.bin')
s = open('../phase49_3d_victory.cpp').read()
s = s.replace('int nt = 10;', 'int nt = 2;').replace('int nt = 8;', 'int nt = 2;').replace('int nt = 4;', 'int nt = 2;').replace('std::min(10,', 'std::min(2,')
s = s.replace('"phase49_3d_best.bin"', '"p4/snap_test.bin"').replace('bool resume_ckpt = false', 'bool resume_ckpt = true')
s = s.replace('run_sub_lanczos(2, 42)', 'run_sub_lanczos(2, 150)').replace('run_sub_lanczos(3, 35)', 'run_sub_lanczos(3, 150)')
dump = r'''
        {
            std::ofstream fo("p4/ref_mv.bin", std::ios::binary);
            auto dumpv = [&](int dim, auto&& mv) {
                std::vector<double> x(dim), y;
                for (int i = 0; i < dim; ++i) x[i] = std::sin(i * 1.7 + 0.3);
                mv(x, y); int64_t n = dim;
                fo.write((char*)&n, 8); fo.write((char*)y.data(), 8 * n);
            };
            int n16 = (int)sp16.states.size();
            dumpv(n16, mv_L2V);
            dumpv(sp_env[0].dim, make_mv1(0, 0)); dumpv(sp_env[1].dim, make_mv1(1, 1)); dumpv(sp_env[2].dim, make_mv1(2, 2));
            dumpv(n16, mv_L2H); dumpv(dim4, mv_L32D_0);
            for (int q = 0; q < NQ; ++q) dumpv(dim3, make_mv3(P.MH2D.PP, MH2_V, P.MH2D.PQ[q], MH2_PQ_V[q]));
            dumpv(dim6, mv_L42D_k0);
            for (int ip = 0; ip < 2; ++ip) for (int q = 0; q < NQ; ++q) dumpv(dim5_6, make_mv_L42D_k1(ip, q));
            dumpv(dim4, mv_L33D_0);
            for (int q = 0; q < NQ; ++q) dumpv(dim3, make_mv3(P.MH3D.PP, P.MV.PP, MH3_PQ_top[q], P.MV.PQ[q]));
            dumpv(sp_env[0].dim, make_mv1(0, 2)); dumpv(sp_env[1].dim, make_mv1(1, 2));
            dumpv(dim8_5, mv_L43D_k0);
            for (int q = 0; q < NQ; ++q) dumpv(dim7_5, make_mv_L43D_k1(q));
            auto a = eval_L32D_L42D_small(P, W4_2D_sz); auto b = eval_L33D_ge2(P); auto c = eval_L43D_ge2(P, W4_cube_sz, UH3D_1, 1);
            double m[3] = {a.first, b.first, c.first}; fo.write((char*)m, 24); fo.flush();
            std::cout << std::setprecision(14) << "small minima " << m[0] << " " << m[1] << " " << m[2] << std::endl;
            std::exit(0);
        }
        OracleOut out;
'''
assert s.count('        OracleOut out;\n') == 1
s = s.replace('        OracleOut out;\n', dump)
open('dump_ref.cpp','w').write(s)
