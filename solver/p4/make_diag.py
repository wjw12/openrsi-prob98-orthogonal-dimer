import re
s = open('../phase49_3d_victory.cpp').read()
s = s.replace('int nt = 10;', 'int nt = 2;').replace('int nt = 8;', 'int nt = 2;').replace('int nt = 4;', 'int nt = 2;')
s = s.replace('std::min(10,', 'std::min(2,')
s = s.replace('"phase46_3d_wv_best.bin"', '"p4/snap46.bin"').replace('"phase49_3d_best.bin"', '"p4/diag_dummy.bin"')
diag = r'''
        {
            auto T = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
            std::string which = std::getenv("SECT") ? std::getenv("SECT") : "C8";
            int nit = std::getenv("NIT") ? std::atoi(std::getenv("NIT")) : 200, nk = 40;
            auto study = [&](const char* name, int dim, const std::vector<double>* phi, int z, auto&& mv) {
                if (which != name) return;
                std::vector<double> x(dim), y;
                for (int i = 0; i < dim; ++i) x[i] = std::sin(i * 1.7 + 0.3);
                double t = T(); for (int i = 0; i < 5; ++i) mv(x, y); double tmv = (T() - t) / 5;
                std::cout << name << " dim=" << dim << " t_matvec(2thr)=" << std::scientific << std::setprecision(3) << tmv << "s" << std::endl;
                t = T(); auto r = lanczos_vec(dim, phi, z, mv, nit, nk, nullptr, 77);
                std::cout << "  long Lanczos t=" << T() - t << "\n   evals/resid:";
                for (int k = 0; k < nk; ++k) {
                    mv(r.vecs[k], y); double e = r.evals[k], n2 = 0;
                    for (int i = 0; i < dim; ++i) { double q = y[i] - e * r.vecs[k][i]; n2 += q * q; }
                    std::cout << (k % 6 == 0 ? "\n     " : " ") << std::setprecision(5) << e << "(" << std::setprecision(0) << std::sqrt(n2) << ")";
                }
                std::cout << std::setprecision(4) << std::endl;
                std::vector<int> nits = {30, 50, 70};
                for (int n : nits) for (int s = 0; s < 2; ++s) {
                    auto a = lanczos_vec(dim, phi, z, mv, n, 4, nullptr, 1000 + s);
                    auto b = lanczos_vec(dim, phi, z, mv, n, 4, &r.vecs[0], 1000 + s);
                    std::cout << "  n=" << n << " seed" << s << " err(lam_min): cold=" << a.lam_min - r.lam_min << " current warm=" << b.lam_min - r.lam_min << std::endl;
                }
            };
            study("C8", (int)sp16.states.size(), &sp16.phi_d, -1, mv_L2V);
            study("L2H", (int)sp16.states.size(), &sp16.phi_d, -1, mv_L2H);
            study("S0", sp_env[0].dim, &sp_env[0].phi_d, -1, make_mv1(0, 0));
            study("S1", sp_env[1].dim, nullptr, -1, make_mv1(1, 1));
            study("S2", sp_env[2].dim, nullptr, -1, make_mv1(2, 2));
            study("S02", sp_env[0].dim, nullptr, -1, make_mv1(0, 2));
            study("S12", sp_env[1].dim, nullptr, -1, make_mv1(1, 2));
            study("2D0", dim4, nullptr, zero4, mv_L32D_0);
            study("3D0", dim4, nullptr, zero4, mv_L33D_0);
            std::exit(0);
        }
        OracleOut out;
'''
assert s.count('        OracleOut out;\n') == 1
s = s.replace('        OracleOut out;\n', diag)
open('diag50.cpp', 'w').write(s)
