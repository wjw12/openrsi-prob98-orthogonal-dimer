s = open('../phase49_3d_victory.cpp').read()
s = s.replace('int nt = 10;', 'int nt = 2;').replace('int nt = 8;', 'int nt = 2;').replace('int nt = 4;', 'int nt = 2;')
s = s.replace('std::min(10,', 'std::min(2,')
s = s.replace('"phase46_3d_wv_best.bin"', '"p4/snap46.bin"').replace('"phase49_3d_best.bin"', '"p4/diag_dummy.bin"')
s = s.replace('int main(int argc', '''static double TT() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double T_last = 0;
static void lap(const char* n) { double t = TT(); std::cerr << "   [lap] " << n << " " << t - T_last << "s\\n"; T_last = t; }
int main(int argc''')
s = s.replace('        Params P; P.init(pt12, sub6.n_w4_params, sub5.n_w4_params);\n        unpack_params(x, P);', '        T_last = TT();\n        Params P; P.init(pt12, sub6.n_w4_params, sub5.n_w4_params);\n        unpack_params(x, P);')
s = s.replace('        // Phase A: L2_V', '        lap("setup");\n        // Phase A')
s = s.replace('        // Phase B: L1 all', '        lap("A L2V+L2H");\n        // Phase B')
s = s.replace('        // Phase C: L4_3D_k0', '        lap("B L1x5");\n        // Phase C')
s = s.replace('        // Phase D: L3_2D', '        lap("C L43 k0,k1");\n        // Phase D')
s = s.replace('        // Phase E: L4_3D k', '        lap("D L3,L42,small");\n        // Phase E')
s = s.replace('            for (auto& c : cutsc8) out.ge2_cuts.push_back(std::move(c));\n        }', '            for (auto& c : cutsc8) out.ge2_cuts.push_back(std::move(c));\n        }\n        lap("E L43 k>=2");')
s = s.replace('                    double gx = cblas_ddot(static_cast<int>(N_P), ct.g.data(), 1, x_eval.data(), 1);\n                    ct.c = res', '                    lap(("grad sector " + std::to_string(k)).c_str());\n                    double gx = cblas_ddot(static_cast<int>(N_P), ct.g.data(), 1, x_eval.data(), 1);\n                    ct.c = res')
s = s.replace('    double mu = 10.0;\n    int consec_null = 0;', '    lap("rest"); std::exit(0);\n    double mu = 10.0;\n    int consec_null = 0;')
open('prof50.cpp', 'w').write(s)
