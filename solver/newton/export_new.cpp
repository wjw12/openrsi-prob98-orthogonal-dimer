// Matrices of WVT (four dimers and e, 1024 x 1024) and WS (256 x 256) at a checkpoint, spin states as bits, and the old parameters as a p54 checkpoint. Usage: export_new <checkpoint> <folder>. Run from prob98/.
#include "problem.hpp"
int main(int, char** a) { NT = 2; Setup S; S.build(false, false); Engine& E = S.E; double t; Vd p = load_p4(a[1], t); assert(p.size() == E.P.N); std::string dir = a[2]; auto wr = [&](const std::string& f, const Vd& v) { std::ofstream o(dir + "/" + f, std::ios::binary); o.write((char*)v.data(), 8 * v.size()); };
    S.spT.npair.clear(); E.set_params(p); for (auto& o : E.ops) if (o.uv->sp == &S.spT) { Vd X(1 << 20, 0.0); for (int M = -5; M <= 5; ++M) { const Vi& st = S.spT.st[M + 5]; size_t n = st.size(); for (size_t i = 0; i < n; ++i) for (size_t j = 0; j < n; ++j) X[(size_t)st[i] * 1024 + st[j]] = -o.D[M + 5][i * n + j]; } wr("wvt.bin", X); }
    wr("ws.bin", expand(E.P.F[S.WS], p, 256)); p.resize(551499); save_p4(dir + "/old.bin", p, t); }
