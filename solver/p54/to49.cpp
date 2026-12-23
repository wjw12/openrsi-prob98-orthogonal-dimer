// Writes a checkpoint in the phase49 layout (theta.bin) and its four-plaquette blocks (w4.bin) for audit_tiling/verify_tiling_full.py. Run from prob98/.
#include "problem.hpp"
namespace p4 {
#include "p4ref/phase50.cpp"
}
int main(int, char** a) { p4::Setup R; R.build(false); double t; Vd p = load_p4(a[1], t); std::string dir = a[2]; p4::to49(R, p, t, dir + "/theta.bin");
    std::ofstream o(dir + "/w4.bin", std::ios::binary); for (int f : {R.W42D, R.W4H3D, R.W4V3D}) { const auto& F = R.E.P.F[f]; size_t D = 1; for (auto& k : F.sp->K) D *= k.size(); Vd W = p4::expand(F, p, D); for (int M = -4; M <= 4; ++M) { const Vi& st = F.sp->st[M + F.sp->Smax]; for (int i : st) for (int j : st) o.write((char*)&W[i * D + j], 8); } }
    printf("%s: t = %.5f, %zu parameters\n", a[1], t, p.size()); }
