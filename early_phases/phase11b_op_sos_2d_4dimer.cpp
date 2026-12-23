#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace std;
using cd = complex<double>;
using Mat4 = array<array<cd, 4>, 4>;

static Mat4 mat_zero() { Mat4 M; for (auto &r : M) r.fill(cd(0, 0)); return M; }
static Mat4 mat_eye() { Mat4 M = mat_zero(); for (int i = 0; i < 4; i++) M[i][i] = 1.0; return M; }
static Mat4 mat_mul(const Mat4 &A, const Mat4 &B) {
    Mat4 C = mat_zero();
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++)
            if (norm(A[i][k]) > 1e-24)
                for (int j = 0; j < 4; j++) C[i][j] += A[i][k] * B[k][j];
    return C;
}
static Mat4 mat_add(const Mat4 &A, const Mat4 &B, cd s = 1.0) {
    Mat4 C = A; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) C[i][j] += s * B[i][j]; return C;
}
static Mat4 mat_scale(const Mat4 &A, cd s) {
    Mat4 C = A; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) C[i][j] *= s; return C;
}
static Mat4 kron2(const array<array<cd, 2>, 2> &A, const array<array<cd, 2>, 2> &B) {
    Mat4 C = mat_zero();
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
        for (int k = 0; k < 2; k++) for (int l = 0; l < 2; l++) C[2*i+k][2*j+l] = A[i][j] * B[k][l];
    return C;
}

Mat4 I4, PT, SWAP12;
Mat4 S1[3], S2[3], T_op[3], D_op[3], B_op[3], Bd_op[3];
Mat4 E16[16];
int E16_MUL_IDX[16][16];
cd E16_MUL_C[16][16];
int E16_SWAP[16];

struct EpsEntry { int a, b, c; double sgn; };
const EpsEntry EPS[6] = {{0,1,2,1},{1,2,0,1},{2,0,1,1},{0,2,1,-1},{2,1,0,-1},{1,0,2,-1}};

static vector<pair<int, cd>> decomp_4x4(const Mat4 &M) {
    vector<pair<int, cd>> out;
    for (int idx = 0; idx < 16; idx++) {
        cd tr = 0;
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) tr += conj(E16[idx][i][j]) * M[i][j];
        tr *= 0.25;
        if (abs(tr) > 1e-11) out.push_back({idx, tr});
    }
    return out;
}

static void init_ops() {
    array<array<cd, 2>, 2> I2 = {{{{1, 0}}, {{0, 1}}}};
    array<array<cd, 2>, 2> px = {{{{0, 1}}, {{1, 0}}}};
    array<array<cd, 2>, 2> py = {{{{0, cd(0, -1)}}, {{cd(0, 1), 0}}}};
    array<array<cd, 2>, 2> pz = {{{{1, 0}}, {{0, -1}}}};
    array<array<array<cd, 2>, 2>, 4> P1 = {I2, px, py, pz};
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) E16[4*a+b] = kron2(P1[a], P1[b]);

    I4 = mat_eye();
    SWAP12 = mat_zero(); SWAP12[0][0] = 1; SWAP12[1][2] = 1; SWAP12[2][1] = 1; SWAP12[3][3] = 1;

    for (int a = 0; a < 3; a++) {
        S1[a] = mat_scale(kron2(P1[a+1], I2), 0.5);
        S2[a] = mat_scale(kron2(I2, P1[a+1]), 0.5);
        T_op[a] = mat_add(S1[a], S2[a], 1.0);
        D_op[a] = mat_add(S1[a], S2[a], -1.0);
    }
    PT = mat_scale(I4, 0.75);
    for (int a = 0; a < 3; a++) PT = mat_add(PT, mat_mul(S1[a], S2[a]), 1.0);
    for (int a = 0; a < 3; a++) {
        B_op[a] = mat_mul(D_op[a], PT);
        Bd_op[a] = mat_mul(PT, D_op[a]);
    }
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            auto d = decomp_4x4(mat_mul(E16[i], E16[j]));
            E16_MUL_IDX[i][j] = d[0].first;
            E16_MUL_C[i][j] = d[0].second;
        }
        auto ds = decomp_4x4(mat_mul(SWAP12, mat_mul(E16[i], SWAP12)));
        E16_SWAP[i] = ds[0].first;
    }
}

struct PKey {
    uint8_t n = 0;
    uint8_t par = 0;
    array<uint16_t, 10> s{};
    bool operator==(const PKey &o) const {
        if (n != o.n || par != o.par) return false;
        for (int i = 0; i < n; i++) if (s[i] != o.s[i]) return false;
        return true;
    }
};
struct PKeyHash {
    size_t operator()(const PKey &k) const {
        uint64_t h = (uint64_t(k.n) << 8) | k.par;
        for (int i = 0; i < k.n; i++)
            h ^= uint64_t(k.s[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return (size_t)h;
    }
};

static inline uint16_t pack_site(int x, int y, int idx) {
    return uint16_t(((x + 16) << 10) | ((y + 16) << 4) | idx);
}
static inline int unpack_x(uint16_t v) { return int((v >> 10) & 0x3F) - 16; }
static inline int unpack_y(uint16_t v) { return int((v >> 4) & 0x3F) - 16; }
static inline int unpack_idx(uint16_t v) { return int(v & 0xF); }

using PMap = unordered_map<PKey, cd, PKeyHash>;
using PVec = vector<pair<PKey, cd>>;

struct RawTerm {
    cd coeff;
    vector<pair<pair<int, int>, Mat4>> sites;
};
using RawOp = vector<RawTerm>;

static PMap raw_to_pmap(const RawOp &op) {
    PMap out;
    for (const auto &term : op) {
        if (abs(term.coeff) < 1e-12) continue;
        auto s = term.sites;
        sort(s.begin(), s.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        vector<pair<PKey, cd>> cur;
        cur.push_back({PKey{}, term.coeff});
        for (const auto &kv : s) {
            int x = kv.first.first, y = kv.first.second;
            auto dc = decomp_4x4(kv.second);
            vector<pair<PKey, cd>> nxt;
            for (const auto &st : cur) {
                for (const auto &di : dc) {
                    PKey nk = st.first;
                    if (di.first != 0) {
                        assert(nk.n < 10);
                        nk.s[nk.n++] = pack_site(x, y, di.first);
                    }
                    nxt.push_back({nk, st.second * di.second});
                }
            }
            cur.swap(nxt);
        }
        for (const auto &st : cur) if (abs(st.second) > 1e-11) out[st.first] += st.second;
    }
    PMap clean;
    for (auto &kv : out) if (abs(kv.second) > 1e-10) clean.insert(kv);
    return clean;
}

static PMap transform_pmap(const PMap &pm, int mode) {
    PMap out;
    for (const auto &kv : pm) {
        PKey nk; nk.n = kv.first.n;
        for (int i = 0; i < nk.n; i++) {
            int x = unpack_x(kv.first.s[i]), y = unpack_y(kv.first.s[i]), idx = unpack_idx(kv.first.s[i]);
            int par = (x + y) & 1;
            int nx, ny, nidx;
            if (mode == 0) { nx = -y + 1; ny = x; nidx = par ? E16_SWAP[idx] : idx; }
            else if (mode == 1) { nx = -x; ny = y; nidx = (!par) ? E16_SWAP[idx] : idx; }
            else { nx = x; ny = -y; nidx = par ? E16_SWAP[idx] : idx; }
            nk.s[i] = pack_site(nx, ny, nidx);
        }
        sort(nk.s.begin(), nk.s.begin() + nk.n);
        out[nk] += kv.second;
    }
    PMap clean;
    for (auto &kv : out) if (abs(kv.second) > 1e-10) clean.insert(kv);
    return clean;
}

static PMap project_d2_pmap(const PMap &pm, double sx_s, double sy_s) {
    PMap mx = transform_pmap(pm, 1);
    PMap my = transform_pmap(pm, 2);
    PMap mxy = transform_pmap(my, 1);
    PMap out;
    for (auto &kv : pm) out[kv.first] += 0.25 * kv.second;
    for (auto &kv : mx) out[kv.first] += 0.25 * sx_s * kv.second;
    for (auto &kv : my) out[kv.first] += 0.25 * sy_s * kv.second;
    for (auto &kv : mxy) out[kv.first] += 0.25 * sx_s * sy_s * kv.second;
    PMap clean;
    for (auto &kv : out) if (abs(kv.second) > 1e-10) clean.insert(kv);
    return clean;
}

static PVec to_pvec(const PMap &pm) { return PVec(pm.begin(), pm.end()); }

static void mul_canon_acc(const PVec &a, const PVec &b, PMap &out) {
    for (const auto &t1 : a) {
        cd c1c = conj(t1.second);
        const PKey &k1 = t1.first;
        for (const auto &t2 : b) {
            cd c = c1c * t2.second;
            const PKey &k2 = t2.first;
            PKey rk;
            int i = 0, j = 0;
            while (i < k1.n && j < k2.n) {
                uint16_t p1 = k1.s[i] >> 4, p2 = k2.s[j] >> 4;
                if (p1 < p2) { rk.s[rk.n++] = k1.s[i++]; }
                else if (p2 < p1) { rk.s[rk.n++] = k2.s[j++]; }
                else {
                    int i1 = k1.s[i] & 0xF, i2 = k2.s[j] & 0xF;
                    int nidx = E16_MUL_IDX[i1][i2];
                    c *= E16_MUL_C[i1][i2];
                    if (nidx != 0) rk.s[rk.n++] = uint16_t((p1 << 4) | nidx);
                    i++; j++;
                }
            }
            while (i < k1.n) rk.s[rk.n++] = k1.s[i++];
            while (j < k2.n) rk.s[rk.n++] = k2.s[j++];
            if (abs(c) < 1e-11) continue;
            if (rk.n == 0) {
                rk.par = 0;
                out[rk] += c;
            } else {
                int x0 = unpack_x(rk.s[0]), y0 = unpack_y(rk.s[0]);
                rk.par = uint8_t((x0 + y0) & 1);
                for (int m = 0; m < rk.n; m++) {
                    int xm = unpack_x(rk.s[m]) - x0, ym = unpack_y(rk.s[m]) - y0, idx = unpack_idx(rk.s[m]);
                    rk.s[m] = pack_site(xm, ym, idx);
                }
                out[rk] += c;
            }
        }
    }
}

struct BasisOp {
    bool is_vec;
    vector<pair<PVec, PVec>> comps;
};

static vector<BasisOp> prune_ops(const vector<vector<PMap>> &cand, bool is_vec) {
    vector<BasisOp> res;
    vector<PMap> ortho;
    for (const auto &op : cand) {
        const PMap &v = op[0];
        if (v.empty()) continue;
        PMap cur = v;
        for (const auto &bv : ortho) {
            cd dot = 0;
            for (const auto &kv : bv) {
                auto it = cur.find(kv.first);
                if (it != cur.end()) dot += conj(kv.second) * it->second;
            }
            if (abs(dot) > 1e-12) {
                for (const auto &kv : bv) cur[kv.first] -= dot * kv.second;
            }
        }
        double nrm2 = 0;
        for (const auto &kv : cur) nrm2 += norm(kv.second);
        if (nrm2 > 1e-10) {
            double inv = 1.0 / sqrt(nrm2);
            PMap bv;
            for (const auto &kv : cur) if (abs(kv.second) > 1e-12) bv[kv.first] = kv.second * inv;
            ortho.push_back(std::move(bv));
            BasisOp bo;
            bo.is_vec = is_vec;
            for (const auto &pm : op)
                bo.comps.push_back({to_pvec(pm), to_pvec(transform_pmap(pm, 0))});
            res.push_back(std::move(bo));
        }
    }
    return res;
}

int main() {
    auto t0 = chrono::steady_clock::now();
    init_ops();

    Mat4 *Xlist[3] = {T_op, B_op, Bd_op};
    pair<int, int> pairs2[8] = {{0,0},{1,0},{2,0},{0,1},{0,2},{1,1},{1,2},{2,1}};

    // 1-dimer + 2-dimer + 3-dimer (all 3 corners of Q_NE!) + 4-dimer plaquette Q_NE!
    vector<PMap> raw_scalar;
    {
        RawOp op; op.push_back({1.0, {{{0, 0}, PT}}});
        raw_scalar.push_back(raw_to_pmap(op));
    }
    vector<pair<int, int>> nbrs = {{1, 0}, {0, 1}, {1, 1}};
    for (auto nb : nbrs) {
        RawOp op; op.push_back({1.0, {{{0, 0}, PT}, {nb, PT}}});
        raw_scalar.push_back(raw_to_pmap(op));
        for (auto pr : pairs2) {
            RawOp o2;
            for (int a = 0; a < 3; a++) o2.push_back({1.0, {{{0, 0}, Xlist[pr.first][a]}, {nb, Xlist[pr.second][a]}}});
            raw_scalar.push_back(raw_to_pmap(o2));
        }
    }

    // 3-dimer scalar ops on the 3 corners of Q_NE:
    vector<pair<pair<int, int>, pair<int, int>>> tri3 = {
        {{1, 0}, {0, 1}}, {{1, 0}, {1, 1}}, {{0, 1}, {1, 1}}
    };
    pair<int, int> pairs3[4] = {{0,0},{1,0},{0,1},{1,1}};
    int eps3[5][3] = {{0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,1,1}};
    for (auto tr : tri3) {
        auto s1 = tr.first, s2 = tr.second;
        {
            RawOp op; op.push_back({1.0, {{{0, 0}, PT}, {s1, PT}, {s2, PT}}});
            raw_scalar.push_back(raw_to_pmap(op));
        }
        for (auto pr : pairs3) {
            RawOp o1, o2, o3;
            for (int a = 0; a < 3; a++) {
                o1.push_back({1.0, {{{0, 0}, PT}, {s1, Xlist[pr.first][a]}, {s2, Xlist[pr.second][a]}}});
                o2.push_back({1.0, {{s1, PT}, {{0, 0}, Xlist[pr.first][a]}, {s2, Xlist[pr.second][a]}}});
                o3.push_back({1.0, {{s2, PT}, {{0, 0}, Xlist[pr.first][a]}, {s1, Xlist[pr.second][a]}}});
            }
            raw_scalar.push_back(raw_to_pmap(o1));
            raw_scalar.push_back(raw_to_pmap(o2));
            raw_scalar.push_back(raw_to_pmap(o3));
        }
        for (int k = 0; k < 5; k++) {
            RawOp op;
            for (int e = 0; e < 6; e++)
                op.push_back({cd(0, EPS[e].sgn), {{{0, 0}, Xlist[eps3[k][0]][EPS[e].a]},
                                                  {s1, Xlist[eps3[k][1]][EPS[e].b]},
                                                  {s2, Xlist[eps3[k][2]][EPS[e].c]}}});
            raw_scalar.push_back(raw_to_pmap(op));
        }
    }

    // 4-dimer plaquette scalar ops on Q_NE = {q0=(0,0), q1=(1,0), q2=(1,1), q3=(0,1)}!
    pair<int, int> q[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    {
        RawOp op; op.push_back({1.0, {{q[0], PT}, {q[1], PT}, {q[2], PT}, {q[3], PT}}});
        raw_scalar.push_back(raw_to_pmap(op));
    }
    int pairings[3][4] = {{0, 1, 2, 3}, {0, 3, 1, 2}, {0, 2, 1, 3}};
    int q4_types[4][4] = {
        {1, 1, 1, 1}, // (B.B)(B.B)
        {0, 0, 0, 0}, // (T.T)(T.T)
        {1, 1, 0, 0}, // (B.B)(T.T)
        {1, 0, 1, 0}  // (B.T)(B.T)
    };
    for (int p = 0; p < 3; p++) {
        int i0 = pairings[p][0], i1 = pairings[p][1], i2 = pairings[p][2], i3 = pairings[p][3];
        for (int t = 0; t < 4; t++) {
            RawOp op;
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    op.push_back({1.0, {{q[i0], Xlist[q4_types[t][0]][a]}, {q[i1], Xlist[q4_types[t][1]][a]},
                                        {q[i2], Xlist[q4_types[t][2]][b]}, {q[i3], Xlist[q4_types[t][3]][b]}}});
            raw_scalar.push_back(raw_to_pmap(op));
        }
        for (auto pr : vector<pair<int,int>>{{0,0},{1,1}}) {
            RawOp o1, o2;
            for (int a = 0; a < 3; a++) {
                o1.push_back({1.0, {{q[i0], PT}, {q[i1], PT}, {q[i2], Xlist[pr.first][a]}, {q[i3], Xlist[pr.second][a]}}});
                o2.push_back({1.0, {{q[i2], PT}, {q[i3], PT}, {q[i0], Xlist[pr.first][a]}, {q[i1], Xlist[pr.second][a]}}});
            }
            raw_scalar.push_back(raw_to_pmap(o1));
            raw_scalar.push_back(raw_to_pmap(o2));
        }
    }

    // Raw vector ops (1-, 2-, and 3-dimer on L_NE!)
    vector<vector<PMap>> raw_vec;
    for (int x = 0; x < 2; x++) {
        vector<PMap> v(3);
        for (int a = 0; a < 3; a++) { RawOp op; op.push_back({1.0, {{{0, 0}, Xlist[x][a]}}}); v[a] = raw_to_pmap(op); }
        raw_vec.push_back(std::move(v));
    }
    for (auto nb : nbrs) {
        for (int x = 0; x < 3; x++) {
            vector<PMap> v1(3), v2(3);
            for (int a = 0; a < 3; a++) {
                RawOp o1, o2;
                o1.push_back({1.0, {{{0, 0}, PT}, {nb, Xlist[x][a]}}});
                o2.push_back({1.0, {{{0, 0}, Xlist[x][a]}, {nb, PT}}});
                v1[a] = raw_to_pmap(o1); v2[a] = raw_to_pmap(o2);
            }
            raw_vec.push_back(std::move(v1)); raw_vec.push_back(std::move(v2));
        }
        for (auto pr : pairs2) {
            vector<PMap> v(3);
            for (int a = 0; a < 3; a++) {
                RawOp op;
                for (int e = 0; e < 6; e++)
                    if (EPS[e].a == a)
                        op.push_back({cd(0, EPS[e].sgn), {{{0, 0}, Xlist[pr.first][EPS[e].b]}, {nb, Xlist[pr.second][EPS[e].c]}}});
                v[a] = raw_to_pmap(op);
            }
            raw_vec.push_back(std::move(v));
        }
    }
    // 3-dimer vector ops on L_NE = ((1,0),(0,1))
    vector<pair<pair<int, int>, pair<int, int>>> tri3_v = { {{1, 0}, {0, 1}} };
    int v3[4][3] = {{0,0,0},{0,0,1},{0,1,0},{1,0,0}};
    for (auto tr : tri3_v) {
        auto s1 = tr.first, s2 = tr.second;
        for (int x = 0; x < 2; x++) {
            vector<PMap> v1(3), v2(3), v3p(3);
            for (int a = 0; a < 3; a++) {
                RawOp o1, o2, o3;
                o1.push_back({1.0, {{{0, 0}, PT}, {s1, PT}, {s2, Xlist[x][a]}}});
                o2.push_back({1.0, {{{0, 0}, PT}, {s1, Xlist[x][a]}, {s2, PT}}});
                o3.push_back({1.0, {{{0, 0}, Xlist[x][a]}, {s1, PT}, {s2, PT}}});
                v1[a] = raw_to_pmap(o1); v2[a] = raw_to_pmap(o2); v3p[a] = raw_to_pmap(o3);
            }
            raw_vec.push_back(std::move(v1)); raw_vec.push_back(std::move(v2)); raw_vec.push_back(std::move(v3p));
        }
        for (int k = 0; k < 4; k++) {
            vector<PMap> u1(3), u2(3), u3(3);
            for (int a = 0; a < 3; a++) {
                RawOp o1, o2, o3;
                for (int b = 0; b < 3; b++) {
                    o1.push_back({1.0, {{{0, 0}, Xlist[v3[k][0]][b]}, {s1, Xlist[v3[k][1]][b]}, {s2, Xlist[v3[k][2]][a]}}});
                    o2.push_back({1.0, {{{0, 0}, Xlist[v3[k][0]][b]}, {s2, Xlist[v3[k][2]][b]}, {s1, Xlist[v3[k][1]][a]}}});
                    o3.push_back({1.0, {{s1, Xlist[v3[k][1]][b]}, {s2, Xlist[v3[k][2]][b]}, {{0, 0}, Xlist[v3[k][0]][a]}}});
                }
                u1[a] = raw_to_pmap(o1); u2[a] = raw_to_pmap(o2); u3[a] = raw_to_pmap(o3);
            }
            raw_vec.push_back(std::move(u1)); raw_vec.push_back(std::move(u2)); raw_vec.push_back(std::move(u3));
        }
    }

    // Project into 8 D2 x Spin blocks
    struct Block { string name; bool is_vec; vector<BasisOp> ops; };
    vector<Block> blocks;
    int signs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (int s = 0; s < 4; s++) {
        double sx_s = signs[s][0], sy_s = signs[s][1];
        vector<vector<PMap>> cs;
        for (const auto &pm : raw_scalar) cs.push_back({project_d2_pmap(pm, sx_s, sy_s)});
        auto bs = prune_ops(cs, false);
        if (!bs.empty()) blocks.push_back({"S0_" + to_string((int)sx_s) + "_" + to_string((int)sy_s), false, std::move(bs)});

        vector<vector<PMap>> cv;
        for (const auto &v : raw_vec) {
            vector<PMap> pv(3);
            for (int a = 0; a < 3; a++) pv[a] = project_d2_pmap(v[a], sx_s, sy_s);
            cv.push_back(std::move(pv));
        }
        auto bv = prune_ops(cv, true);
        if (!bv.empty()) blocks.push_back({"S1_" + to_string((int)sx_s) + "_" + to_string((int)sy_s), true, std::move(bv)});
    }

    int D_vars = 0;
    vector<int> ns;
    struct ColTask { int blk, i, j, col; };
    vector<ColTask> tasks;
    for (int b = 0; b < (int)blocks.size(); b++) {
        int n = blocks[b].ops.size();
        ns.push_back(n);
        printf("  Block %s: %d ops\n", blocks[b].name.c_str(), n);
        for (int i = 0; i < n; i++)
            for (int j = i; j < n; j++) tasks.push_back({b, i, j, D_vars++});
    }
    printf("Total D_vars = %d, computing Gram products across 10 threads...\n", D_vars);
    fflush(stdout);

    vector<vector<pair<PKey, double>>> col_res(D_vars);
    int n_threads = 10;
    vector<thread> threads;
    for (int th = 0; th < n_threads; th++) {
        threads.emplace_back([&, th]() {
            for (int idx = th; idx < D_vars; idx += n_threads) {
                const auto &tk = tasks[idx];
                const auto &op1 = blocks[tk.blk].ops[tk.i];
                const auto &op2 = blocks[tk.blk].ops[tk.j];
                PMap acc;
                for (size_t mu = 0; mu < op1.comps.size(); mu++) {
                    mul_canon_acc(op1.comps[mu].first, op2.comps[mu].first, acc);
                    mul_canon_acc(op1.comps[mu].second, op2.comps[mu].second, acc);
                }
                double scale = (tk.i == tk.j) ? 1.0 : sqrt(2.0);
                auto &dst = col_res[idx];
                dst.reserve(acc.size());
                for (const auto &kv : acc) {
                    double rv = kv.second.real() * scale;
                    if (fabs(rv) > 1e-10) dst.push_back({kv.first, rv});
                }
            }
        });
    }
    for (auto &t : threads) t.join();

    unordered_map<PKey, int, PKeyHash> key_to_row;
    for (int c = 0; c < D_vars; c++) {
        for (const auto &kv : col_res[c]) {
            if (key_to_row.find(kv.first) == key_to_row.end()) {
                int rid = key_to_row.size();
                key_to_row[kv.first] = rid;
            }
        }
    }
    int M_rows = key_to_row.size();
    printf("Built A: %d rows x %d vars in %.2fs\n",
           M_rows, D_vars, chrono::duration<double>(chrono::steady_clock::now() - t0).count());
    fflush(stdout);

    vector<vector<pair<int, double>>> col_sp(D_vars), row_sp(M_rows);
    for (int c = 0; c < D_vars; c++) {
        col_sp[c].reserve(col_res[c].size());
        for (const auto &kv : col_res[c]) {
            int r = key_to_row[kv.first];
            col_sp[c].push_back({r, kv.second});
            row_sp[r].push_back({c, kv.second});
        }
        col_res[c].clear(); col_res[c].shrink_to_fit();
    }

    // Build b_pt and b_tri
    PMap I_pm; I_pm[PKey{}] = 1.0; PVec I_pv = to_pvec(I_pm);
    RawOp H_pt_raw; H_pt_raw.push_back({1.0, {{{0, 0}, PT}}});
    PMap H_pt_pm = raw_to_pmap(H_pt_raw), H_pt_d;
    mul_canon_acc(I_pv, to_pvec(H_pt_pm), H_pt_d);
    mul_canon_acc(I_pv, to_pvec(transform_pmap(H_pt_pm, 0)), H_pt_d);

    RawOp H_tri_raw;
    for (int a = 0; a < 3; a++) {
        H_tri_raw.push_back({1.0, {{{0, 0}, S1[a]}, {{-1, 0}, T_op[a]}}});
        H_tri_raw.push_back({1.0, {{{0, 0}, S2[a]}, {{1, 0}, T_op[a]}}});
    }
    PMap H_tri_pm = raw_to_pmap(H_tri_raw), H_tri_d;
    mul_canon_acc(I_pv, to_pvec(H_tri_pm), H_tri_d);
    mul_canon_acc(I_pv, to_pvec(transform_pmap(H_tri_pm, 0)), H_tri_d);

    vector<double> b_pt(M_rows, 0.0), b_tri(M_rows, 0.0);
    for (const auto &kv : H_pt_d) b_pt[key_to_row.at(kv.first)] = kv.second.real();
    for (const auto &kv : H_tri_d) b_tri[key_to_row.at(kv.first)] = kv.second.real();

    // Compute ATA = A^T A in parallel
    auto t1 = chrono::steady_clock::now();
    vector<double> ATA((size_t)D_vars * D_vars, 0.0);
    vector<thread> t_ata;
    for (int th = 0; th < n_threads; th++) {
        t_ata.emplace_back([&, th]() {
            for (int r = 0; r < M_rows; r++) {
                const auto &rv = row_sp[r];
                int sz = rv.size();
                for (int a = 0; a < sz; a++) {
                    int c1 = rv[a].first;
                    if (c1 % n_threads != th) continue;
                    double v1 = rv[a].second;
                    double *row_ptr = &ATA[(size_t)c1 * D_vars];
                    for (int b = a; b < sz; b++) row_ptr[rv[b].first] += v1 * rv[b].second;
                }
            }
        });
    }
    for (auto &t : t_ata) t.join();
    for (int i = 0; i < D_vars; i++)
        for (int j = i + 1; j < D_vars; j++)
            ATA[(size_t)j * D_vars + i] = ATA[(size_t)i * D_vars + j];
    printf("Computed ATA (%dx%d) in %.2fs, running pivoted Cholesky dpstrf...\n",
           D_vars, D_vars, chrono::duration<double>(chrono::steady_clock::now() - t1).count());
    fflush(stdout);

    // ULTRA-FAST Pivoted Cholesky dpstrf_!
    // Factorizes P^T ATA P = L L^T (uplo='L'), where L is D_vars x rank!
    auto t2 = chrono::steady_clock::now();
    char uplo_L = 'L';
    __LAPACK_int N = D_vars, lda = D_vars, rank_l = 0, info = 0;
    double tol = 1e-10;
    vector<__LAPACK_int> piv(D_vars);
    vector<double> work_p(2 * D_vars);
    dpstrf_(&uplo_L, &N, ATA.data(), &lda, piv.data(), &rank_l, &tol, work_p.data(), &info);
    int rank = (int)rank_l;
    printf("dpstrf done in %.2fs: rank=%d / %d (info=%d)\n",
           chrono::duration<double>(chrono::steady_clock::now() - t2).count(), rank, D_vars, (int)info);
    fflush(stdout);

    // Extract unpermuted L_unperm (D_vars x rank, col-major): ATA = L_unperm * L_unperm^T!
    // In dpstrf_(uplo='L'), column j (0 <= j < rank) has zeros for i < j, and row i corresponds to original index piv[i]-1!
    auto t3 = chrono::steady_clock::now();
    vector<double> L_mat((size_t)D_vars * rank, 0.0);
    for (int j = 0; j < rank; j++) {
        const double *col_src = &ATA[(size_t)j * D_vars];
        double *col_dst = &L_mat[(size_t)j * D_vars];
        for (int i = j; i < D_vars; i++) {
            int orig_i = (int)piv[i] - 1;
            col_dst[orig_i] = col_src[i];
        }
    }
    ATA.clear(); ATA.shrink_to_fit();

    // Thin QR of L_mat (D_vars x rank) -> Q (D_vars x rank) is exact orthonormal basis of row_space(A),
    // and R (rank x rank) satisfies L_mat = Q R, so ATA = Q (R R^T) Q^T!
    vector<double> Q_mat = L_mat;
    vector<double> tau(rank);
    __LAPACK_int M_q = D_vars, N_q = rank, lda_q = D_vars, lwork_q = -1;
    double wkopt = 0;
    dgeqrf_(&M_q, &N_q, Q_mat.data(), &lda_q, tau.data(), &wkopt, &lwork_q, &info);
    lwork_q = (__LAPACK_int)wkopt;
    vector<double> work_q(lwork_q);
    dgeqrf_(&M_q, &N_q, Q_mat.data(), &lda_q, tau.data(), work_q.data(), &lwork_q, &info);
    assert(info == 0);

    // Copy upper-triangular R (rank x rank, col-major)
    vector<double> R_mat((size_t)rank * rank, 0.0);
    for (int j = 0; j < rank; j++)
        for (int i = 0; i <= j; i++)
            R_mat[(size_t)j * rank + i] = Q_mat[(size_t)j * D_vars + i];

    // Form explicit Q (D_vars x rank)
    lwork_q = -1;
    dorgqr_(&M_q, &N_q, &N_q, Q_mat.data(), &lda_q, tau.data(), &wkopt, &lwork_q, &info);
    lwork_q = (__LAPACK_int)wkopt;
    work_q.resize(lwork_q);
    dorgqr_(&M_q, &N_q, &N_q, Q_mat.data(), &lda_q, tau.data(), work_q.data(), &lwork_q, &info);
    assert(info == 0);
    L_mat.clear(); L_mat.shrink_to_fit();
    printf("Thin QR done in %.2fs!\n", chrono::duration<double>(chrono::steady_clock::now() - t3).count());
    fflush(stdout);

    auto matvec_A = [&](const vector<double> &x) {
        vector<double> y(M_rows, 0.0);
        for (int c = 0; c < D_vars; c++) {
            double xc = x[c];
            if (fabs(xc) < 1e-15) continue;
            for (const auto &kv : col_sp[c]) y[kv.first] += kv.second * xc;
        }
        return y;
    };
    auto matvec_AT = [&](const vector<double> &y) {
        vector<double> x(D_vars, 0.0);
        for (int c = 0; c < D_vars; c++) {
            double s = 0;
            for (const auto &kv : col_sp[c]) s += kv.second * y[kv.first];
            x[c] = s;
        }
        return x;
    };

    char jobz = 'V', uplo_U = 'U';
    auto proj_psd = [&](const vector<double> &x, vector<double> &out) {
        out.resize(D_vars);
        int idx = 0;
        for (int n : ns) {
            vector<double> G((size_t)n * n, 0.0);
            for (int i = 0; i < n; i++) {
                G[i * n + i] = x[idx++];
                for (int j = i + 1; j < n; j++) {
                    double v = x[idx++] / sqrt(2.0);
                    G[i * n + j] = G[j * n + i] = v;
                }
            }
            vector<double> w(n);
            __LAPACK_int nn = n, ldaa = n, inf = 0, lw = -1, liw = -1;
            double wo = 0; __LAPACK_int iwo = 0;
            dsyevd_(&jobz, &uplo_U, &nn, G.data(), &ldaa, w.data(), &wo, &lw, &iwo, &liw, &inf);
            lw = (__LAPACK_int)wo; liw = iwo;
            vector<double> wk(lw); vector<__LAPACK_int> iwk(liw);
            dsyevd_(&jobz, &uplo_U, &nn, G.data(), &ldaa, w.data(), wk.data(), &lw, iwk.data(), &liw, &inf);
            vector<double> Vw((size_t)n * n, 0.0);
            for (int k = 0; k < n; k++) {
                double ev = w[k] > 0.0 ? w[k] : 0.0;
                for (int i = 0; i < n; i++) Vw[k * n + i] = G[k * n + i] * ev;
            }
            vector<double> Gp((size_t)n * n, 0.0);
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, n, n, n, 1.0, Vw.data(), n, G.data(), n, 0.0, Gp.data(), n);
            int p = idx - n * (n + 1) / 2;
            for (int i = 0; i < n; i++) {
                out[p++] = Gp[i * n + i];
                for (int j = i + 1; j < n; j++) out[p++] = Gp[i * n + j] * sqrt(2.0);
            }
        }
    };

    // Solve xp = A^+ b: since ATA = Q R R^T Q^T, (Q R R^T Q^T) xp = A^T b -> R R^T (Q^T xp) = Q^T (A^T b)!
    vector<double> g_tests = {0.60, 0.61, 0.62, 0.63, 0.64, 0.65};
    vector<double> tmp_r(rank), z(D_vars), x_aff(D_vars), x_psd(D_vars), diff(D_vars), refl(D_vars);
    bool have_warm = false;
    for (double g_test : g_tests) {
        vector<double> b(M_rows);
        for (int r = 0; r < M_rows; r++) b[r] = b_pt[r] + g_test * b_tri[r];
        auto ATb = matvec_AT(b);
        cblas_dgemv(CblasColMajor, CblasTrans, D_vars, rank, 1.0, Q_mat.data(), D_vars, ATb.data(), 1, 0.0, tmp_r.data(), 1);
        // Solve R * u = tmp_r, then R^T * y = u!
        cblas_dtrsv(CblasColMajor, CblasUpper, CblasNoTrans, CblasNonUnit, rank, R_mat.data(), rank, tmp_r.data(), 1);
        cblas_dtrsv(CblasColMajor, CblasUpper, CblasTrans, CblasNonUnit, rank, R_mat.data(), rank, tmp_r.data(), 1);
        vector<double> xp(D_vars);
        cblas_dgemv(CblasColMajor, CblasNoTrans, D_vars, rank, 1.0, Q_mat.data(), D_vars, tmp_r.data(), 1, 0.0, xp.data(), 1);

        auto Axp = matvec_A(xp);
        double res0 = 0;
        for (int r = 0; r < M_rows; r++) res0 += (Axp[r] - b[r]) * (Axp[r] - b[r]);
        res0 = sqrt(res0);
        if (res0 > 1e-5) { printf("g=%.3f: b not in range(A) res0=%.2e\n", g_test, res0); break; }

        if (!have_warm) z = xp;
        double best_res = 1e9;
        bool ok = false;
        auto tg = chrono::steady_clock::now();
        for (int it = 1; it <= 4000; it++) {
            for (int i = 0; i < D_vars; i++) diff[i] = z[i] - xp[i];
            cblas_dgemv(CblasColMajor, CblasTrans, D_vars, rank, 1.0, Q_mat.data(), D_vars, diff.data(), 1, 0.0, tmp_r.data(), 1);
            x_aff = z;
            cblas_dgemv(CblasColMajor, CblasNoTrans, D_vars, rank, -1.0, Q_mat.data(), D_vars, tmp_r.data(), 1, 1.0, x_aff.data(), 1);
            for (int i = 0; i < D_vars; i++) refl[i] = 2.0 * x_aff[i] - z[i];
            proj_psd(refl, x_psd);
            for (int i = 0; i < D_vars; i++) z[i] += (x_psd[i] - x_aff[i]);
            if (it % 200 == 0 || it == 1) {
                auto Ax = matvec_A(x_psd);
                double res = 0;
                for (int r = 0; r < M_rows; r++) res += (Ax[r] - b[r]) * (Ax[r] - b[r]);
                res = sqrt(res);
                if (res < best_res) best_res = res;
                if (res < 1e-7) {
                    printf("g=%.3f: FEASIBLE in %d iters (%.2fs)! ||Ax-b||=%.2e\n",
                           g_test, it, chrono::duration<double>(chrono::steady_clock::now() - tg).count(), res);
                    fflush(stdout);
                    ok = true;
                    have_warm = true;
                    break;
                }
            }
        }
        if (!ok) {
            auto Ax = matvec_A(x_psd);
            double res = 0;
            for (int r = 0; r < M_rows; r++) res += (Ax[r] - b[r]) * (Ax[r] - b[r]);
            res = sqrt(res);
            printf("g=%.3f: after 4000 iters (%.2fs) ||Ax-b||=%.2e (best=%.2e)\n",
                   g_test, chrono::duration<double>(chrono::steady_clock::now() - tg).count(), res, best_res);
            fflush(stdout);
            if (res > 1e-3) break;
        }
    }
    return 0;
}
