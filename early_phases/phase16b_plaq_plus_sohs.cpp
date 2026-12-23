// Problem 98 Phase 16B: 2x2 Plaquette Local Cluster + Phase 16A Long-Range 2-Dimer SOHS in 2D
// Exact Wang et al. (2026) hybrid: local 4-dimer RDM positivity + global 5x5 2-dimer SOHS!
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
static Mat4 mat_dag(const Mat4 &A) { Mat4 C = mat_zero(); for (int i=0;i<4;i++) for (int j=0;j<4;j++) C[i][j]=conj(A[j][i]); return C; }
static Mat4 mat_mul(const Mat4 &A, const Mat4 &B) {
    Mat4 C = mat_zero();
    for (int i=0;i<4;i++) for (int k=0;k<4;k++) if (norm(A[i][k])>1e-24) for (int j=0;j<4;j++) C[i][j]+=A[i][k]*B[k][j];
    return C;
}
static Mat4 mat_add(const Mat4 &A, const Mat4 &B, cd s=1.0) { Mat4 C=A; for (int i=0;i<4;i++) for (int j=0;j<4;j++) C[i][j]+=s*B[i][j]; return C; }
static Mat4 mat_scale(const Mat4 &A, cd s) { Mat4 C=A; for (int i=0;i<4;i++) for (int j=0;j<4;j++) C[i][j]*=s; return C; }
static Mat4 kron2(const array<array<cd,2>,2>&A, const array<array<cd,2>,2>&B) {
    Mat4 C = mat_zero();
    for (int i=0;i<2;i++) for (int j=0;j<2;j++) for (int k=0;k<2;k++) for (int l=0;l<2;l++) C[2*i+k][2*j+l]=A[i][j]*B[k][l];
    return C;
}

Mat4 D16[16], D16_dual[16];
vector<pair<uint8_t, cd>> D16_DAG_MUL[16][16];
double D16_SWAP_SGN[16];
struct EpsEntry { int a, b, c; double sgn; };
const EpsEntry EPS[6] = {{0,1,2,1},{1,2,0,1},{2,0,1,1},{0,2,1,-1},{2,1,0,-1},{1,0,2,-1}};
struct QEntry { int a, b; double c; };
const vector<vector<QEntry>> Q_DEF = {
    {{0,0, 1/sqrt(2.0)}, {1,1, -1/sqrt(2.0)}},
    {{0,0, -1/sqrt(6.0)}, {1,1, -1/sqrt(6.0)}, {2,2, 2/sqrt(6.0)}},
    {{0,1, 1/sqrt(2.0)}, {1,0, 1/sqrt(2.0)}},
    {{0,2, 1/sqrt(2.0)}, {2,0, 1/sqrt(2.0)}},
    {{1,2, 1/sqrt(2.0)}, {2,1, 1/sqrt(2.0)}}
};

static void init_dimer_basis() {
    array<array<cd,2>,2> I2={{{{1,0}},{{0,1}}}}, px={{{{0,1}},{{1,0}}}}, py={{{{0,cd(0,-1)}},{{cd(0,1),0}}}}, pz={{{{1,0}},{{0,-1}}}};
    array<array<array<cd,2>,2>,4> P1 = {I2, px, py, pz};
    Mat4 I4 = mat_eye(), SWAP12 = mat_zero(); SWAP12[0][0]=1; SWAP12[1][2]=1; SWAP12[2][1]=1; SWAP12[3][3]=1;
    Mat4 S1[3], S2[3], T_op[3], D_op[3];
    for (int a=0;a<3;a++) { S1[a]=mat_scale(kron2(P1[a+1],I2),0.5); S2[a]=mat_scale(kron2(I2,P1[a+1]),0.5); T_op[a]=mat_add(S1[a],S2[a],1.0); D_op[a]=mat_add(S1[a],S2[a],-1.0); }
    Mat4 PT = mat_scale(I4, 0.75); for (int a=0;a<3;a++) PT=mat_add(PT,mat_mul(S1[a],S2[a]),1.0);
    D16[0]=I4; D16[1]=PT;
    for (int a=0;a<3;a++) { D16[2+a]=T_op[a]; D16[5+a]=mat_mul(D_op[a],PT); D16[8+a]=mat_mul(PT,D_op[a]); }
    for (int m=0;m<5;m++) { Mat4 Qm=mat_zero(); for (const auto &e : Q_DEF[m]) Qm=mat_add(Qm,mat_mul(T_op[e.a],T_op[e.b]),e.c); D16[11+m]=Qm; }
    vector<double> G(256, 0.0);
    for (int i=0;i<16;i++) for (int j=0;j<16;j++) { cd tr=0; for (int r=0;r<4;r++) for (int c=0;c<4;c++) tr+=conj(D16[i][r][c])*D16[j][r][c]; G[j*16+i]=tr.real(); }
    __LAPACK_int N=16, info=0, ipiv[16], lwork=64; double work[64];
    dgetrf_(&N,&N,G.data(),&N,ipiv,&info); dgetri_(&N,G.data(),&N,ipiv,work,&lwork,&info);
    for (int k=0;k<16;k++) { Mat4 M=mat_zero(); for (int i=0;i<16;i++) M=mat_add(M,D16[i],G[k*16+i]); D16_dual[k]=M; }
    auto decomp = [&](const Mat4 &M) {
        vector<pair<uint8_t,cd>> out;
        for (int k=0;k<16;k++) { cd tr=0; for (int r=0;r<4;r++) for (int c=0;c<4;c++) tr+=conj(D16_dual[k][r][c])*M[r][c]; if (abs(tr)>1e-11) out.push_back({(uint8_t)k,tr}); }
        return out;
    };
    for (int i=0;i<16;i++) {
        Mat4 Di_dag=mat_dag(D16[i]);
        for (int j=0;j<16;j++) D16_DAG_MUL[i][j]=decomp(mat_mul(Di_dag,D16[j]));
        D16_SWAP_SGN[i]=decomp(mat_mul(SWAP12,mat_mul(D16[i],SWAP12)))[0].second.real();
    }
}

struct PKey {
    uint8_t n=0, par=0; array<uint16_t,6> s{};
    bool operator==(const PKey &o) const { if (n!=o.n||par!=o.par) return false; for (int i=0;i<n;i++) if (s[i]!=o.s[i]) return false; return true; }
};
struct PKeyHash {
    size_t operator()(const PKey &k) const {
        uint64_t h=(uint64_t(k.n)<<8)|k.par;
        for (int i=0;i<k.n;i++) h^=uint64_t(k.s[i])+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2);
        return (size_t)h;
    }
};
static inline uint16_t pack_site(int x,int y,int idx){ return uint16_t(((x+16)<<10)|((y+16)<<4)|idx); }
static inline int unpack_x(uint16_t v){ return int((v>>10)&0x3F)-16; }
static inline int unpack_y(uint16_t v){ return int((v>>4)&0x3F)-16; }
static inline int unpack_idx(uint16_t v){ return int(v&0xF); }
using PMap = unordered_map<PKey, cd, PKeyHash>;
using PVec = vector<pair<PKey, cd>>;
static PKey make_key(vector<tuple<int,int,int>> sites){ sort(sites.begin(),sites.end()); PKey k; for (auto [x,y,idx]:sites) if (idx!=0) k.s[k.n++]=pack_site(x,y,idx); return k; }
static bool annihilates_singlet(const PMap &pm){
    if (pm.empty()) return false;
    for (const auto &kv:pm){ bool ok=false; for (int i=0;i<kv.first.n;i++){ int idx=unpack_idx(kv.first.s[i]); if (idx!=0&&!(idx>=8&&idx<=10)){ok=true;break;} } if (!ok) return false; }
    return true;
}
static PMap transform_pmap(const PMap &pm, int mode){
    PMap out;
    for (const auto &kv:pm){
        PKey nk; nk.n=kv.first.n; double sgn=1.0;
        for (int i=0;i<nk.n;i++){
            int x=unpack_x(kv.first.s[i]), y=unpack_y(kv.first.s[i]), idx=unpack_idx(kv.first.s[i]), par=(x+y)&1;
            int nx,ny; bool sw=false;
            if (mode==0){nx=-y+1;ny=x;sw=(par!=0);} else if (mode==1){nx=-x;ny=y;sw=(par==0);} else {nx=x;ny=-y;sw=(par!=0);}
            if (sw) sgn*=D16_SWAP_SGN[idx]; nk.s[i]=pack_site(nx,ny,idx);
        }
        sort(nk.s.begin(),nk.s.begin()+nk.n); out[nk]+=kv.second*sgn;
    }
    PMap clean; for (auto &kv:out) if (abs(kv.second)>1e-10) clean.insert(kv); return clean;
}
static PMap project_d2_pmap(const PMap &pm, double sx, double sy){
    PMap mx=transform_pmap(pm,1), my=transform_pmap(pm,2), mxy=transform_pmap(my,1), out;
    for (auto &kv:pm) out[kv.first]+=0.25*kv.second;
    for (auto &kv:mx) out[kv.first]+=0.25*sx*kv.second;
    for (auto &kv:my) out[kv.first]+=0.25*sy*kv.second;
    for (auto &kv:mxy) out[kv.first]+=0.25*sx*sy*kv.second;
    PMap clean; for (auto &kv:out) if (abs(kv.second)>1e-10) clean.insert(kv); return clean;
}
static PVec to_pvec(const PMap &pm){ return PVec(pm.begin(),pm.end()); }
static void canon_add(const PMap &pm, PMap &out) {
    for (const auto &kv : pm) {
        if (abs(kv.second) < 1e-11) continue;
        PKey rk = kv.first;
        if (rk.n == 0) { rk.par = 0; out[rk] += kv.second; }
        else {
            int x0 = unpack_x(rk.s[0]), y0 = unpack_y(rk.s[0]);
            rk.par = uint8_t((x0 + y0) & 1);
            for (int m = 0; m < rk.n; m++) {
                int xm = unpack_x(rk.s[m]) - x0, ym = unpack_y(rk.s[m]) - y0, idx = unpack_idx(rk.s[m]);
                rk.s[m] = pack_site(xm, ym, idx);
            }
            out[rk] += kv.second;
        }
    }
}
static void mul_canon_acc(const PVec &a, const PVec &b, PMap &out){
    vector<pair<PKey,cd>> cur, nxt; cur.reserve(64); nxt.reserve(64);
    for (const auto &t1:a){ cd c1c=conj(t1.second); const PKey &k1=t1.first;
        for (const auto &t2:b){ cd c=c1c*t2.second; const PKey &k2=t2.first;
            cur.clear(); cur.push_back({PKey{},c}); int i=0,j=0;
            while(i<k1.n && j<k2.n){
                uint16_t p1=k1.s[i]>>4, p2=k2.s[j]>>4;
                if (p1<p2){ int i1=k1.s[i++]&0xF; const auto &mul=D16_DAG_MUL[i1][0]; uint16_t pk=uint16_t((p1<<4)|mul[0].first); cd mc=mul[0].second; for (auto &st:cur){st.first.s[st.first.n++]=pk; st.second*=mc;} }
                else if (p2<p1){ uint16_t v2=k2.s[j++]; for (auto &st:cur) st.first.s[st.first.n++]=v2; }
                else {
                    int i1=k1.s[i++]&0xF, i2=k2.s[j++]&0xF; const auto &mul=D16_DAG_MUL[i1][i2];
                    if (mul.empty()){cur.clear();break;}
                    if (mul.size()==1){ uint8_t nidx=mul[0].first; cd mc=mul[0].second; if (nidx==0){for(auto &st:cur)st.second*=mc;} else{uint16_t pk=uint16_t((p1<<4)|nidx); for(auto &st:cur){st.first.s[st.first.n++]=pk;st.second*=mc;}} }
                    else { nxt.clear(); for (const auto &st:cur) for (const auto &m:mul){ PKey nk=st.first; if (m.first!=0) nk.s[nk.n++]=uint16_t((p1<<4)|m.first); nxt.push_back({nk,st.second*m.second}); } cur.swap(nxt); }
                }
            }
            if (cur.empty()) continue;
            while(i<k1.n){ uint16_t p1=k1.s[i]>>4; int i1=k1.s[i++]&0xF; const auto &mul=D16_DAG_MUL[i1][0]; uint16_t pk=uint16_t((p1<<4)|mul[0].first); cd mc=mul[0].second; for (auto &st:cur){st.first.s[st.first.n++]=pk;st.second*=mc;} }
            while(j<k2.n){ uint16_t v2=k2.s[j++]; for (auto &st:cur) st.first.s[st.first.n++]=v2; }
            for (auto &st:cur){ if (abs(st.second)<1e-11) continue; PKey &rk=st.first;
                if (rk.n==0){rk.par=0; out[rk]+=st.second;}
                else { int x0=unpack_x(rk.s[0]), y0=unpack_y(rk.s[0]); rk.par=uint8_t((x0+y0)&1);
                    for (int m=0;m<rk.n;m++){ int xm=unpack_x(rk.s[m])-x0, ym=unpack_y(rk.s[m])-y0, idx=unpack_idx(rk.s[m]); rk.s[m]=pack_site(xm,ym,idx); }
                    out[rk]+=st.second; }
            }
        }
    }
}
struct BasisOp { int spin; vector<pair<PVec, PVec>> comps; };
static vector<BasisOp> prune_ops(const vector<vector<PMap>> &cand, int spin){
    vector<BasisOp> res; vector<PMap> ortho;
    for (const auto &op:cand){ const PMap &v=op[0]; if (!annihilates_singlet(v)) continue;
        PMap cur=v;
        for (const auto &bv:ortho){ cd dot=0; for (const auto &kv:bv){ auto it=cur.find(kv.first); if (it!=cur.end()) dot+=conj(kv.second)*it->second; } if (abs(dot)>1e-12) for (const auto &kv:bv) cur[kv.first]-=dot*kv.second; }
        double nrm2=0; for (const auto &kv:cur) nrm2+=norm(kv.second);
        if (nrm2>1e-10){ double inv=1.0/sqrt(nrm2); PMap bv; for (const auto &kv:cur) if (abs(kv.second)>1e-12) bv[kv.first]=kv.second*inv; ortho.push_back(std::move(bv));
            BasisOp bo; bo.spin=spin; for (const auto &pm:op) bo.comps.push_back({to_pvec(pm), to_pvec(transform_pmap(pm,0))}); res.push_back(std::move(bo)); }
    }
    return res;
}
static inline int idx_X(int type, int a){ return (type==0?2:(type==1?5:8))+a; }

// Build SU(2) basis of 4 dimers (8 spins, 256 states) in computational basis of 4 dimers:
// Each dimer state in computational basis of 2 spins: 0=|uu>, 1=|ud>, 2=|du>, 3=|dd>
// Singlet |s> = (|ud>-|du>)/sqrt(2), so |ssss> is the dimer singlet product state.
static void build_plaq_cols(vector<int> &ns, vector<vector<pair<PKey, cd>>> &col_res) {
    // 4 dimers at sites: d0=(0,0), d1=(1,0), d2=(0,1), d3=(1,1)
    int sites[4][2] = {{0,0}, {1,0}, {0,1}, {1,1}};
    // Build S^2 (256x256 real symmetric) and Sz (diagonal) on 8 spins!
    // Bit k (0..7) = spin k: dimer d has spins 2d and 2d+1 (0=up, 1=down)
    vector<double> S2(256 * 256, 0.0);
    for (int st = 0; st < 256; st++) {
        double sz_tot = 0;
        for (int i = 0; i < 8; i++) sz_tot += ((st >> (7 - i)) & 1) ? -0.5 : 0.5;
        S2[st * 256 + st] = sz_tot * sz_tot + 2.0; // S^2 = Sz^2 + S-S+ + Sz ... wait: compute sum S_i . S_j directly!
    }
    fill(S2.begin(), S2.end(), 0.0);
    for (int st = 0; st < 256; st++) {
        S2[st * 256 + st] += 8 * 0.75;
        for (int i = 0; i < 8; i++) {
            int bi = (st >> (7 - i)) & 1;
            double szi = bi ? -0.5 : 0.5;
            for (int j = i + 1; j < 8; j++) {
                int bj = (st >> (7 - j)) & 1;
                double szj = bj ? -0.5 : 0.5;
                S2[st * 256 + st] += 2.0 * szi * szj;
                if (bi != bj) {
                    int nst = st ^ (1 << (7 - i)) ^ (1 << (7 - j));
                    S2[nst * 256 + st] += 1.0;
                }
            }
        }
    }
    // Group states by Sz (2*Sz in {-8,-6,...,8})
    // Actually, just find highest-weight states (Sz = S, S+ |psi> = 0) for S = 0,1,2,3,4,
    // and apply S- to generate full multiplets!
    // Build S+ and S-
    auto apply_Sm = [&](const vector<double> &v) {
        vector<double> out(256, 0.0);
        for (int st = 0; st < 256; st++) {
            if (fabs(v[st]) < 1e-15) continue;
            for (int i = 0; i < 8; i++) {
                if (!((st >> (7 - i)) & 1)) { // spin up -> spin down
                    int nst = st | (1 << (7 - i));
                    out[nst] += v[st];
                }
            }
        }
        return out;
    };
    // |ssss> vector
    vector<double> v_ssss(256, 0.0);
    for (int m0 : {1, 2}) for (int m1 : {1, 2}) for (int m2 : {1, 2}) for (int m3 : {1, 2}) {
        int sgn = ((m0==2)?-1:1)*((m1==2)?-1:1)*((m2==2)?-1:1)*((m3==2)?-1:1);
        int st = (m0<<6) | (m1<<4) | (m2<<2) | m3;
        v_ssss[st] = sgn * 0.25;
    }

    // For each S = 0..4, find states in Sz = S sector with S^2 = S(S+1)
    // Precompute D16_dual flattened: D16_dual[k][r][c]
    // To decompose a 256x256 real symmetric matrix M into D16^{\otimes 4}:
    // c(k0,k1,k2,k3) = Tr( (D16_dual[k0] x D16_dual[k1] x D16_dual[k2] x D16_dual[k3])^\dagger M )
    // Do 4-stage tensor contraction on M(r0,r1,r2,r3, c0,c1,c2,c3)!
    // Reshape M as [16, 16, 16, 16] where index d is (rd*4 + cd) in 0..15!
    // Then contract each axis d with T[k][rd*4+cd] = conj(D16_dual[k][rd][cd])!
    // Wait: that's a 4-mode tensor-matrix product of size 16^4 = 65536! 4 * 16^5 = 4M ops per matrix!
    // Wait: even faster: only ~500 matrices, 500 * 4M = 2e9 ops -> ~0.3s across 10 threads!
    cd Tmat[16][16];
    for (int k = 0; k < 16; k++)
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                Tmat[k][r * 4 + c] = conj(D16_dual[k][r][c]);

    struct PlaqBlock { int S; vector<vector<vector<double>>> mults; }; // mults[alpha][m_idx] = 256-vec
    vector<PlaqBlock> pblocks;
    for (int S = 0; S <= 4; S++) {
        vector<int> idx_sz;
        for (int st = 0; st < 256; st++) {
            int n_down = __builtin_popcount(st);
            int two_sz = 8 - 2 * n_down;
            if (two_sz == 2 * S) idx_sz.push_back(st);
        }
        int n = idx_sz.size();
        vector<double> sub(n * n, 0.0);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) sub[j * n + i] = S2[idx_sz[j] * 256 + idx_sz[i]];
        vector<double> w(n); char jobz='V', uplo='U'; __LAPACK_int nn=n, ldaa=n, inf=0, lw=-1, liw=-1; double wo=0; __LAPACK_int iwo=0;
        dsyevd_(&jobz, &uplo, &nn, sub.data(), &ldaa, w.data(), &wo, &lw, &iwo, &liw, &inf);
        lw=(__LAPACK_int)wo; liw=iwo; vector<double> wk(lw); vector<__LAPACK_int> iwk(liw);
        dsyevd_(&jobz, &uplo, &nn, sub.data(), &ldaa, w.data(), wk.data(), &lw, iwk.data(), &liw, &inf);

        vector<vector<double>> hw;
        double target = S * (S + 1.0);
        for (int k = 0; k < n; k++) {
            if (fabs(w[k] - target) < 1e-6) {
                vector<double> v(256, 0.0);
                for (int i = 0; i < n; i++) v[idx_sz[i]] = sub[k * n + i];
                if (S == 0) {
                    // Project out |ssss>
                    double dot = 0; for (int i = 0; i < 256; i++) dot += v[i] * v_ssss[i];
                    for (int i = 0; i < 256; i++) v[i] -= dot * v_ssss[i];
                    // Gram-Schmidt against existing hw
                    for (const auto &u : hw) {
                        double d = 0; for (int i = 0; i < 256; i++) d += v[i] * u[i];
                        for (int i = 0; i < 256; i++) v[i] -= d * u[i];
                    }
                    double nrm = 0; for (int i = 0; i < 256; i++) nrm += v[i] * v[i];
                    if (nrm < 1e-8) continue;
                    double inv = 1.0 / sqrt(nrm); for (int i = 0; i < 256; i++) v[i] *= inv;
                }
                hw.push_back(std::move(v));
            }
        }
        PlaqBlock pb; pb.S = S;
        for (const auto &v0 : hw) {
            vector<vector<double>> mult;
            mult.push_back(v0);
            for (int m = S; m > -S; m--) {
                auto vn = apply_Sm(mult.back());
                double norm_fac = sqrt(double(S * (S + 1) - m * (m - 1)));
                for (double &x : vn) x /= norm_fac;
                mult.push_back(std::move(vn));
            }
            pb.mults.push_back(std::move(mult));
        }
        printf("  Plaq Block S=%d: %zu states\n", S, pb.mults.size());
        pblocks.push_back(std::move(pb));
    }

    struct PTask { int b, i, j, col_off; };
    vector<PTask> ptasks;
    int base_col = col_res.size();
    for (int b = 0; b < (int)pblocks.size(); b++) {
        int n = pblocks[b].mults.size();
        ns.push_back(n);
        for (int i = 0; i < n; i++)
            for (int j = i; j < n; j++) ptasks.push_back({b, i, j, base_col + (int)ptasks.size()});
    }
    col_res.resize(base_col + ptasks.size());
    printf("Added %zu plaquette vars (5 SU(2) blocks)\n", ptasks.size()); fflush(stdout);

    int n_threads = 10;
    vector<thread> threads;
    for (int th = 0; th < n_threads; th++) {
        threads.emplace_back([&, th]() {
            vector<cd> buf1(65536), buf2(65536);
            for (size_t idx = th; idx < ptasks.size(); idx += n_threads) {
                const auto &tk = ptasks[idx];
                const auto &m1 = pblocks[tk.b].mults[tk.i];
                const auto &m2 = pblocks[tk.b].mults[tk.j];
                double sc = (tk.i == tk.j) ? 1.0 : (1.0 / sqrt(2.0));
                // Build tensor M[p0*4096 + p1*256 + p2*16 + p3] where pd = rd*4 + cd
                fill(buf1.begin(), buf1.end(), cd(0, 0));
                for (size_t m = 0; m < m1.size(); m++) {
                    const auto &u = m1[m]; const auto &v = m2[m];
                    for (int r = 0; r < 256; r++) {
                        double ur = u[r], vr = v[r];
                        if (fabs(ur) < 1e-14 && fabs(vr) < 1e-14) continue;
                        int r0=(r>>6)&3, r1=(r>>4)&3, r2=(r>>2)&3, r3=r&3;
                        for (int c = 0; c < 256; c++) {
                            double val = ur * v[c] + (tk.i != tk.j ? vr * u[c] : 0.0);
                            if (fabs(val) < 1e-14) continue;
                            int c0=(c>>6)&3, c1=(c>>4)&3, c2=(c>>2)&3, c3=c&3;
                            int pos = ((r0*4+c0)<<12) | ((r1*4+c1)<<8) | ((r2*4+c2)<<4) | (r3*4+c3);
                            buf1[pos] += val * sc;
                        }
                    }
                }
                // 4-stage contraction with Tmat
                // Axis 3 (stride 1)
                fill(buf2.begin(), buf2.end(), cd(0, 0));
                for (int pre = 0; pre < 4096; pre++) {
                    const cd *src = &buf1[pre * 16]; cd *dst = &buf2[pre * 16];
                    for (int k = 0; k < 16; k++) { cd s=0; for (int p=0;p<16;p++) s+=Tmat[k][p]*src[p]; dst[k]=s; }
                }
                // Axis 2 (stride 16)
                fill(buf1.begin(), buf1.end(), cd(0, 0));
                for (int pre = 0; pre < 256; pre++) for (int post = 0; post < 16; post++) {
                    for (int k = 0; k < 16; k++) { cd s=0; for (int p=0;p<16;p++) s+=Tmat[k][p]*buf2[(pre*16+p)*16+post]; buf1[(pre*16+k)*16+post]=s; }
                }
                // Axis 1 (stride 256)
                fill(buf2.begin(), buf2.end(), cd(0, 0));
                for (int pre = 0; pre < 16; pre++) for (int post = 0; post < 256; post++) {
                    for (int k = 0; k < 16; k++) { cd s=0; for (int p=0;p<16;p++) s+=Tmat[k][p]*buf1[(pre*16+p)*256+post]; buf2[(pre*16+k)*256+post]=s; }
                }
                // Axis 0 (stride 4096)
                PMap pm_even;
                for (int post = 0; post < 4096; post++) {
                    int k1=(post>>8)&15, k2=(post>>4)&15, k3=post&15;
                    for (int k0 = 0; k0 < 16; k0++) {
                        cd s = 0;
                        for (int p = 0; p < 16; p++) s += Tmat[k0][p] * buf2[p * 4096 + post];
                        if (abs(s) > 1e-10) {
                            PKey key = make_key({{sites[0][0],sites[0][1],k0},{sites[1][0],sites[1][1],k1},{sites[2][0],sites[2][1],k2},{sites[3][0],sites[3][1],k3}});
                            pm_even[key] += s;
                        }
                    }
                }
                // Symmetrize over even + odd (R90) plaquette and canonicalize
                PMap acc;
                canon_add(pm_even, acc);
                canon_add(transform_pmap(pm_even, 0), acc);
                auto &dst = col_res[tk.col_off];
                dst.reserve(acc.size());
                for (const auto &kv : acc) if (abs(kv.second) > 1e-10) dst.push_back(kv);
            }
        });
    }
    for (auto &t : threads) t.join();
}

int main() {
    auto t0 = chrono::steady_clock::now();
    init_dimer_basis();

    pair<int,int> pairs2[8] = {{0,0},{1,0},{2,0},{0,1},{0,2},{1,1},{1,2},{2,1}};
    vector<pair<pair<int,int>, pair<int,int>>> site_pairs = {
        {{0,0},{1,0}}, {{0,0},{0,1}}, {{0,0},{1,1}},
        {{0,0},{2,0}}, {{0,0},{0,2}}, {{0,0},{2,1}}, {{0,0},{1,2}}
    };
    vector<PMap> raw_scalar;
    { PMap m; m[make_key({{0,0,1}})]=1.0; raw_scalar.push_back(m); }
    for (auto [s0,s1]:site_pairs){
        { PMap m; m[make_key({{s0.first,s0.second,1},{s1.first,s1.second,1}})]=1.0; raw_scalar.push_back(m); }
        for (auto pr:pairs2){ PMap m; for (int a=0;a<3;a++) m[make_key({{s0.first,s0.second,idx_X(pr.first,a)},{s1.first,s1.second,idx_X(pr.second,a)}})]+=1.0; raw_scalar.push_back(m); }
        { PMap m; for (int qm=0;qm<5;qm++) m[make_key({{s0.first,s0.second,11+qm},{s1.first,s1.second,11+qm}})]+=1.0; raw_scalar.push_back(m); }
    }
    vector<vector<PMap>> raw_vec, raw_quad;
    for (int x=0;x<2;x++){ vector<PMap> v(3); for (int a=0;a<3;a++) v[a][make_key({{0,0,idx_X(x,a)}})]=1.0; raw_vec.push_back(std::move(v)); }
    for (auto [s0,s1]:site_pairs){
        for (int x=0;x<3;x++){ vector<PMap> v1(3),v2(3); for (int a=0;a<3;a++){ v1[a][make_key({{s0.first,s0.second,1},{s1.first,s1.second,idx_X(x,a)}})]=1.0; v2[a][make_key({{s0.first,s0.second,idx_X(x,a)},{s1.first,s1.second,1}})]=1.0; } raw_vec.push_back(std::move(v1)); raw_vec.push_back(std::move(v2)); }
        for (auto pr:pairs2){ vector<PMap> v(3); for (int a=0;a<3;a++) for (int e=0;e<6;e++) if (EPS[e].a==a) v[a][make_key({{s0.first,s0.second,idx_X(pr.first,EPS[e].b)},{s1.first,s1.second,idx_X(pr.second,EPS[e].c)}})]+=cd(0,EPS[e].sgn); raw_vec.push_back(std::move(v)); }
    }
    { vector<PMap> q1(5); for (int m=0;m<5;m++) q1[m][make_key({{0,0,11+m}})]=1.0; raw_quad.push_back(std::move(q1)); }
    for (auto [s0,s1]:site_pairs){
        vector<PMap> q1(5),q2(5); for (int m=0;m<5;m++){ q1[m][make_key({{s0.first,s0.second,1},{s1.first,s1.second,11+m}})]=1.0; q2[m][make_key({{s0.first,s0.second,11+m},{s1.first,s1.second,1}})]=1.0; } raw_quad.push_back(std::move(q1)); raw_quad.push_back(std::move(q2));
        for (auto pr:pairs2){ vector<PMap> qv(5); for (int m=0;m<5;m++) for (const auto &e:Q_DEF[m]) qv[m][make_key({{s0.first,s0.second,idx_X(pr.first,e.a)},{s1.first,s1.second,idx_X(pr.second,e.b)}})]+=e.c; raw_quad.push_back(std::move(qv)); }
    }

    struct Block { string name; int spin; vector<BasisOp> ops; };
    vector<Block> blocks;
    int signs[4][2]={{1,1},{1,-1},{-1,1},{-1,-1}};
    for (int s=0;s<4;s++){
        double sx=signs[s][0], sy=signs[s][1];
        vector<vector<PMap>> cs,cv,cq;
        for (const auto &pm:raw_scalar) cs.push_back({project_d2_pmap(pm,sx,sy)});
        auto bs=prune_ops(cs,0); if (!bs.empty()) blocks.push_back({"S0",0,std::move(bs)});
        for (const auto &v:raw_vec){ vector<PMap> pv(3); for (int a=0;a<3;a++) pv[a]=project_d2_pmap(v[a],sx,sy); cv.push_back(std::move(pv)); }
        auto bv=prune_ops(cv,1); if (!bv.empty()) blocks.push_back({"S1",1,std::move(bv)});
        for (const auto &qv:raw_quad){ vector<PMap> pq(5); for (int m=0;m<5;m++) pq[m]=project_d2_pmap(qv[m],sx,sy); cq.push_back(std::move(pq)); }
        auto bq=prune_ops(cq,2); if (!bq.empty()) blocks.push_back({"S2",2,std::move(bq)});
    }

    int D_sohs = 0; vector<int> ns;
    struct ColTask { int blk, i, j, col; }; vector<ColTask> tasks;
    for (int b=0;b<(int)blocks.size();b++){ int n=blocks[b].ops.size(); ns.push_back(n); for (int i=0;i<n;i++) for (int j=i;j<n;j++) tasks.push_back({b,i,j,D_sohs++}); }
    vector<vector<pair<PKey,cd>>> col_res(D_sohs);
    int n_threads = 10; vector<thread> threads;
    for (int th=0;th<n_threads;th++) threads.emplace_back([&,th](){
        for (int idx=th;idx<D_sohs;idx+=n_threads){
            const auto &tk=tasks[idx]; const auto &op1=blocks[tk.blk].ops[tk.i], &op2=blocks[tk.blk].ops[tk.j];
            PMap acc;
            for (size_t mu=0;mu<op1.comps.size();mu++){
                mul_canon_acc(op1.comps[mu].first,op2.comps[mu].first,acc); mul_canon_acc(op1.comps[mu].second,op2.comps[mu].second,acc);
                if (tk.i!=tk.j){ mul_canon_acc(op2.comps[mu].first,op1.comps[mu].first,acc); mul_canon_acc(op2.comps[mu].second,op1.comps[mu].second,acc); }
            }
            double sc=(tk.i==tk.j)?1.0:(1.0/sqrt(2.0));
            for (const auto &kv:acc){ cd v=kv.second*sc; if (abs(v)>1e-10) col_res[idx].push_back({kv.first,v}); }
        }
    });
    for (auto &t:threads) t.join();

    // Append 2x2 plaquette PSD blocks!
    build_plaq_cols(ns, col_res);
    int D_vars = col_res.size();

    unordered_map<PKey, int, PKeyHash> key_to_re, key_to_im;
    int M_rows = 0;
    for (int c=0;c<D_vars;c++) for (const auto &kv:col_res[c]) {
        if (fabs(kv.second.real())>1e-10 && !key_to_re.count(kv.first)) key_to_re[kv.first]=M_rows++;
        if (fabs(kv.second.imag())>1e-10 && !key_to_im.count(kv.first)) key_to_im[kv.first]=M_rows++;
    }
    printf("Total D_vars = %d, M_rows = %d in %.2fs\n", D_vars, M_rows, chrono::duration<double>(chrono::steady_clock::now()-t0).count());
    fflush(stdout);

    vector<vector<pair<int,double>>> col_sp(D_vars), row_sp(M_rows);
    for (int c=0;c<D_vars;c++) {
        col_sp[c].reserve(col_res[c].size());
        for (const auto &kv:col_res[c]) {
            if (fabs(kv.second.real())>1e-10){ int r=key_to_re[kv.first]; col_sp[c].push_back({r,kv.second.real()}); row_sp[r].push_back({c,kv.second.real()}); }
            if (fabs(kv.second.imag())>1e-10){ int r=key_to_im[kv.first]; col_sp[c].push_back({r,kv.second.imag()}); row_sp[r].push_back({c,kv.second.imag()}); }
        }
        col_res[c].clear(); col_res[c].shrink_to_fit();
    }

    PMap I_pm; I_pm[PKey{}]=1.0; PVec I_pv=to_pvec(I_pm);
    PMap H_pt_pm; H_pt_pm[make_key({{0,0,1}})]=1.0;
    PMap H_pt_d; mul_canon_acc(I_pv,to_pvec(H_pt_pm),H_pt_d); mul_canon_acc(I_pv,to_pvec(transform_pmap(H_pt_pm,0)),H_pt_d);
    PMap H_tri_pm;
    for (int a=0;a<3;a++){
        H_tri_pm[make_key({{0,0,2+a},{-1,0,2+a}})]+=0.5; H_tri_pm[make_key({{0,0,5+a},{-1,0,2+a}})]+=0.5; H_tri_pm[make_key({{0,0,8+a},{-1,0,2+a}})]+=0.5;
        H_tri_pm[make_key({{0,0,2+a},{1,0,2+a}})]+=0.5; H_tri_pm[make_key({{0,0,5+a},{1,0,2+a}})]-=0.5; H_tri_pm[make_key({{0,0,8+a},{1,0,2+a}})]-=0.5;
    }
    PMap H_tri_d; mul_canon_acc(I_pv,to_pvec(H_tri_pm),H_tri_d); mul_canon_acc(I_pv,to_pvec(transform_pmap(H_tri_pm,0)),H_tri_d);
    vector<double> b_pt(M_rows,0.0), b_tri(M_rows,0.0);
    for (const auto &kv:H_pt_d) { if (fabs(kv.second.real())>1e-10) b_pt[key_to_re.at(kv.first)]=kv.second.real(); }
    for (const auto &kv:H_tri_d) { if (fabs(kv.second.real())>1e-10) b_tri[key_to_re.at(kv.first)]=kv.second.real(); }

    vector<double> ATA((size_t)D_vars * D_vars, 0.0);
    vector<thread> t_ata;
    for (int th=0;th<n_threads;th++) t_ata.emplace_back([&,th](){
        for (int r=0;r<M_rows;r++){
            const auto &rv=row_sp[r]; int sz=rv.size();
            for (int a=0;a<sz;a++){
                int c1=rv[a].first; if (c1%n_threads!=th) continue;
                double v1=rv[a].second; double *rp=&ATA[(size_t)c1*D_vars];
                for (int b=a;b<sz;b++) rp[rv[b].first]+=v1*rv[b].second;
            }
        }
    });
    for (auto &t:t_ata) t.join();
    for (int i=0;i<D_vars;i++) for (int j=i+1;j<D_vars;j++) ATA[(size_t)j*D_vars+i]=ATA[(size_t)i*D_vars+j];

    char uplo_L='L'; __LAPACK_int N=D_vars, lda=D_vars, rank_l=0, info=0; double tol=1e-10;
    vector<__LAPACK_int> piv(D_vars); vector<double> work_p(2*D_vars);
    dpstrf_(&uplo_L,&N,ATA.data(),&lda,piv.data(),&rank_l,&tol,work_p.data(),&info);
    int rank=(int)rank_l; printf("dpstrf rank=%d / %d\n", rank, D_vars); fflush(stdout);

    vector<double> Q_mat((size_t)D_vars*rank, 0.0);
    for (int j=0;j<rank;j++){ const double *cs=&ATA[(size_t)j*D_vars]; double *cdst=&Q_mat[(size_t)j*D_vars]; for (int i=j;i<D_vars;i++) cdst[(int)piv[i]-1]=cs[i]; }
    ATA.clear(); ATA.shrink_to_fit();

    vector<double> tau(rank); __LAPACK_int M_q=D_vars, N_q=rank, lda_q=D_vars, lwork_q=-1; double wkopt=0;
    dgeqrf_(&M_q,&N_q,Q_mat.data(),&lda_q,tau.data(),&wkopt,&lwork_q,&info);
    lwork_q=(__LAPACK_int)wkopt; vector<double> work_q(lwork_q);
    dgeqrf_(&M_q,&N_q,Q_mat.data(),&lda_q,tau.data(),work_q.data(),&lwork_q,&info);
    vector<double> R_mat((size_t)rank*rank, 0.0);
    for (int j=0;j<rank;j++) for (int i=0;i<=j;i++) R_mat[(size_t)j*rank+i]=Q_mat[(size_t)j*D_vars+i];
    lwork_q=-1; dorgqr_(&M_q,&N_q,&N_q,Q_mat.data(),&lda_q,tau.data(),&wkopt,&lwork_q,&info);
    lwork_q=(__LAPACK_int)wkopt; work_q.resize(lwork_q);
    dorgqr_(&M_q,&N_q,&N_q,Q_mat.data(),&lda_q,tau.data(),work_q.data(),&lwork_q,&info);

    auto matvec_A = [&](const vector<double> &x){ vector<double> y(M_rows,0.0); for (int c=0;c<D_vars;c++){ double xc=x[c]; if (fabs(xc)<1e-15) continue; for (const auto &kv:col_sp[c]) y[kv.first]+=kv.second*xc; } return y; };
    auto matvec_AT = [&](const vector<double> &y){ vector<double> x(D_vars,0.0); for (int c=0;c<D_vars;c++){ double s=0; for (const auto &kv:col_sp[c]) s+=kv.second*y[kv.first]; x[c]=s; } return x; };

    char jobz='V', uplo_U='U';
    auto proj_psd = [&](const vector<double> &x, vector<double> &out){
        out.resize(D_vars); int idx=0;
        for (int n:ns){
            if (n == 1) { out[idx] = max(0.0, x[idx]); idx++; continue; }
            vector<double> G((size_t)n*n,0.0);
            for (int i=0;i<n;i++){ G[i*n+i]=x[idx++]; for (int j=i+1;j<n;j++){ double v=x[idx++]/sqrt(2.0); G[i*n+j]=G[j*n+i]=v; } }
            vector<double> w(n); __LAPACK_int nn=n, ldaa=n, inf=0, lw=-1, liw=-1; double wo=0; __LAPACK_int iwo=0;
            dsyevd_(&jobz,&uplo_U,&nn,G.data(),&ldaa,w.data(),&wo,&lw,&iwo,&liw,&inf);
            lw=(__LAPACK_int)wo; liw=iwo; vector<double> wk(lw); vector<__LAPACK_int> iwk(liw);
            dsyevd_(&jobz,&uplo_U,&nn,G.data(),&ldaa,w.data(),wk.data(),&lw,iwk.data(),&liw,&inf);
            vector<double> Vw((size_t)n*n,0.0);
            for (int k=0;k<n;k++){ double ev=w[k]>0.0?w[k]:0.0; for (int i=0;i<n;i++) Vw[k*n+i]=G[k*n+i]*ev; }
            vector<double> Gp((size_t)n*n,0.0);
            cblas_dgemm(CblasColMajor,CblasNoTrans,CblasTrans,n,n,n,1.0,Vw.data(),n,G.data(),n,0.0,Gp.data(),n);
            int p=idx-n*(n+1)/2;
            for (int i=0;i<n;i++){ out[p++]=Gp[i*n+i]; for (int j=i+1;j<n;j++) out[p++]=Gp[i*n+j]*sqrt(2.0); }
        }
    };

    vector<double> g_tests = {0.58, 0.60, 0.61, 0.62, 0.63, 0.64, 0.65};
    vector<double> tmp_r(rank), z(D_vars), x_aff(D_vars), x_psd(D_vars), diff(D_vars), refl(D_vars);
    bool have_warm = false;
    for (double g_test : g_tests) {
        vector<double> b(M_rows);
        for (int r=0;r<M_rows;r++) b[r]=b_pt[r]+g_test*b_tri[r];
        auto ATb = matvec_AT(b);
        cblas_dgemv(CblasColMajor,CblasTrans,D_vars,rank,1.0,Q_mat.data(),D_vars,ATb.data(),1,0.0,tmp_r.data(),1);
        cblas_dtrsv(CblasColMajor,CblasUpper,CblasNoTrans,CblasNonUnit,rank,R_mat.data(),rank,tmp_r.data(),1);
        cblas_dtrsv(CblasColMajor,CblasUpper,CblasTrans,CblasNonUnit,rank,R_mat.data(),rank,tmp_r.data(),1);
        vector<double> xp(D_vars);
        cblas_dgemv(CblasColMajor,CblasNoTrans,D_vars,rank,1.0,Q_mat.data(),D_vars,tmp_r.data(),1,0.0,xp.data(),1);

        if (!have_warm) z = xp;
        double best_res = 1e9; bool ok = false;
        auto tg = chrono::steady_clock::now();
        for (int it=1;it<=5000;it++) {
            for (int i=0;i<D_vars;i++) diff[i]=z[i]-xp[i];
            cblas_dgemv(CblasColMajor,CblasTrans,D_vars,rank,1.0,Q_mat.data(),D_vars,diff.data(),1,0.0,tmp_r.data(),1);
            x_aff = z;
            cblas_dgemv(CblasColMajor,CblasNoTrans,D_vars,rank,-1.0,Q_mat.data(),D_vars,tmp_r.data(),1,1.0,x_aff.data(),1);
            for (int i=0;i<D_vars;i++) refl[i]=2.0*x_aff[i]-z[i];
            proj_psd(refl, x_psd);
            for (int i=0;i<D_vars;i++) z[i]+=(x_psd[i]-x_aff[i]);
            if (it%250==0 || it==1) {
                auto Ax=matvec_A(x_psd); double res=0;
                for (int r=0;r<M_rows;r++) res+=(Ax[r]-b[r])*(Ax[r]-b[r]);
                res=sqrt(res); if (res<best_res) best_res=res;
                if (res<1e-7) {
                    printf("g=%.3f: FEASIBLE in %d iters (%.2fs)! ||Ax-b||=%.2e\n", g_test, it, chrono::duration<double>(chrono::steady_clock::now()-tg).count(), res);
                    fflush(stdout); ok=true; have_warm=true; break;
                }
            }
        }
        if (!ok) {
            printf("g=%.3f: INFEASIBLE after 5000 iters (%.2fs) best_res=%.2e\n", g_test, chrono::duration<double>(chrono::steady_clock::now()-tg).count(), best_res);
            fflush(stdout); if (best_res>1e-3) break;
        }
    }
    return 0;
}
