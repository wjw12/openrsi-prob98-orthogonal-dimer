// Quick check of A_in / A_out rank for 2x2 plaquette, C_cross5, and C_diamond9 inside phase16a
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <set>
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

static bool fits_in_cluster(const PKey &k, const set<pair<int,int>> &clust) {
    if (k.n == 0) return true;
    // Check if there exists a shift (sx, sy) with (sx+sy)%2 == k.par such that all sites (sx+x, sy+y) are in clust
    // (or in clust rotated by 90 deg, i.e. parity-flipped!)
    for (int rot = 0; rot < 2; rot++) {
        for (auto [cx, cy] : clust) {
            // Try placing site 0 (at 0,0 with parity k.par) at (cx, cy)
            if (((cx + cy) & 1) != ((k.par + rot) & 1)) continue;
            bool ok = true;
            for (int i = 0; i < k.n; i++) {
                int x = unpack_x(k.s[i]), y = unpack_y(k.s[i]);
                int tx = rot ? (cx - y) : (cx + x);
                int ty = rot ? (cy + x) : (cy + y);
                if (!clust.count({tx, ty})) { ok = false; break; }
            }
            if (ok) return true;
        }
    }
    return false;
}

int main() {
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
    struct Block { vector<BasisOp> ops; };
    vector<Block> blocks;
    int signs[4][2]={{1,1},{1,-1},{-1,1},{-1,-1}};
    for (int s=0;s<4;s++){
        double sx=signs[s][0], sy=signs[s][1];
        vector<vector<PMap>> cs,cv,cq;
        for (const auto &pm:raw_scalar) cs.push_back({project_d2_pmap(pm,sx,sy)});
        auto bs=prune_ops(cs,0); if (!bs.empty()) blocks.push_back({std::move(bs)});
        for (const auto &v:raw_vec){ vector<PMap> pv(3); for (int a=0;a<3;a++) pv[a]=project_d2_pmap(v[a],sx,sy); cv.push_back(std::move(pv)); }
        auto bv=prune_ops(cv,1); if (!bv.empty()) blocks.push_back({std::move(bv)});
        for (const auto &qv:raw_quad){ vector<PMap> pq(5); for (int m=0;m<5;m++) pq[m]=project_d2_pmap(qv[m],sx,sy); cq.push_back(std::move(pq)); }
        auto bq=prune_ops(cq,2); if (!bq.empty()) blocks.push_back({std::move(bq)});
    }
    int D_vars=0; struct ColTask{int blk,i,j,col;}; vector<ColTask> tasks;
    for (int b=0;b<(int)blocks.size();b++){ int n=blocks[b].ops.size(); for (int i=0;i<n;i++) for (int j=i;j<n;j++) tasks.push_back({b,i,j,D_vars++}); }
    vector<vector<pair<PKey,cd>>> col_res(D_vars);
    vector<thread> threads;
    for (int th=0;th<10;th++) threads.emplace_back([&,th](){
        for (int idx=th;idx<D_vars;idx+=10){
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

    set<pair<int,int>> c_plaq = {{0,0},{1,0},{0,1},{1,1}};
    set<pair<int,int>> c_cross5 = {{0,0},{1,0},{-1,0},{0,1},{0,-1}};
    set<pair<int,int>> c_diamond9 = {{0,0},{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}}; // wait: 3x3 square!
    set<pair<int,int>> c_d9_true = {{0,0},{1,0},{-1,0},{0,1},{0,-1},{1,1},{-1,-1},{2,0},{-2,0}}; // check exact diamond9 later

    unordered_map<PKey, int, PKeyHash> seen;
    int tot=0, in_plaq=0, in_cross5=0, in_sq9=0;
    for (int c=0;c<D_vars;c++) for (const auto &kv:col_res[c]) if (!seen.count(kv.first)) {
        seen[kv.first] = tot++;
        if (fits_in_cluster(kv.first, c_plaq)) in_plaq++;
        if (fits_in_cluster(kv.first, c_cross5)) in_cross5++;
        if (fits_in_cluster(kv.first, c_diamond9)) in_sq9++;
    }
    printf("Unique PKeys: %d | in 2x2 plaq: %d | in cross5: %d | in 3x3 sq9: %d\n", tot, in_plaq, in_cross5, in_sq9);
    return 0;
}
