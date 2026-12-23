import numpy as np, struct
D="./"
pc=np.array([bin(s).count("1") for s in range(256)])
def spin(sp,t):
    M=np.zeros((256,256))
    for s in range(256):
        up=(s>>sp)&1
        if t==0: M[s,s]=.5 if up else -.5
        elif t==1 and not up: M[s|(1<<sp),s]=1
        elif t==2 and up: M[s^(1<<sp),s]=1
    return M
Sz=sum(spin(i,0) for i in range(8)); Sp=sum(spin(i,1) for i in range(8)); Sm=Sp.T
S2=Sm@Sp+Sz@Sz+Sz
phi=np.zeros(256)
for s in range(256):
    ok=1;sg=1
    for a in range(4):
        b0=(s>>(2*a))&1;b1=(s>>(2*a+1))&1
        if b0==b1: ok=0
        if b0==0: sg=-sg
    if ok: phi[s]=sg/4
src=[1,2,3,0];fl=[0,1,0,1]
r90=np.zeros(256,int)
for s in range(256):
    n=0
    for d in range(4):
        o=src[d];b0=(s>>(2*o))&1;b1=(s>>(2*o+1))&1
        if fl[d]: b0,b1=b1,b0
        n|=b0<<(2*d)|b1<<(2*d+1)
    r90[s]=n
P90=np.zeros((256,256)); P90[r90,np.arange(256)]=1
V=np.fromfile(D+"rdm23_basis.bin").reshape(23,256)
n2=lambda A: np.linalg.norm(A,2)
print("rdm23: ||VV^T-I||=%.2e"%n2(V@V.T-np.eye(23)),"||V0 -+ PhiD||=%.2e"%min(np.linalg.norm(V[0]-phi),np.linalg.norm(V[0]+phi)))
P=V.T@V
for nm,O in (("S+",Sp),("S-",Sm),("Sz",Sz),("R90",P90)): print("  leakage out of 23-dim span under",nm,"%.2e"%n2((np.eye(256)-P)@O@V.T))
S=[0]*6+[1]*12+[2]*5
print("  S^2 residual %.2e"%max(np.linalg.norm(S2@V[k]-S[k]*(S[k]+1)*V[k]) for k in range(23)))
R=V@P90@V.T
for nm,idx in (("sub6",[0,1,2,6,7,8]),("sub5",[0,1,6,7,8])):
    c=[k for k in range(23) if k not in idx]
    Vs=V[idx]; Ps=Vs.T@Vs
    print(" ",nm,"leak S+ %.2e S- %.2e R90 %.2e  R180-I %.2e  R90 offdiag %.2e"%(n2((np.eye(256)-Ps)@Sp@Vs.T),n2((np.eye(256)-Ps)@Sm@Vs.T),n2((np.eye(256)-Ps)@P90@Vs.T),n2((R@R)[np.ix_(idx,idx)]-np.eye(len(idx))),n2(R[np.ix_(idx,idx)]-np.diag(np.diag(R)[idx]))), "diag R90",np.round(np.diag(R)[idx],6))
U=np.fromfile(D+"su2_8spin_U.bin").reshape(256,256)
print("su2_8spin_U: ||UU^T-I||=%.2e"%n2(U@U.T-np.eye(256)),"||U0 -+ PhiD||=%.2e"%min(np.linalg.norm(U[0]-phi),np.linalg.norm(U[0]+phi)))
mult=[14,28,20,7,1];pos=0;r=0
for s,m in enumerate(mult):
    for k in range((2*s+1)*m): r=max(r,np.linalg.norm(S2@U[pos+k]-s*(s+1)*U[pos+k]))
    pos+=(2*s+1)*m
print("  S^2 residual %.2e"%r)
# 12-spin basis
st=[[s for s in range(4096) if bin(s).count("1")==p] for p in range(13)]
raw=np.fromfile(D+"su2_12spin.bin"); mu=[132,297,275,154,54,11,1]; off=0; blocks={p:[] for p in range(13)}
phi12=np.zeros(4096)
for s in range(4096):
    ok=1;sg=1
    for a in range(6):
        b0=(s>>(2*a))&1;b1=(s>>(2*a+1))&1
        if b0==b1: ok=0
        if b0==0: sg=-sg
    if ok: phi12[s]=sg/8
for s in range(7):
    for M in range(-s,s+1):
        c=len(st[M+6]); B=raw[off:off+mu[s]*c].reshape(mu[s],c); off+=mu[s]*c; blocks[M+6].append(B)
        if s==0: print("su2_12spin: row0 -+ PhiD %.2e"%min(np.linalg.norm(B[0]-phi12[st[6]]),np.linalg.norm(B[0]+phi12[st[6]])))
print("  size ok",off==raw.size,"max ||BB^T-I|| per Sz block %.2e"%max(n2(np.vstack(blocks[p])@np.vstack(blocks[p]).T-np.eye(len(st[p]))) for p in range(13)))
# checkpoint invariances of 8-spin gauge matrices (phase46 best)
f=open(D+"phase46_3d_wv_best.bin","rb"); hd=f.read(32); g,h,fc,=struct.unpack("ddd",hd[:24]); n=struct.unpack("Q",hd[24:])[0]
x=np.fromfile(f); print("ckpt46",g,h,fc,n,x.size)
for nm,o in (("O4ev",0),("O4od",65536),("WP",131072),("WB",196608),("O4R",262144),("WC",327680)):
    W=x[o:o+65536].reshape(256,256)
    print("  %-5s ||W||2=%.3f asym=%.1e [S+,W]=%.1e ||W PhiD||=%.1e"%(nm,n2(W),n2(W-W.T),n2(Sp@W-W@Sp),np.linalg.norm(W@phi)))
