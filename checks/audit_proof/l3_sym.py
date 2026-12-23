import numpy as np, warnings, itertools
warnings.filterwarnings("ignore")
D="./"
V=np.fromfile(D+"rdm23_basis.bin").reshape(23,256); d=23
src=[1,2,3,0];fl=[0,1,0,1]; r90=np.zeros(256,int)
for s in range(256):
    n=0
    for k in range(4):
        o=src[k];b0=(s>>(2*o))&1;b1=(s>>(2*o+1))&1
        if fl[k]: b0,b1=b1,b0
        n|=b0<<(2*k)|b1<<(2*k+1)
    r90[s]=n
R=V[:,r90]@V.T   # same convention as Plaq4Basis23: sum_x V[a][r90[x]] V[b][x]
R2=R@R; I=np.eye(d)
x=np.fromfile(D+"phase46_3d_wv_best.bin")[4:]; m2=d**4+3*d*d+6; o=393216
MH2,MH3,MV=[x[o+i*m2:o+i*m2+d**4].reshape(d*d,d*d) for i in range(3)]
RR=np.kron(R,R)
def ap(M,T,u,v):
    rest=[a for a in range(4) if a not in(u,v)]; A=T.transpose([u,v]+rest).reshape(d*d,-1); A=M@A
    return A.reshape(d,d,d,d).transpose(np.argsort([u,v]+rest))
H2=lambda T:.5*(ap(MH2,T,0,1)+ap(MH2,T,2,3)+ap(RR@MH2@RR.T,T,0,2)+ap(RR@MH2@RR.T,T,1,3))
H3=lambda T:.5*(ap(MH3,T,0,1)+ap(RR.T@MH3@RR,T,2,3)+ap(MV,T,0,2)+ap(MV,T,1,3))
def act(T,perm,loc):  # state at site p moves to perm[p] with local matrix loc[p]
    T=np.einsum('abcd,ia,jb,kc,ld->ijkl',T,*loc,optimize=True); return T.transpose(np.argsort(perm))
rng=np.random.default_rng(1); T=rng.normal(size=(d,)*4)
def chk(nm,H,perm,loc):
    a=H(act(T,perm,loc)); b=act(H(T),perm,loc); print(nm,"%.1e"%(np.linalg.norm(a-b)/np.linalg.norm(b)))
for nm,L in (("R90",R),("R270",R.T)):
    for pn,perm in (("ccw",(1,3,0,2)),("cw",(2,0,3,1))): chk("L3_2D rotation %s local %s"%(pn,nm),H2,perm,[L]*4)
chk("L3_2D 180",H2,(3,2,1,0),[R2]*4)
for nm,L in (("I",I),("R180",R2)): chk("L3_2D/exchange mirror x local %s"%nm,H2,(1,0,3,2),[L]*4); chk("L3_3D mirror x local %s"%nm,H3,(1,0,3,2),[L]*4)
for nm,(A,B) in (("R270/R90",(R.T,R)),("R90/R270",(R,R.T))): chk("L3_3D swap layers local %s"%nm,H3,(2,3,0,1),[A,A,B,B])
