"""Independent re-implementation: dimer operators from parameters.npz, no import of check.py.
Dimer states: 0 singlet (ud-du)/sqrt2, 1,2,3 = triplet m=-1,0,1."""
import os
for v in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(v,'4')
import json, numpy as np
from functools import lru_cache
from fractions import Fraction as Fr
from math import factorial as f, sqrt
CERT='./certify/certificate/'
raw=np.load(CERT+'parameters.npz'); info=json.load(open(CERT+'certificate.json'))
UNIT=2.0**-info['bits']
G=Fr(info['g']); HH=Fr(info['h'])
SC={'1':1.0,'g':float(G),'h':float(HH)}
for k in ('a','cv0','ct1','ct2'): SC[k]=int(raw[k])/2.0**info['bits']

# --- spin operators from two spin-1/2 (order uu,ud,du,dd), then rotate to singlet/triplet
sz=np.diag([.5,-.5]); sp=np.array([[0,1.],[0,0]]); I2=np.eye(2)
r=sqrt(.5)
R=np.array([[0,r,-r,0],[0,0,0,1],[0,r,r,0],[1,0,0,0]])   # rows: singlet, t-, t0, t+
def two(a,b): return R@np.kron(a,b)@R.T
S0=(two(sz,I2),two(sp,I2)); S1=(two(I2,sz),two(I2,sp)); T=(S0[0]+S1[0],S0[1]+S1[1])
def dot(A,B): return np.kron(A[0],B[0])+.5*(np.kron(A[1],B[1].T)+np.kron(A[1].T,B[1]))
PT=S0[0]@S1[0]+.5*(S0[1]@S1[1].T+S0[1].T@S1[1])+.75*np.eye(4)
ST=dot(S0,T); TT=dot(T,T)          # ST: spin 0 of first dimer with total spin of the second

# --- own coupled basis: sequential coupling by diagonalisation-free Clebsch-Gordan (Racah), highest weight, then lowering
@lru_cache(None)
def cgc(j1,m1,j2,m2,J,M):
    if m1+m2!=M or J<abs(j1-j2) or J>j1+j2 or abs(m1)>j1 or abs(m2)>j2 or abs(M)>J: return 0.
    s=0
    for k in range(0,j1+j2-J+1):
        d=[k,j1+j2-J-k,j1-m1-k,j2+m2-k,J-j2+m1+k,J-j1-m2+k]
        if min(d)<0: continue
        p=1
        for x in d: p*=f(x)
        s+=Fr((-1)**k,p)
    pre=Fr((2*J+1)*f(J+j1-j2)*f(J-j1+j2)*f(j1+j2-J),f(j1+j2+J+1))*f(J+M)*f(J-M)*f(j1-m1)*f(j1+m1)*f(j2-m2)*f(j2+m2)
    v=sqrt(pre)*float(s)
    return v
def coupled(site,n):
    """site: list of (offset,j). Returns {J: array (count, 2J+1, d^n)} ordered as: product over type tuples, then previous J ascending."""
    from itertools import product
    d=sum(2*j+1 for _,j in site); out={}
    for t in product(range(len(site)),repeat=n):
        cur={0:np.ones((1,1,1))}
        for a in t:
            off,j=site[a]; new={}
            for K in range(0,max(cur)+j+1):
                rows=[]
                for J in sorted(cur):
                    if not abs(J-j)<=K<=J+j: continue
                    A=cur[J]; c,_,D=A.shape; B=np.zeros((c,2*K+1,D,d))
                    for M in range(-K,K+1):
                        for m in range(-j,j+1):
                            if abs(M-m)<=J:
                                B[:,M+K,:,off+m+j]+=cgc(J,M-m,j,m,K,M)*A[:,M-m+J,:]
                    rows.append(B.reshape(c,2*K+1,D*d))
                if rows: new[K]=np.concatenate(rows)
            cur=new
        for J,A in cur.items(): out.setdefault(J,[]).append(A)
    return {J:np.concatenate(v) for J,v in sorted(out.items())}
DSITE=[(0,0),(1,1)]
PSPIN=[0]*6+[1]*4+[2]
PSITE=[]; o=0
for j in PSPIN: PSITE.append((o,j)); o+=2*j+1
def load(name,site,n):
    U=coupled(site,n); fl=raw[name].astype(float)*UNIT; o=0; D=next(iter(U.values())).shape[2]; X=np.zeros((D,D))
    for J,A in U.items():
        k=len(A); q=k*(k+1)//2; p=np.zeros((k,k)); il=np.tril_indices(k); p[il]=fl[o:o+q]; p=p+p.T-np.diag(np.diag(p)); o+=q
        for m in range(2*J+1): X+=A[:,m].T@(p@A[:,m])
    assert o==len(fl)
    return X
def flipvec(n,fl):
    v=np.ones(1)
    for x in fl: v=np.multiply.outer(v,np.array([-1. if x else 1.,1,1,1])).ravel()
    return v
def frame_op(X,src,n):
    """X acts on a frame whose slot k is original dimer src[k][0] with flip src[k][1]; returns the matrix in the original order."""
    s=flipvec(n,[f for _,f in src]); Y=(X*s).T*s; Y=Y.T
    Y=Y.reshape((4,)*(2*n)); inv=np.argsort([d for d,_ in src])
    return Y.transpose(tuple(inv)+tuple(n+i for i in inv)).reshape(4**n,4**n)
@lru_cache(None)
def op4(name): return load(name,DSITE,4)
@lru_cache(None)
def op6(name): return load(name,DSITE,6)
@lru_cache(None)
def frameV():
    U=coupled(DSITE,4); V=np.zeros((23,256))
    for J,first,n in ((0,0,6),(1,6,4),(2,18,1)):
        c=raw['V%d'%J].astype(float)*UNIT
        for a in range(n):
            for m in range(2*J+1): V[first+(2*J+1)*a+m]=c.reshape(n,-1)[a]@U[J][:,m]
    P=[sum(U[J][:,m].T@U[J][:,m] for J in Js for m in range(2*J+1)) for Js in ((0,),(1,),(2,3,4))]
    return V,P
CLS=np.concatenate([[min(j,2)]*(2*j+1) for j in PSPIN])
ROT=((1,0),(2,1),(3,0),(0,1))
def rotframe(F,k):
    for _ in range(k%4): F=tuple((F[s][0],F[s][1]^g) for s,g in ROT)
    return F
@lru_cache(None)
def turnmat(k):
    """W_k: plaquette states of the turned frame written in the states of the unturned one: <x|_unturned |y>_turned, 23x23, computed from V."""
    V,_=frameV(); F=rotframe(tuple((i,0) for i in range(4)),k)
    c=np.arange(256); y=np.zeros(256,int); s=np.ones(256)
    for q,(src,g) in enumerate(F):
        d=c//4**(3-src)%4; y+=d*4**(3-q); s*=np.where((d==0)&(g==1),-1,1)
    Vt=V[:,y]*s        # rows: turned states in the unturned dimer basis
    W=V@Vt.T
    assert np.abs(W@W.T-np.eye(23)).max()<1e-10
    return np.round(W,9)
@lru_cache(None)
def pairs(name):
    PP=load(name,PSITE,2); PQ=[load(f'{name}.PQ{c}',PSITE,1) for c in range(3)]
    q=raw[name+'.QQ'].astype(float)*UNIT; QQ=np.array([[q[0],q[1],q[2]],[q[1],q[3],q[4]],[q[2],q[4],q[5]]])
    if name=='MV':
        PQ=[sum(turnmat(k)@x@turnmat(k).T for k in range(4))/4 for x in PQ]; QP=PQ
    else: QP=[turnmat(2)@x@turnmat(2).T for x in PQ]
    return PP,PQ,QP,QQ
