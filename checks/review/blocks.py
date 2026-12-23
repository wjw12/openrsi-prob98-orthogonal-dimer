"""Own block construction (no import of check.py): highest-weight vectors as null space of S^+, computed per pattern of multiplets by eigh.
clusters.json is the table of terms, whose sum was compared with H in t2_lattice.py."""
import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'./review'); sys.dont_write_bytecode=True
from own import *
from itertools import product
from scipy import sparse
import scipy.linalg as sl, time
CL=json.load(open('./review/clusters.json'))
TERMS={k:[(float(Fr(w))*SC[s],o,tuple(map(tuple,F))) for w,s,o,F in v['terms']] for k,v in CL.items()}
def upmat(j):
    m=np.arange(-j,j+1); X=np.zeros((2*j+1,)*2)
    for i in range(2*j): X[i+1,i]=sqrt(j*(j+1)-m[i]*(m[i]+1))
    return X
def msum(js):
    t=np.zeros(1,int)
    for j in js: t=np.add.outer(t,np.arange(-j,j+1)).ravel()
    return t
@lru_cache(None)
def lowered(js,L):
    """{m: (states, vectors |L m i>)} from the null-space vectors by applying S^-"""
    m=msum(js); D=[2*j+1 for j in js]; a,N=kernel(js,L); out={L:(a,N)}
    for M in range(L-1,-L-1,-1):
        a0,N0=out[M+1]; a=np.flatnonzero(m==M); pos=np.full(len(m),-1); pos[a]=np.arange(len(a)); X=np.zeros((len(a),N0.shape[1])); st=1
        for k in range(len(js)-1,-1,-1):
            d=a0//st%D[k]; j=js[k]; mm=d-j; q=np.flatnonzero(mm>-j); X[pos[a0[q]-st]]+=np.sqrt(j*(j+1)-mm[q]*(mm[q]-1))[:,None]*N0[q]; st*=D[k]
        out[M]=(a,X/sqrt(L*(L+1)-M*(M+1)))
    return out
def kernel_outer(js,S):
    j=js[-1]; h=js[:-1]; tot=msum(js); a=np.flatnonzero(tot==S); pos=np.full(len(tot),-1); pos[a]=np.arange(len(a)); C=[]
    for L in range(abs(S-j),min(S+j,sum(h))+1):
        if S<abs(L-j): continue
        if kernel(h,L)[1].shape[1]==0: continue
        X=np.zeros((len(a),kernel(h,L)[1].shape[1])); lw=lowered(h,L)
        for m2 in range(-j,j+1):
            m=S-m2
            if abs(m)<=L: X[pos[lw[m][0]*(2*j+1)+m2+j]]+=cgc(L,m,j,m2,S,S)*lw[m][1]
        C.append(X)
    N=np.concatenate(C,1) if C else np.zeros((len(a),0)); assert N.shape[1]==max(0,(tot==S).sum()-(tot==S+1).sum()); return a,N
@lru_cache(None)
def kernel(js,S):
    if len(js)>1 and (js[-1]==2 or len(js)>9) and max(js[:-1])==1: return kernel_outer(js,S)
    """(states, orthonormal basis of the null space of S^+ at S^z=S) for spins js."""
    m=msum(js); a=np.flatnonzero(m==S); b=np.flatnonzero(m==S+1); D=[2*j+1 for j in js]
    if len(a)<=len(b): return a,np.zeros((len(a),0))
    pos=np.full(len(m),-1); pos[b]=np.arange(len(b)); R=np.zeros((len(b),len(a))); st=1
    for k in range(len(js)-1,-1,-1):
        d=a//st%D[k]; j=js[k]; mm=d-j; q=np.flatnonzero(mm<j)
        R[pos[a[q]+st],q]+=np.sqrt(j*(j+1)-mm[q]*(mm[q]+1)); st*=D[k]
    w,E=np.linalg.eigh(R.T@R); n=len(a)-len(b)
    assert abs(w[:n]).max()<1e-9 and (len(w)==n or w[n]>1)
    return a,E[:,:n]
class Sys:
    def __init__(s,sites,M):
        s.sites=sites; s.d=[sum(2*j+1 for j in x) for x in sites]; s.M=M
        s.lm=[np.concatenate([np.arange(-j,j+1) for j in x]) for x in sites]
        t=np.zeros(1,int)
        for x in s.lm: t=np.add.outer(t,x).ravel()
        s.st=np.flatnonzero(t==M); s.ix=np.full(len(t),-1); s.ix[s.st]=np.arange(len(s.st)); s.n=len(s.st)
        s.str=[int(np.prod(s.d[i+1:])) for i in range(len(sites))]
        s.dig=[s.st//s.str[i]%s.d[i] for i in range(len(sites))]
        s.ops=[]
    def add(s,X,pos):
        """X: dense matrix on the sites pos (kron order pos[0] most significant)."""
        l=np.zeros(s.n,int); lm=np.zeros(1,int); rest=s.st.copy()
        for p in pos: l=l*s.d[p]+s.dig[p]; lm=np.add.outer(lm,s.lm[p]).ravel(); rest=rest-s.dig[p]*s.str[p]
        chk=0
        for mu in np.unique(lm):
            loc=np.flatnonzero(lm==mu); k=np.flatnonzero(lm[l]==mu)
            if not len(k): continue
            m=X[np.ix_(loc,loc)]
            if not m.any(): continue
            o=np.lexsort((rest[k],l[k])); g=k[o].reshape(len(loc),-1)
            assert (l[g]==loc[:,None]).all() and (rest[g]==rest[g[0]]).all()
            s.ops.append((m,g))
        off=X.copy(); 
        for mu in np.unique(lm): loc=np.flatnonzero(lm==mu); off[np.ix_(loc,loc)]=0
        assert np.abs(off).max()<1e-12
    def apply(s,X):
        Y=np.zeros_like(X)
        for m,g in s.ops: Y[g.ravel()]+=(m@X[g].reshape(len(g),-1)).reshape(g.size,-1)
        return Y
    def basis(s,S,group=None,chi=None):
        """group: list of (perm of states, sign) with characters chi; returns sparse orthonormal basis of the spin-S highest-weight vectors"""
        assert s.M==S
        off=[np.cumsum([0]+[2*j+1 for j in x]) for x in s.sites]; R,C,Vv=[],[],[]; nc=0; seen=set(); 
        typ=[np.repeat(np.arange(len(x)),[2*j+1 for j in x]) for x in s.sites]
        code=np.zeros(s.n,int)
        for i,x in enumerate(s.sites): code=code*len(x)+typ[i][s.dig[i]]
        for t in product(*[range(len(x)) for x in s.sites]):
            js=[s.sites[i][a] for i,a in enumerate(t)]; act=[i for i,j in enumerate(js) if j]
            if sum(js)<S: continue
            c=0
            for i,x in enumerate(s.sites): c=c*len(x)+t[i]
            if c in seen: continue
            a,N=kernel(tuple(js[i] for i in act),S)
            if group is None and not N.shape[1]: continue
            base=sum(int(off[i][t[i]])*s.str[i] for i in range(len(t))); idx=np.full(len(a),base); q=a.copy()
            for i in reversed(act): dd=2*js[i]+1; idx+=q%dd*s.str[i]; q//=dd
            idx=s.ix[idx]
            if group is None: r,B=idx,N
            else:
                for p,_ in group: seen.add(int(code[p[idx[0]]]))
                if not N.shape[1]: continue
                r=np.unique(np.concatenate([p[idx] for p,_ in group])); B=np.zeros((len(r),N.shape[1]))
                for (p,sg),ch in zip(group,chi): B[np.searchsorted(r,p[idx])]+=ch*sg[idx][:,None]*N/len(group)
                w,E=np.linalg.eigh(B.T@B); k=w>1e-6; assert (abs(w[~k])<1e-12).all(); B=(B@E[:,k])/np.sqrt(w[k])
                if not B.shape[1]: continue
            R.append(np.repeat(r,B.shape[1])); C.append(np.tile(nc+np.arange(B.shape[1]),len(r))); Vv.append(B.ravel()); nc+=B.shape[1]
        return sparse.csc_matrix((np.concatenate(Vv),(np.concatenate(R),np.concatenate(C))),(s.n,nc))
    def block(s,B,extra=None,step=128):
        n=B.shape[1]; A=np.empty((n,n)); BT=B.T.tocsr()
        for c in range(0,n,step):
            X=B[:,c:c+step].toarray(); Y=s.apply(X)
            if extra: Y+=extra(X)
            A[:,c:c+step]=BT@Y
        print('      asymmetry of the block',np.abs(A-A.T).max(),flush=True)
        return (A+A.T)/2
def embed(X,F,host):
    """matrix on the sorted dimers of host for X on the frame F"""
    n=len(host); k=len(F); rest=[h for h in host if h not in [d for d,_ in F]]
    Y=X if not rest else np.kron(X,np.eye(4**len(rest)))
    return frame_op(Y,[(host.index(d),f) for d,f in F]+[(host.index(r_),0) for r_ in rest],n)
LOC={'PT':lambda:PT,'ST':lambda:ST,'TT':lambda:TT}
def matrix(op):
    if op=='WV': return np.kron(op4('WV'),PT)
    return LOC[op]() if op in LOC else (op6(op) if op in('O6','W6') else op4(op))
def lowest(A,k=3): return sl.eigh(A,eigvals_only=True,subset_by_index=[0,min(k,len(A))-1])
D8=[[0,1]]*8
def pair_apply(name):
    V,Pi=frameV(); L=[(c,o) for c,o,F in TERMS[name] if o in('MH2D','MH3D','MV')]
    PP=0; A=[0]*3; C=[0]*3; QQ=0
    for c,o in L:
        pp,pq,qp,qq=pairs(o); PP=PP+c*pp; QQ=QQ+c*qq
        for k in range(3): A[k]=A[k]+c*pq[k]; C[k]=C[k]+c*qp[k]
    Q=[Pi[k]-V.T@np.diag((CLS==k)*1.)@V for k in range(3)]
    A=[V.T@A[k]@V+sum(QQ[j,k]*Q[j] for j in range(3)) for k in range(3)]; C=[V.T@C[k]@V for k in range(3)]
    W=V
    def f(sy):
        def g(X):
            nc=X.shape[1]; Z=np.zeros((65536,nc)); Z[sy.st]=X; Z=Z.reshape(256,256,nc); Y=np.zeros_like(Z)
            for a,b in [(A[k],Q[k]) for k in range(3)]+[(Q[k],C[k]) for k in range(3)]:
                T1=np.tensordot(a,Z,(1,0)); Y+=np.matmul(b,T1)       # b acts on the second plaquette
            R_=np.matmul(W,np.tensordot(W,Z,(1,0))).reshape(529,nc); R_=(PP@R_).reshape(23,23,nc)
            Y+=np.tensordot(W.T,np.matmul(W.T,R_),(1,0))
            return Y.reshape(65536,nc)[sy.st]
        return g
    return f
def L2(name,M):
    s=Sys(D8,M)
    for c,o,F in TERMS[name]:
        if o in('MH2D','MH3D','MV'): assert F==tuple((i,0) for i in range(8)); continue
        s.add(c*embed(matrix(o),F,sorted(d for d,_ in F)),sorted(d for d,_ in F))
    return s,pair_apply(name)(s)
def reflection_group(s,maps):
    """maps: list of functions digits->(new digits list, sign); returns group elements"""
    g=[(np.arange(s.n),np.ones(s.n),1)]
    out=[]
    for f in maps:
        nd,sg=f(s.dig); y=sum(d*st for d,st in zip(nd,s.str)); out.append((s.ix[y],sg))
    return out
