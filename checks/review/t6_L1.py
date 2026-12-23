"""L1: (a) all eleven dimers, S^z = M sectors without any reduction; (b) nine dimers and an outer spin Se, own highest-weight basis."""
from blocks import *
RECT=[(0,1,2,3,4,7),(0,1,4,5,6,8),(0,1,2,3,6,8),(0,3,4,5,6,7)]
def L1(M,outer):
    """outer: 'full' (dimers 9, 10) or (n, Se)"""
    full=outer=='full'
    s=Sys([[0,1]]*9+([[0,1]]*2 if full else ([[outer[1]]] if outer[1] else [])),M); hosts={}
    if not full:
        n,Se=outer
        if Se: j=Se; m=np.diag(np.arange(-j,j+1.)); u=upmat(j)
    for c,o,F in TERMS['L1']:
        out=[d for d,_ in F if d>8]
        if full or not out:
            D=sorted(d for d,_ in F); h=next((r for r in RECT if set(D)<=set(r)),None) if not out else tuple(D)
            X=embed(matrix(o),F,h)*c
        elif out[0]==10: continue      # the sum over both outer dimers is n (P_T terms) or S_e (T terms)
        elif o=='WV': h=next(r for r in RECT if set(d for d,_ in F[:4])<=set(r)); X=n*c*embed(op4('WV'),F[:4],h)
        elif o=='PT': h=(0,1,2,3,4,7); X=n*c*np.eye(4096)
        else:
            if not Se: continue
            h=(F[0][0],9); X=c*(np.kron(T[0],m)+.5*(np.kron(T[1],u.T)+np.kron(T[1].T,u)))
        hosts[h]=hosts.get(h,0)+X
    for h,X in hosts.items(): s.add(X,h)
    return s
def refl(s,outer):
    maps=[]
    for g in CL['L1']['reflections']:
        g=[tuple(x) for x in g]
        def f(dig,g=g):
            nd=[None]*len(dig); sg=1.
            for p in range(9): nd[g[p][0]]=dig[p]; sg=sg*np.where((dig[p]==0)&(g[p][1]==1),-1,1)
            for p in range(9,len(dig)): nd[p]=dig[p]
            return nd,sg
        maps.append(f)
    return reflection_group(s,maps)
if __name__=='__main__':
    for a in sys.argv[1:]:
        t=time.time()
        if a.startswith('full'):
            M=int(a.split(':')[1]); s=L1(M,'full'); print('L1 full, S^z =',M,'dim',s.n,flush=True)
            A=s.apply(np.eye(s.n)); print('   asymmetry',np.abs(A-A.T).max(),'lowest',lowest(A,4),round(time.time()-t,1),'s',flush=True); continue
        n,Se,J,c1,c2=map(int,a.split(',')); s=L1(J,(n,Se)); g=refl(s,Se); chi=(c1,c2)
        v=np.random.default_rng(1).standard_normal((s.n,1)); Hv=s.apply(v)
        def ap(p,sg,v): w=np.empty_like(v); w[p]=sg[:,None]*v; return w
        print('commutator with reflections',[np.abs(s.apply(ap(p,sg,v))-ap(p,sg,Hv)).max() for p,sg in g],'|Hv|',np.abs(Hv).max())
        G=[(np.arange(s.n),np.ones(s.n))]; X=[1]
        for (p,sg),c in zip(g,chi):
            G+=[(p[p0],sg0*sg[p0]) for p0,sg0 in G]; X+=[x_*c for x_ in X]
        B=s.basis(J,G,X); print('   basis',B.shape,'orthonormality',abs(B.T@B-sparse.identity(B.shape[1])).max(),round(time.time()-t,1),'s',flush=True)
        A=s.block(B); print('L1 n,Se,J,chi =',a,'dim',len(A),'lowest',lowest(A,3),round(time.time()-t,1),'s',flush=True)
