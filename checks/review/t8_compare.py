"""Matrices of check.py against own operators: lowest eigenvalues, |A - B^T H_own B| against the claimed bounds, and the Cholesky residual without BLAS (einsum loops)."""
from blocks import *
sys.path.insert(0,CERT); import check as K
P=K.Parameters(CERT[:-1])
rows=[]
class Done(Exception): pass
def hook(want,own):
    seen=set()
    def block(s,cluster,name,copies,A,build,operator,basis):
        key=(cluster,name)
        if key in want:
            seen.add(key); w=sl.eigh(A,lower=True,eigvals_only=True,subset_by_index=[0,2]); print(key,'dim',len(A),'lowest of the check.py matrix',w,'claimed errors',build,operator,basis,flush=True)
            if own: own(key,A,build,operator,basis)
        if seen==set(want): raise Done
    return block
which=sys.argv[1]
if which=='L2_H':
    def own(key,A,build,operator,basis):
        S=int(key[1][2:]); ((B,beta),)=K.sector_bases((K.DIMER,)*8,S,[]).values(); s,ex=L2('L2_H',S); assert (s.st==B.sp.states).all()
        M=B.mat.tocsc(); D=np.empty_like(A)
        for c in range(0,B.n,256): X=M[:,c:c+256].toarray(); D[:,c:c+256]=M.T@(s.apply(X)+ex(X))
        L_=np.tril(A)-np.tril(D); 
        if S==0: L_[0,0]-=1
        d=np.sqrt(2*(L_**2).sum()-(np.diag(L_)**2).sum()); print('   |A - B^T H_own B|_F =',d,' claimed bound (assembly + operator)',build+operator)
        G=(M.T@M-sparse.identity(B.n)); up=K.raising((K.DIMER,)*8,S)@M; print('   gram',np.sqrt((G.data**2).sum()),'leak',np.sqrt((up.data**2).sum()),'beta',beta)
        if S==1:
            sh=P.shift['L2_H']; F=np.tril(A)+np.tril(A,-1).T; F[np.arange(len(F)),np.arange(len(F))]-=sh
            L,info=K.dpotrf(np.asfortranarray(F.copy()),lower=1,clean=1); t=time.time(); Lc=np.ascontiguousarray(L); R=np.zeros_like(F)
            for i in range(0,len(F),429):
                R[i:i+429]=F[i:i+429]-np.einsum('ik,jk->ij',Lc[i:i+429],Lc,optimize=False)
            low,res,rnd=K.lower_bound(np.asfortranarray(A.copy()),sh); print('   Cholesky residual without BLAS',np.linalg.norm(R),'check.py',res,'+',rnd,round(time.time()-t,1),'s')
    K.Report.block=hook([('L2_H',f'S={S}') for S in (0,1,3,4)],own); 
    try: K.run_L2('L2_H',P,K.Report(P))
    except Done: pass
if which=='L2_V':
    K.Report.block=hook([('L2_V',f'S={S}') for S in (0,1,2)],None)
    try: K.run_L2('L2_V',P,K.Report(P))
    except Done: pass
if which=='L1':
    K.Report.block=hook([('L1',n+' (1, 1)') for n in ('Se=0 n=0 J=1','Se=0 n=0 J=2','Se=1 n=1 J=0','Se=1 n=2 J=0','Se=0 n=2 J=1','Se=2 n=2 J=0','Se=2 n=2 J=6')],None)
    try: K.run_L1('L1',P,K.Report(P))
    except Done: pass
