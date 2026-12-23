import numpy as np, warnings
from collections import Counter
warnings.filterwarnings("ignore")
D="./"
V=np.fromfile(D+"rdm23_basis.bin").reshape(23,256); pc=np.array([bin(s).count("1") for s in range(256)])
sz=np.array([pc[np.argmax(abs(v))]-4 for v in V]); d=23
S4=sz[:,None,None,None]+sz[None,:,None,None]+sz[None,None,:,None]+sz[None,None,None,:]
idx=np.nonzero(S4.ravel()==0)[0]
Sp=np.zeros((256,256))
for s in range(256):
    for b in range(8):
        if not (s>>b)&1: Sp[s|(1<<b),s]+=1
sm=V@Sp.T@V.T                       # lowering operator in the 23-state basis
Sm=np.kron(sm,np.eye(d))+np.kron(np.eye(d),sm); szp=(sz[:,None]+sz[None,:]).ravel()
mult={}                              # mult[S]: array (S..-S, n, 529)
for S in range(4,-1,-1):
    I=np.nonzero(szp==S)[0]; A=Sm.T[:,I]           # raising operator restricted to Sz=S
    u,s,vt=np.linalg.svd(A,full_matrices=True); r=(s>1e-9).sum(); hw=np.zeros((len(I)-r,d*d)); hw[:,I]=vt[r:]
    lev=[hw]
    for M in range(S,-S,-1): lev.append((lev[-1]@Sm.T)/np.sqrt(S*(S+1)-M*(M-1)))
    mult[S]=np.array(lev)
print("pair multiplets",{S:m.shape[1] for S,m in mult.items()},"dim",sum(m.shape[0]*m.shape[1] for m in mult.values()))
def dims(content,n):
    c=Counter({0:1})
    site=Counter()
    for S,m in content.items():
        for M in range(-S,S+1): site[M]+=m
    for _ in range(n):
        x=Counter()
        for a,p in c.items():
            for b,q in site.items(): x[a+b]+=p*q
        c=x
    return c[0],max(c[k]-c.get(k+1,0) for k in range(max(c)+1))
sub5=[0,1,6,7,8]; sub6=[0,1,2,6,7,8]
def pp(sub):
    P=np.zeros((d,d)); P[sub,sub]=1; return np.kron(P,P)
for nm,k,npair in (("L3_2D",5,3),("L3_3D",10,4)):
    vs=np.fromfile(D+"audit_proof/vec46_%d.bin"%k).reshape(-1,idx.size)
    for pn,perm in (("(0,1)",(0,1,2,3)),("(0,2)",(0,2,1,3))):
        Ms=[]
        for v in vs:
            T=np.zeros(d**4); T[idx]=v; Ms.append(T.reshape(d,d,d,d).transpose(perm).reshape(d*d,d*d))
        rho=sum(M@M.T+M.T@M for M in Ms)/(2*len(Ms)); cand=[]
        for S,m in mult.items():
            r=sum(m[a]@rho@m[a].T for a in range(2*S+1)); w,U=np.linalg.eigh(r)
            for j in range(len(w)): cand.append((w[j]/(2*S+1),w[j],S,U[:,j]))
        cand.sort(key=lambda t:-t[0])
        for target in (25,36,60,80):
            cont=Counter(); P=np.zeros((d*d,d*d)); n=0; cap=0
            for _,w,S,u in cand:
                if n+2*S+1>target: continue
                n+=2*S+1; cont[S]+=1; cap+=w
                for a in range(2*S+1): b=u@mult[S][a]; P+=np.outer(b,b)
            four=[np.linalg.norm(P@M@P)**2 for M in Ms]
            print(nm,"pairs",pn,"pair-adapted n=%d"%n,dict(cont),"pair capture %.3f"%cap,"four-plaquette capture",np.round(four,3),"| %d pairs: Sz=0 dim, largest fixed-spin block ="%npair,dims(cont,npair))
        for sn,sub in (("sub5^2",sub5),("sub6^2",sub6)):
            P=pp(sub); print(nm,"pairs",pn,"product",sn,"pair capture %.3f"%np.trace(P@rho),"four-plaquette capture",np.round([np.linalg.norm(P@M@P)**2 for M in Ms],3))
