import numpy as np, warnings
warnings.filterwarnings("ignore")
D="./"
V=np.fromfile(D+"rdm23_basis.bin").reshape(23,256); pc=np.array([bin(s).count("1") for s in range(256)])
sz=np.array([pc[np.argmax(abs(v))]-4 for v in V]); d=23
S=sz[:,None,None,None]+sz[None,:,None,None]+sz[None,None,:,None]+sz[None,None,None,:]
idx=np.nonzero(S.ravel()==0)[0]
sub={ "sub5^2":[0,1,6,7,8],"sub6^2":[0,1,2,6,7,8]}
rho={}
for nm,k in (("2D",5),("3D",10)):
    vs=np.fromfile(D+"audit_proof/vec46_%d.bin"%k).reshape(-1,idx.size)
    for pair,perm in (("horizontal pair",(0,1,2,3)),("other-direction pair",(0,2,1,3))):
        R=np.zeros((d*d,d*d))
        for v in vs:
            T=np.zeros(d**4); T[idx]=v; M=T.reshape(d,d,d,d).transpose(perm).reshape(d*d,d*d); R+=M@M.T/len(vs)
        rho[nm,pair]=R
        w=np.sort(np.linalg.eigvalsh(R))[::-1]
        ps={n:sum(R[a*d+b,a*d+b] for a in s for b in s) for n,s in sub.items()}
        print(nm,pair,"product truncation:",{n:round(p,3) for n,p in ps.items()},"best pair truncation 25/36/60/80/120:",[round(w[:m].sum(),3) for m in (25,36,60,80,120)])
