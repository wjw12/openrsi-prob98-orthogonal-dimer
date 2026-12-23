import numpy as np, itertools, warnings
warnings.filterwarnings("ignore")
D="./"
V=np.fromfile(D+"rdm23_basis.bin").reshape(23,256); pc=np.array([bin(s).count("1") for s in range(256)])
sz=np.array([pc[np.argmax(abs(v))]-4 for v in V]); d=23
S=sz[:,None,None,None]+sz[None,:,None,None]+sz[None,None,:,None]+sz[None,None,None,:]
idx=np.nonzero(S.ravel()==0)[0]; print("dim",idx.size)
sub6=[0,1,2,6,7,8]; sub5=[0,1,6,7,8]; sub12=None
for nm,k in (("L3_2D k=0",5),("L3_3D k=0",10)):
    vs=np.fromfile(D+"audit_proof/vec46_%d.bin"%k).reshape(-1,idx.size)
    ev=[]
    for r,v in enumerate(vs):
        T=np.zeros(d**4); T[idx]=v; T=T.reshape(d,d,d,d)
        w=[ (T**2).sum(axis=tuple(a for a in range(4) if a!=p)) for p in range(4)]
        occ=np.mean(w,axis=0)
        def prod(sub): return (T[np.ix_(sub,sub,sub,sub)]**2).sum()
        M=T.reshape(d*d,d*d); lam=np.linalg.svd(M,compute_uv=False)**2
        M2=T.transpose(0,2,1,3).reshape(d*d,d*d); lam2=np.linalg.svd(M2,compute_uv=False)**2
        p6=(T[np.ix_(sub6,sub6,range(d),range(d))]**2).sum(); p6b=(T[np.ix_(sub6,range(d),sub6,range(d))]**2).sum()
        p5=(T[np.ix_(sub5,sub5,range(d),range(d))]**2).sum(); p5b=(T[np.ix_(sub5,range(d),sub5,range(d))]**2).sum()
        print("%s vec%d: one-plaq weight dimer %.3f sub5 %.3f sub6 %.3f | 4-plaq product weight sub5^4 %.3f sub6^4 %.3f"%(nm,r,occ[0],occ[sub5].sum(),occ[sub6].sum(),prod(sub5),prod(sub6)))
        print("      pair(01): sub5^2 %.3f sub6^2 %.3f best25 %.3f best36 %.3f best80 %.3f | pair(02): sub5^2 %.3f sub6^2 %.3f best25 %.3f best36 %.3f best80 %.3f"%(p5,p6,lam[:25].sum(),lam[:36].sum(),lam[:80].sum(),p5b,p6b,lam2[:25].sum(),lam2[:36].sum(),lam2[:80].sum()))
