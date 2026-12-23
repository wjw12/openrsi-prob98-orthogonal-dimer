"""L3 clusters in the retained space of four plaquettes, own basis."""
from blocks import *
def L3(name,M,label=(None,)*4):
    act=[q for q in range(4) if label[q] is None]; s=Sys([PSPIN]*len(act),M); const=0.
    for c,o,F in TERMS[name]:
        E=[]
        for h in (0,4):
            q=F[h][0]//4; k=[k for k in range(4) if rotframe(tuple((4*q+i,0) for i in range(4)),k)==F[h:h+4]]; assert len(k)==1; E.append((q,k[0]))
        (u,k),(v,l)=E; PP,PQ,QP,QQ=pairs(o); a,b=turnmat(k),turnmat(l)
        if u in act and v in act:
            W=np.kron(a,b); s.add(c*W@PP@W.T,[act.index(u),act.index(v)])
        elif u in act: s.add(c*a@PQ[label[v]]@a.T,[act.index(u)])
        elif v in act: s.add(c*b@QP[label[u]]@b.T,[act.index(v)])
        else: const+=c*QQ[label[u],label[v]]
    return s,const
def group(s,name):
    maps=[]
    for g in CL[name]['reflections']:
        g=tuple(map(tuple,g)); to=[]; W=[]
        for p in range(4):
            q=g[4*p][0]//4; k=[k for k in range(4) if rotframe(tuple((4*q+i,0) for i in range(4)),k)==g[4*p:4*p+4]]; assert len(k)==1
            to.append(q); W.append(turnmat(k[0]))
        def f(dig,to=to,W=W):
            nd=[None]*4; sg=1.
            for p in range(4):
                # state x of plaquette p goes to the state x of the frame rot(q,k): |x>_turned = sum_z W[z,x] |z>
                w=W[p]; z=np.abs(w).argmax(0); nd[to[p]]=z[dig[p]]; sg=sg*np.sign(w[z,np.arange(23)])[dig[p]]
            return nd,sg
        maps.append(f)
    return reflection_group(s,maps)
if __name__=='__main__':
    # turned plaquette operators against turned frames of dimers
    V,_=frameV(); x=np.random.default_rng(0).standard_normal((23,23)); x=x+x.T
    E4=tuple((i,0) for i in range(4))
    print('turn convention',[np.abs(frame_op(V.T@x@V,rotframe(E4,k),4)-V.T@turnmat(k)@x@turnmat(k).T@V).max() for k in range(4)])
    for a in sys.argv[1:]:
        name,S,chi=a.split(':'); S=int(S); chi=[int(c) for c in chi.split(',')]
        t=time.time(); s,_=L3(name,S); g=group(s,name); rng=np.random.default_rng(1); v=rng.standard_normal((s.n,1)); Hv=s.apply(v)
        def ap(p,sg,v): w=np.empty_like(v); w[p]=sg[:,None]*v; return w
        print(name,'S',S,'commutator with reflections',[np.abs(s.apply(ap(p,sg,v))-ap(p,sg,Hv)).max() for p,sg in g],flush=True)
        G=[(np.arange(s.n),np.ones(s.n))]; X=[1]
        for (p,sg),c in zip(g,chi): 
            G+=[(p[p0],sg0*sg[p0]) for p0,sg0 in G]; X+=[x_*c for x_ in X]
        try: B=s.basis(S,G,X)
        except ValueError as e: print('   empty sector',name,S,chi,e); continue
        print('   basis',B.shape,'orthonormality',abs(B.T@B-sparse.identity(B.shape[1])).max(),round(time.time()-t,1),'s',flush=True)
        A=s.block(B); print('  ',name,'S',S,chi,'dim',len(A),'lowest',lowest(A,3),round(time.time()-t,1),'s',flush=True)
