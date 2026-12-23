"""H from spin positions in space, compared with the sum of the cluster operators on periodic boxes through <a|.|b> for random product states.
check.py is imported only for the tables cluster_terms, placement, WEIGHT, ORIENTATIONS (the claim); operators, frames and H are own code."""
import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'./review'); sys.dont_write_bytecode=True
from own import *
sys.path.insert(0,CERT); import check as K
from itertools import product
V,Pi=frameV()
FL=[np.ones(4),np.array([-1.,1,1,1])]
def bonds(L):
    """spin-spin bonds from geometry: spins at centre +- d along the dimer axis; J' = nearest inter-dimer distance in a layer, J'' = nearest distance to the adjacent layers"""
    d=.2; sites=list(product(*map(range,L))); out=[]; ax=lambda p:(p[0]+p[1]+p[2])%2
    def pos(p,s): v=np.array(p,float); v[ax(p)]+= d if s else -d; return v
    def dist(u,v): w=u-v; w-=np.array(L)*np.round(w/np.array(L)); return w
    layer=[]; vert=[]
    for p in sites:
        for q in sites:
            if q<=p: continue
            for s in (0,1):
                for t in (0,1):
                    w=dist(pos(p,s),pos(q,t)); 
                    if abs(w[2])<1e-9: layer.append((np.hypot(w[0],w[1]),p,s,q,t))
                    elif abs(abs(w[2])-1)<1e-9: vert.append((np.hypot(w[0],w[1]),p,s,q,t))
    m=min(x[0] for x in layer); mv=min(x[0] for x in vert)
    A=[x[1:] for x in layer if x[0]<m+1e-9]; B=[x[1:] for x in vert if x[0]<mv+1e-9]
    return sites,A,B
def flipM(X,n,fl): s=flipvec(n,fl); return (X*s).T*s
def kron(vs):
    o=np.ones(1)
    for v in vs: o=np.multiply.outer(o,v).ravel()
    return o
def test(L,seed=0,alter=None):
    sites,J1,J2=bonds(L); N=len(sites); rng=np.random.default_rng(seed)
    a={p:rng.standard_normal(4) for p in sites}; b={}
    for p in sites: b[p]=rng.standard_normal(4); b[p]/=a[p]@b[p]
    assert len(J1)==4*N and len(J2)==4*N, (len(J1),len(J2),N)
    Sv=lambda s:(S0,S1)[s]
    ev=lambda p,X:a[p]@X@b[p]
    def ss(p,s,q,t):
        A,B=Sv(s),Sv(t); return ev(p,A[0])*ev(q,B[0])+.5*(ev(p,A[1])*ev(q,B[1].T)+ev(p,A[1].T)*ev(q,B[1]))
    parts=[sum(ev(p,PT) for p in sites), float(G)*sum(ss(*x) for x in J1), float(HH)*sum(ss(*x) for x in J2)]
    H=sum(parts)
    def value(op,F):
        A=[a[p]*FL[f] for p,f in F]; B=[b[p]*FL[f] for p,f in F]
        if op=='PT': return A[0]@PT@B[0]
        if op in('ST','TT'): return kron(A)@{'ST':ST,'TT':TT}[op]@kron(B)
        if op=='WV': return kron(A[:4])@op4('WV')@kron(B[:4])*(A[4]@PT@B[4])
        if op in ('O6','W6'): return kron(A)@op6(op)@kron(B)
        if op in pairnames:
            PP,PQ,QP,QQ=pairs(op); A1,A2,B1,B2=kron(A[:4]),kron(A[4:]),kron(B[:4]),kron(B[4:])
            x1,x2,y1,y2=V@A1,V@A2,V@B1,V@B2
            q1=[A1@Pi[k]@B1-(x1*(CLS==k))@y1 for k in range(3)]; q2=[A2@Pi[k]@B2-(x2*(CLS==k))@y2 for k in range(3)]
            return np.kron(x1,x2)@PP@np.kron(y1,y2)+sum(x1@PQ[k]@y1*q2[k]+q1[k]*(x2@QP[k]@y2) for k in range(3))+sum(QQ[j,k]*q1[j]*q2[k] for j in range(3) for k in range(3))
        return kron(A)@op4(op)@kron(B)
    pairnames=('MH2D','MH3D','MV'); tot=0; size=0; count={}
    wrap=lambda p:tuple(x%l for x,l in zip(p,L))
    for name in K.CLUSTERS['3D']:
        terms=K.cluster_terms(name,'3D')
        for p in sites:
            for s in range(K.ORIENTATIONS[name]):
                loc=[(wrap(q),f) for q,f in K.placement(name,p,s)]
                assert len(set(q for q,_ in loc))==len(loc),(L,name,'dimer twice')
                count[name]=count.get(name,0)+1
                for w,sc,op,F in terms:
                    v=float(K.WEIGHT[name])*float(w)*SC[sc]*value(op,[(loc[d][0],loc[d][1]^f) for d,f in F])
                    if alter and (name,op)==alter: v=-v
                    tot+=v; size+=abs(v)
    print(L,'H',H,'parts',np.round(parts,6),'clusters',tot,'difference',tot-H,'sum of |terms|',round(size,2),'clusters per dimer',{k:v/N for k,v in count.items()},flush=True)
for L in ((4,4,4),(6,4,4),(6,6,4)): test(L)
test((4,4,4),1); test((4,4,4),0,('L1','WB')); test((4,4,4),0,('L3_3D','MV'))
for L in ((2,4,4),(4,4,2)):
    try: test(L)
    except AssertionError as e: print(L,'not valid:',e)
