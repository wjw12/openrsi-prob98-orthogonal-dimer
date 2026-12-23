import numpy as np
from itertools import product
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
