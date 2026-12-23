"""All 255 labels of the L3 clusters with at least one plaquette outside the retained space: lowest eigenvalue over the S^z=0 states (contains every spin)."""
from t4_L3 import *
for name in ('L3_3D','L3_2D'):
    res=[]; cnt=0; out=[8,72,153]
    for label in product((None,0,1,2),repeat=4):
        n=sum(x is None for x in label)
        if n==4: continue
        cop=int(np.prod([out[x] for x in label if x is not None])); cnt+=cop*23**n
        if n==0: _,c=L3(name,0,label); res.append((c,label)); continue
        s,c=L3(name,0,label); A=s.apply(np.eye(s.n)); res.append((lowest(A,1)[0]+c,label))
    res.sort(key=lambda r:r[0]); print(name,len(res),'labels, states',cnt,'= 4^16-23^4:',cnt==4**16-23**4,'lowest:',res[:6],flush=True)
