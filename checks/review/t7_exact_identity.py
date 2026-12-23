"""Exact rational check of the lattice sum on finite periodic boxes, own canonical values instead of the ledger of check.py:
every (operator, frame) gets a random rational number that has exactly the symmetries of the operator class; H frames come from geometry (t2_lattice.bonds)."""
import sys; sys.dont_write_bytecode=True
sys.path.insert(0,'./review')
import random, json
from fractions import Fraction as Fr
from itertools import product
sys.path.insert(0,'./certify/certificate')
import check as K
from t2_bonds import bonds
def mv(F,g): return tuple((F[s][0],F[s][1]^f) for s,f in g)
R=((1,0),(2,1),(3,0),(0,1)); R2=mv(tuple((i,0) for i in range(4)),R); R2=tuple((R[s][0],R[s][1]^f) for s,f in R)
def pw(k):
    F=tuple((i,0) for i in range(4))
    for _ in range(k): F=mv(F,R)
    return F
def pr(k,l,sw):
    a=pw(k); b=tuple((i+4,f) for i,f in pw(l)); return b+a if sw else a+b
one=lambda n,*fl: tuple((i,int(i in fl)) for i in range(n))
six=((2,0),(1,1),(0,0),(5,1),(4,0),(3,1))
GEN={'PT':[one(1,0)],'ST':[one(2,1)],'TT':[one(2,0),one(2,1),((1,0),(0,0))],'WP':[R],'WC':[R],'WB':[pw(2)],'WV':[one(5,4)],'O6':[six],'W6':[six],
     'MH2D':[pr(2,2,True)],'MH3D':[pr(2,2,True)],'MV':[pr(0,0,True),pr(1,3,False)],'O4':[],'O4R':[]}
class Values:
    def __init__(s,seed): s.r=random.Random(seed); s.h={}; s.v={}
    def raw(s,op,F):
        if (op,F) not in s.h: s.h[op,F]=Fr(s.r.randrange(-10**6,10**6))
        return s.h[op,F]
    def __call__(s,op,F):
        if (op,F) in s.v: return s.v[op,F]
        if op in('O4','O4R'):
            t=[F]
            for _ in range(3): t.append(mv(t[-1],R))
            assert mv(t[-1],R)==F
            x=s.raw(op,F)-sum(s.raw(op,f) for f in t)/4; s.v[op,F]=x; return x
        orb={F}; todo=[F]
        while todo:
            f=todo.pop()
            for g in GEN[op]:
                y=mv(f,g)
                if y not in orb: orb.add(y); todo.append(y)
        x=sum(s.raw(op,f) for f in sorted(orb))/len(orb)
        for f in orb: s.v[op,f]=x
        return x
def total(L,seed,change=None):
    val=Values(seed); sites,J1,J2=bonds(L); tot={}
    wrap=lambda p:tuple(x%l for x,l in zip(p,L))
    for name in K.CLUSTERS['3D']:
        terms=K.cluster_terms(name,'3D')
        if change and change[0]==name: terms[change[1]]=change[2](terms[change[1]])
        for p in sites:
            for s in range(K.ORIENTATIONS[name]):
                loc=[(wrap(q),f) for q,f in K.placement(name,p,s)]
                for w,sc,op,F in terms:
                    tot[sc]=tot.get(sc,0)+K.WEIGHT[name]*w*val(op,tuple((loc[d][0],loc[d][1]^f) for d,f in F))
    for p in sites: tot['1']-=val('PT',((p,0),))
    # J': the bond (p,s)-(q,t) for both t is S_{p,s}.T_q; group by the dimer that contributes one spin
    from collections import Counter
    c=Counter(); 
    for p,s,q,t in J1: c[(p,s,q)]+=1; c[(q,t,p)]+=1
    near=[k for k,v in c.items() if v==2]; assert 2*len(near)==len(J1), (len(near),len(J1))
    for p,s,q in near: tot['g']-=val('ST',((p,s),(q,0)))
    v=Counter((p,q) for p,s,q,t in J2); assert set(v.values())=={4}
    for p,q in v: tot['h']-=val('TT',((p,0),(q,0)))
    return tot
if __name__=='__main__':
    for L in ((4,4,4),(6,4,4),(4,6,4),(4,4,6),(6,6,4)): print(L,{k:str(v) for k,v in total(L,1).items()},flush=True)
    # every single-term change must be noticed, by this test and by check_lattice_sum
    orig=K.cluster_terms; miss=[]; n=0
    for name in K.CLUSTERS['3D']:
        for i in range(len(orig(name,'3D'))):
            for lab,ch in (('sign',lambda t:(-t[0],)+t[1:]),('drop',lambda t:(Fr(0),)+t[1:]),('1/1000',lambda t:(t[0]*Fr(1001,1000),)+t[1:])):
                def alt(nm,model):
                    T=orig(nm,model)
                    if nm==name: T[i]=ch(T[i])
                    return T
                K.cluster_terms=alt; n+=1
                try: K.check_lattice_sum('3D'); miss.append((name,i,lab))
                except SystemExit: pass
    K.cluster_terms=orig; print('single-term changes',n,'not rejected by check_lattice_sum:',miss)
