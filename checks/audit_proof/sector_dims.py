import itertools, math
from collections import Counter
def conv(a,b):
    c=Counter()
    for x,p in a.items():
        for y,q in b.items(): c[x+y]+=p*q
    return c
def power(m,n):
    r=Counter({0:1})
    for _ in range(n): r=conv(r,m)
    return r
def mult(szc): 
    J=max(szc); return [szc[S]-szc.get(S+1,0) for S in range(J+1)]
plaq=Counter(bin(s).count("1")-4 for s in range(256)); print("plaquette multiplets S=0..4",mult(plaq))
def site(mu): 
    c=Counter()
    for S,m in enumerate(mu):
        for M in range(-S,S+1): c[M]+=m
    return c
s23=site([6,4,1]); s6=site([3,1]); s5=site([2,1])
print("kept 23 / discarded by class: S0",14-6,"S1",84-12,"S>=2",256-14-84-5)
for nm,s,N in (("23^n",s23,4),("sub6^n",s6,6),("sub5^n",s5,8)):
    for n in range(N,0,-1):
        c=power(s,n); m=mult(c); print(nm,n,"Sz0 dim",c[0],"max SU2 block",max(m),"mults",m[:7])
d=Counter({1:1,-1:1,0:2})
nine=power(d,9)
for Se,nud in ((0,0),(1,1),(0,2),(1,2),(2,2)):
    c=conv(nine,Counter({M:1 for M in range(-Se,Se+1)})); m=mult(c); print("L1 (Se,nud)=",(Se,nud),"Sz0 dim",c[0],"max SU2 mult",max(m),"/4 ~",max(m)/4,"J mults",m)
c=power(d,8); print("8 dimers Sz0",c[0],"SU2",mult(c))
print("L1 full 11-dimer Sz0",power(d,11)[0], " sum over sectors with weights",sum(w*conv(nine,Counter({M:1 for M in range(-Se,Se+1)}))[0] for (Se,w) in ((0,1),(1,2),(0,1),(1,1),(2,1))))
# orbits
def grp(gens,n):
    G={tuple(range(n))}
    while True:
        N=G|{tuple(b[a[i]] for i in range(n)) for a in G for b in gens}
        if N==G: return G
        G=N
ix=lambda x,y,z:x+2*y+4*z
def mk(f): 
    p=[0]*8
    for z in(0,1):
        for y in (0,1):
            for x in (0,1): p[ix(x,y,z)]=ix(*f(x,y,z))
    return tuple(p)
G=grp([mk(lambda x,y,z:(1-x,y,z)),mk(lambda x,y,z:(x,1-y,z)),mk(lambda x,y,z:(1-y,x,z)),mk(lambda x,y,z:(x,y,1-z))],8)
cnt=Counter(); seen=set()
for lab in itertools.product(range(-1,3),repeat=8):
    if lab in seen: continue
    orb={tuple(lab[g[i]] for i in range(8)) for g in G}; seen|=orb; cnt[sum(l>=0 for l in lab)]+=1
print("cube group",len(G),"orbits by k",dict(sorted(cnt.items())),"k5..8",sum(cnt[k] for k in (5,6,7,8)),"total labelled sectors",4**8)
