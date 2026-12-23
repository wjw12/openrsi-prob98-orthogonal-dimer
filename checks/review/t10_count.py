"""Sector dimensions from traces of the reflections in my own operators' state space, compared with every dimension printed in the author's log."""
from t6_L1 import *
from t6_L1 import refl
import t4_L3 as Q
import re
def dims(make,group,ng,Smax):
    d={}
    tr={}
    for M in range(Smax+2):
        s=make(M)
        if s is None or s.n==0:
            for e in product((0,1),repeat=ng): tr[M,e]=0
            continue
        g=group(s)
        for e in product((0,1),repeat=ng):
            p=np.arange(s.n); sg=np.ones(s.n)
            for k,(q,t) in zip(e,g):
                if k: p,sg=q[p],sg*t[p]
            tr[M,e]=int(round(sg[p==np.arange(s.n)].sum()))
    for S in range(Smax+1):
        for chi in product((1,-1),repeat=ng):
            x=sum(np.prod([c for c,k in zip(chi,e) if k],initial=1)*(tr[S,e]-tr[S+1,e]) for e in product((0,1),repeat=ng)); assert x%2**ng==0; d[S,chi]=int(x)//2**ng
    return d
log=open('./certify/work/check_t0.985_final.log').read()
d9=dims(lambda M:Sys([[0,1]]*9,M) if M<=9 else None,lambda s:refl(s,0),2,9)
print('nine dimers: sum (2S+1) d =',sum((2*S+1)*v for (S,c),v in d9.items()),4**9)
ok=bad=0; tot=0; blocks=0
for (Se,n),cop in {(0,0):1,(1,1):2,(0,2):1,(1,2):1,(2,2):1}.items():
    for J in range(10+Se):
        for chi in product((1,-1),repeat=2):
            v=sum(d9.get((S,chi),0) for S in range(abs(J-Se),J+Se+1)); tot+=cop*(2*J+1)*v; blocks+=v>0
            m=re.search(re.escape(f'L1 Se={Se} n={n} J={J} {chi}: dimension ')+r'(\d+)',log)
            if m: ok+=int(m.group(1))==v; bad+=int(m.group(1))!=v
            else: assert v<1500
print('L1 blocks',blocks,'states',tot,4**11,'printed dimensions equal',ok,'different',bad)
for name,ng in (('L3_3D',2),('L3_2D',1)):
    d=dims(lambda M:Sys([PSPIN]*4,M) if M<=8 else None,lambda s:Q.group(s,name),ng,8); ok=bad=0
    for (S,chi),v in d.items():
        m=re.search(re.escape(f'{name} .... S={S} {chi}: dimension ')+r'(\d+)',log)
        if m: ok+=int(m.group(1))==v; bad+=int(m.group(1))!=v
        else: assert v<1500 or name=='', (name,S,chi,v)
    print(name,'retained states',sum((2*S+1)*v for (S,c),v in d.items()),23**4,'blocks',sum(v>0 for v in d.values()),'printed dimensions equal',ok,'different',bad)
