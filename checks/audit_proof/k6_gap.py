import numpy as np, itertools, re
D="./"
EU=[0,1,3,4,0,1,2];EV=[1,2,4,5,3,4,5]
def qq(a,b):
    a,b=min(a,b),max(a,b); return b if a==0 else (2+b if a==1 else 5)
def test(name,QQ):
    allv={};kept={}
    for q in itertools.product(range(3),repeat=6):
        v=sum(QQ[qq(q[u],q[w])] for u,w in zip(EU,EV))/7
        allv[q]=v
        if q[0]<=q[1]<=q[2] and q[3]<=q[4]<=q[5]: kept[q]=v
    qa=min(allv,key=allv.get);qk=min(kept,key=kept.get)
    print(name,"QQ[00,01,02,11,12,22]=",np.round(QQ,6),"\n   checked combos %d of 729: min %.6e at %s; true min over all 729: %.6e at %s"%(len(kept),kept[qk],qk,allv[qa],qa))
def load(p):
    f=open(D+p,"rb"); h=np.frombuffer(f.read(24)); n=int(np.frombuffer(f.read(8),np.uint64)[0]); x=np.fromfile(f); assert x.size==n; return h,x
import sys
op12=sum(__import__("math").comb(12,p)**2 for p in range(13)); d=23; m2=d**4+3*d*d+6; u6=6**4+3*36+6; W4=71398; u5=625+75+6
h,x=load("phase49_3d_best.bin"); off=393216+3*m2+2*op12; off+=2+65536+2; U=off+W4; QQ=2.0*x[U+1296+108:U+u6]; print(h); test("phase49 it1",QQ)
x=np.fromfile(D+"phase48_2d_u2_best.bin"); print("header",x[:2]); x=x[-6:]; test("phase48 best",2.0*x)
r=np.array([0.0040,0.0002,0.0003,0.0040,0.0002,0.0040]); test("example with favourable diagonal",r)
