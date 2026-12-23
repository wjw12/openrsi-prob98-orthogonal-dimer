import numpy as np
D="./"
def load(p,hdr): 
    x=np.fromfile(D+p); return x[:hdr-1],x[hdr:]
h44,x44=load("phase44_3d_best.bin",4);h45,x45=load("phase45_3d_exact_best.bin",4);h46,x46=load("phase46_3d_wv_best.bin",4)
print("44",h44,x44.size,"45",h45,x45.size,"46",h46,x46.size)
n=x45.size
def rep(a,b,fa,fb,nm):
    m=min(a.size,b.size); d=np.linalg.norm(b[:m]-a[:m]); d=np.hypot(d,np.linalg.norm(b[m:]))
    print(nm,"distance %.4f  gain %.3e  gain/distance %.3e  -> distance still needed at that slope to reach 0: %.2f ; |theta|=%.3f"%(d,fb-fa,(fb-fa)/d,-fb/((fb-fa)/d),np.linalg.norm(b)))
rep(x44,x45,h44[2],h45[2],"44->45")
y=x45.copy(); ev=.5*(x45[:65536]+x45[65536:131072]); y[:65536]=ev; y[65536:131072]=ev
rep(y,x46,h45[2],h46[2],"45(sym)->46")
t=np.fromfile(D+"test2d_6551_best.bin"); p43=np.fromfile(D+"phase43_2d_6551_best.bin"); p48=np.fromfile(D+"phase48_2d_u2_best.bin")
print(t[:4],t.size,p43[:2],p43.size,p48[:2],p48.size)
p43=p43[3:];p48=p48[3:]
off46=dict(O4ev=0,O4od=65536,WP=131072,WB=196608,O4R=262144)
for nm,o in off46.items(): print(nm,"|p43-p48|=%.4f |p43|=%.4f"%(np.linalg.norm(p43[o:o+65536]-p48[o:o+65536]),np.linalg.norm(p43[o:o+65536])))
c=327680+23**4+3*529+6+2*2704156
print("common-part distance p43-p48 %.4f"%np.linalg.norm(p43[:c]-p48[:c]))
