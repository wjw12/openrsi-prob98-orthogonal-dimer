"""Accelerate products of the shapes used by check.py against integer arithmetic (no BLAS), and graded matrices against the componentwise bound."""
import numpy as np, warnings; warnings.filterwarnings('ignore')
r=np.random.default_rng(3); U=2.0**-53
for a,k,b in ((924,924,3000),(1024,512,1024),(70,70,20000),(490,490,4000),(23,72,512),(1024,512,700),(3,5,7),(1,300,1)):
    A=r.integers(-2**20,2**20,(a,k)); B=r.integers(-2**20,2**20,(k,b)); C=A.astype(float)@B.astype(float); D=A@B
    A2=r.standard_normal((a,k)); d=2.0**-r.integers(0,60,a); e=2.0**-r.integers(0,60,b); B2=r.standard_normal((k,b))
    E=A2@B2; F=(d[:,None]*A2)@(B2*e); G=np.abs(A2)@np.abs(B2)
    print((a,k,b),'integer products exact:',bool((C==D).all()),' max componentwise error of graded product / (gamma_k |A||B|):',float((np.abs(F/d[:,None]/e-E)/(2*k*U*G)).max()),flush=True)
# rank-k style product A A^T is sent to syrk by numpy
A=r.integers(-2**20,2**20,(1024,512)).astype(float); print('A A^T exact:',bool((A@A.T==(A.astype(np.int64)@A.T.astype(np.int64))).all()))
