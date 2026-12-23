"""Rounding of the final line of check.py, and which decimal the certificate supports."""
low=dict(L1=4.30725e-7,L2_V=1.84950e-6,L2_H=3.09265e-7,L3_3D=8.59998e-6,L3_2D=9.49998e-6)   # printed values, each rounded to nearest at 5 decimals
w=dict(L1=1,L2_V=1,L2_H=.5,L3_3D=.5,L3_2D=.25); h=dict(L1=5e-13,L2_V=5e-12,L2_H=5e-13,L3_3D=5e-12,L3_2D=5e-12)
hi=sum(w[k]*(low[k]+h[k]) for k in w); lo=sum(w[k]*(low[k]-h[k]) for k in w)
print('gap supported by the run lies in [%.7e, %.7e]; printed as %.3e'%(lo,hi,hi))
