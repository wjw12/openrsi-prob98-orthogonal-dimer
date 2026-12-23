from blocks import *
import sys
for name in sys.argv[1:]:
    for S in range(8,-1,-1):
        t=time.time(); s,ex=L2(name,S); B=s.basis(S); A=s.block(B,ex); w=lowest(A,3)
        print(name,'S',S,'dim',len(A),'lowest',w,'|A|',np.abs(sl.eigh(A,eigvals_only=True,subset_by_index=[len(A)-1,len(A)-1])),round(time.time()-t,1),'s',flush=True)
