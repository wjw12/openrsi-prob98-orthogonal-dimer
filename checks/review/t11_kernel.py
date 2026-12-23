from blocks import *
import blocks
for js,S in (((1,1,1,2),1),((1,)*5+(2,),2),((1,)*6+(2,),0),((1,)*10,3),((1,)*7+(2,),4)):
    a,N=kernel_outer(js,S); m=msum(js); b=np.flatnonzero(m==S+1); D=[2*j+1 for j in js]; pos=np.full(len(m),-1); pos[b]=np.arange(len(b)); R=np.zeros((len(b),N.shape[1])); st=1
    for k in range(len(js)-1,-1,-1):
        d=a//st%D[k]; j=js[k]; mm=d-j; q=np.flatnonzero(mm<j); np.add.at(R,pos[a[q]+st],np.sqrt(j*(j+1)-mm[q]*(mm[q]+1))[:,None]*N[q]); st*=D[k]
    print(js,S,N.shape,'orthonormal',abs(N.T@N-np.eye(N.shape[1])).max(),'S+ N',abs(R).max())
