import sys; sys.path.insert(0,'./review')
from own import *
import time
# symmetry residuals of raw operators, with own explicit transformations
Sp=T[1]
def spinplus(n):
    X=np.zeros((4**n,)*2)
    for i in range(n): X+=np.kron(np.kron(np.eye(4**i),Sp),np.eye(4**(n-1-i)))
    return X
print('PT eig',np.linalg.eigvalsh(PT),'ST*4 integer residual',np.abs(4*ST-np.round(4*ST)).max(),'TT',np.abs(4*TT-np.round(4*TT)).max())
s4=spinplus(4)
E=tuple((i,0) for i in range(4))
for n in ('O4','O4R','WP','WB','WC','WV'):
    X=op4(n); rot=[frame_op(X,rotframe(E,k),4) for k in range(4)]
    print(n,'|X|',np.linalg.norm(X,2).round(4),'spin',np.linalg.norm(s4@X-X@s4),'Phi',np.abs(X[0]).max(),'sum of turns',np.linalg.norm(sum(rot)),'rot1-1',np.linalg.norm(rot[1]-X),'rot2-1',np.linalg.norm(rot[2]-X))
F6=((2,0),(1,1),(0,0),(5,1),(4,0),(3,1))
for n in ('O6','W6'):
    X=op6(n); print(n,'reflection',np.linalg.norm(frame_op(X,F6,6)-X),'Phi',np.abs(X[0]).max(),'|X|_F',np.linalg.norm(X))
V,P=frameV()
print('V V^T-1',np.linalg.norm(V@V.T-np.eye(23)),'projectors sum',np.linalg.norm(sum(P)-np.eye(256)),[np.trace(p).round(6) for p in P])
print('V commutes with S+S-:', np.linalg.norm((np.eye(256)-V.T@V)@s4@V.T))
for k in range(4): 
    W=turnmat(k); print('turn',k,'entries',sorted(set(np.round(np.abs(W),8).ravel())), 'leak', )
for n in ('MH2D','MH3D','MV'):
    PP,PQ,QP,QQ=pairs(n); X=PP.reshape(23,23,23,23)
    def tr(a,b,swap):  # operator on turned frames in original labels
        A,B=turnmat(a),turnmat(b)
        Y=np.einsum('xi,yj,ijkl,zk,wl->xyzw',A,B,X,A,B,optimize=True)
        return Y.transpose(1,0,3,2) if swap else Y
    g=[tr(2,2,True)] if n!='MV' else [tr(0,0,True),tr(1,3,False)]
    print(n,'symmetry residuals',[np.linalg.norm(y-X) for y in g],'Phi',np.abs(PP[0]).max(),'|PP|',np.linalg.norm(PP,2).round(4),'QQ',QQ.round(4).tolist())
