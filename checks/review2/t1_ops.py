"""Symmetry of the local operators, own code."""
from mine import *
def up(n):
    X = np.zeros((4**n,) * 2)
    for i in range(n): X += np.kron(np.kron(np.eye(4**i), T[1]), np.eye(4 ** (n - 1 - i)))
    return X
def show(*a): print(*a, flush=True)
r90 = lambda n: None
for name in ('O4','O4R','WP','WB','WC','WS'):
    X = local(name); P = up(4); id4 = tuple((i,0) for i in range(4))
    act = lambda F: in_frame(X, F, (0,1,2,3))
    t = [act(turn_frame(id4,k)) for k in range(4)]
    out = dict(sym=abs(X-X.T).max(), spin=abs(P@X-X@P).max(), phi=abs(X[0]).max(), turn90=abs(t[1]-X).max(), turn180=abs(t[2]-X).max(), sum_turns=abs(sum(t)).max())
    if name=='WS':
        out['mirror odd']=abs(act(((0,0),(1,1),(2,0),(3,1)))+X).max(); out['C2']=abs(act(((2,1),(3,0),(0,1),(1,0)))-X).max()
    show(name, {k:float(f'{v:.1e}') for k,v in out.items()}, 'norm', abs(np.linalg.eigvalsh(X)).max())
X=local('WVT'); P=up(5); Y=X.reshape(256,4,256,4)
A=[np.einsum('iajb,ba->ij',Y,t)/2 for t in T]
P4=up(4); Z4=np.diag(np.diag(P4@P4.T-P4.T@P4)/2)
show('WVT sym',abs(X-X.T).max(),'spin',abs(P@X-X@P).max(),'minus A.T',abs(X-heis(A,T)).max(),'A+ - [Az,S+]',abs(A[1]-(A[0]@P4-P4@A[0])).max(),'phi row',abs(X[0]).max(),'|A^z|',np.linalg.norm(A[0],2), 'is A even under reversal? Az Phi',np.linalg.norm(A[0][0]))
