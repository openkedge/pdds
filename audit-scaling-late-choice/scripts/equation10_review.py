"""Direct checks of (10) on the earlier 200 seeded kernels. The test evaluates
the optimized tilt using the achieved a, rather than just the generator tilt.
"""
from itertools import combinations
from math import comb,log
import numpy as np

d,b,h=12,4,2
A=np.array([[set(H).isdisjoint(B) for H in combinations(range(d),h)]
            for B in combinations(range(d),b)],dtype=float)
n=A.shape[1]
m=comb(d-b,h)/n
lam=comb(d-2*h,b-h)/comb(d,b)
assert np.allclose(A.mean(1),m)
assert np.allclose((A.T@A/len(A)).mean(1),m*m)
rng=np.random.default_rng(42)
gaps=[]
for k in (1,2,4,5,7,10,18,32,65,66):
    for _ in range(20):
        F=A[:,rng.choice(n,k,replace=False)]
        r=rng.dirichlet(np.ones(k))
        t=rng.uniform(.001,15.)
        Q=np.exp(t*F)*r[None,:]
        Q/=Q.sum(axis=1,keepdims=True)
        a=(Q*F).sum(axis=1).mean()
        I=(Q*np.log(Q/Q.mean(axis=0))).sum(axis=1).mean()
        assert a>=m-1e-12
        kl=a*log(a/m)+(1-a)*log((1-a)/(1-m))
        floor=.5*lam*((a-m)/(a*(1-m)))**2*(1/k-1/n)
        gaps.append(I-kl-floor)
assert len(gaps)==200 and min(gaps)>=-1e-10
print("Direct Eq. (10) test, cases and minimum residual (nats)",len(gaps),min(gaps))
print("T and normalized G row means",m,m*m)

