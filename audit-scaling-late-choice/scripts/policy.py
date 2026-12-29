"""Check Theorem 7 numerically for general binary escape matrices. Purely synthetic."""
import numpy as np
from scipy.optimize import linprog
from scipy.special import rel_entr
from math import log2
from verify import kl

def solve(F):
    d,n=F.shape
    opt=linprog([0]*d+[1],np.column_stack((F.T,-np.ones(n))),np.zeros(n),
             [[1]*d+[0]],[1],method="highs")
    dual=linprog([0]*n+[-1],np.column_stack((-F,np.ones(d))),np.zeros(d),
             [[1]*n+[0]],[1],method="highs")
    assert opt.success and dual.success
    m=opt.fun
    assert abs(m+dual.fun)<1e-9
    lam=opt.x[:-1];mu=dual.x[:-1]
    assert np.all(lam@F<=m+1e-9) and np.all(F@mu>=m-1e-9)
    return m,lam,mu

def check(F,rng):
    m,lam,mu=solve(F)
    if not 1e-9<m<1-1e-9:return 0
    for a in (m,.5+.5*m,1):
        Q=np.array([mu if z>=a-1e-12 else mu*np.where(row,a/z,(1-a)/(1-z))
                    for row,z in zip(F,F@mu)])
        assert np.allclose(Q.sum(axis=1),1)
        assert np.all((Q*F).sum(axis=1)>=a-1e-9)
        assert np.all(rel_entr(Q,mu).sum(axis=1)<=kl(a,m)+1e-9)
        for draw in [lam,rng.dirichlet(np.ones(len(lam)))]:
            joint=Q*draw[:,None]
            I=rel_entr(joint,draw[:,None]*joint.sum(axis=0)).sum()
            assert I<=kl(a,m)+1e-9
            if draw is lam: assert abs(I-kl(a,m))<1e-8
    return 1
if __name__=='__main__':
    rng=np.random.default_rng(7538)
    F=np.array([[0,1,1],[1,0,1],[1,0,1],[1,1,0],[1,1,0]])
    m,lam,mu=solve(F)
    assert abs(m-2/3)<1e-9
    print("Five roles. m*, threshold in bits, optimal audit, optimal history weights:",m,-log2(m),lam,mu)
    assert check(F,rng)==1
    tested=sum(check(rng.integers(0,2,size=(rng.integers(4,12),rng.integers(4,12))),rng) for _ in range(256))
    print("Nondegenerate random games checked out of 256:",tested)
