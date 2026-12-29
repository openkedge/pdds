"""Independent checks on the sharp game envelope and the critical window."""
from math import log, exp, comb, fsum
from itertools import product
from scipy.stats import binom,hypergeom
from scipy.optimize import brentq
import numpy as np
from scipy.special import rel_entr
from policy import solve
def costcurve(p,L):
    z=np.arange(len(p))/(len(p)-1)
    r=(1-z[1:])/z[1:]
    v=p[1:]
    sat=float(-v@np.log(z[1:]))
    def off(t):
        x=np.exp(-t)*r
        e=v@(x/(1+x))
        return v@np.log1p(x)+t*e,float(e)
    if L>=sat:return p[0],sat
    t=brentq(lambda t:off(t)[0]-(sat-L),0,150,xtol=1.e-13)
    return p[0]+off(t)[1],sat
def checks():
    n=commands=0
    for bits in product((0,1),repeat=9):
        F=np.array(bits).reshape(3,3)
        m,lam,mu=solve(F)
        if not 1e-8<m<1-1e-8:continue
        n+=1
        for K in [2,3]:
            menus=np.array(list(product(range(3),repeat=K)))
            prior=mu[menus].prod(axis=1)
            Z=np.array(list(product((0,1),repeat=K)),dtype=float)
            # Row for each plan, menu, and retained success vector.
            marks=F[:,menus]*m/(F@mu)[:,None,None]
            W=np.where(Z[None,None,:,:]==1,marks[:,:,None,:],1-marks[:,:,None,:]).prod(axis=3)
            target=(m**Z.sum(1))*((1-m)**(K-Z.sum(1)))
            assert np.allclose((W*prior[None,:,None]).sum(1),target[None,:])
            for t in (.2,1.7,9):
                R=np.exp(t*Z);R/=R.sum(1)[:,None]
                p0=(target[:,None]*Z*R).sum()
                L=(target[:,None]*R*np.log(K*R)).sum()
                Q=W@R
                observed=(prior[None,:,None]*Q*F[:,menus]).sum((1,2))
                for a in [lam,np.array([.15,.55,.30]),np.array([.9,.05,.05])]:
                    Qbar=np.sum(Q*a[:,None,None],axis=0)
                    I=(a[:,None,None]*prior[None,:,None]*rel_entr(Q,Qbar[None,:,:])).sum()
                    assert I<=L+1e-9 and (observed>=p0-1.e-10).all()
                    commands+=1
    print('Interior 3x3 binary games checked',n,'of 512. Menu, tilt and audit combinations',commands)
def window():
    import csv
    rows=[]
    # h=1 examples. Distinct actions, finite draw without replacement, or the binomial limit.
    for dscale in (0,2,1):
        for K in [16,64,256,1024,4096,16384]:
            d=K*dscale
            if d:
                support=np.arange(K+1)
                P=hypergeom.pmf(support,d,d//2,K) if dscale!=1 else np.eye(1,K+1,K//2)[0]
                P=P/P.sum()
            else:
                P=binom.pmf(np.arange(K+1),K,.5);P/=P.sum()
            c=0.5*(1-1/dscale) if dscale else .5
            for u in [-.2,0,.2,.4,.6]:
                D,sat=costcurve(P,log(2)+u/K)
                rows.append(dict(case={0:'binomial',2:'half',1:'complete'}[dscale],K=K,u=u,
                    predicted_coefficient=c,observed_coefficient=K*(sat-log(2)),
                    scaled_detection=D*K*log(K),predicted_limit=max(c-u,0)))
            if K in (256,16384):print('scale K constant theory sample',dscale,K,c,round(K*(sat-log(2)),7))
            if K==16384:assert abs(c-K*(sat-log(2)))<.0002
    with open('window.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def sharp():
    # Uniform audit h=1 disjoint. Degree-2 finite-population correction h=2 from integer inclusion-exclusion.
    for h in [1,2]:
        for D in [2,4]:
            lim=.5*((2**h)-1-h*h/D)
            for k in [16,64,256,512]:
                d=k*D;b=d//2
                den=comb(d,b)
                v=[comb(d-h*j,b) if d-h*j>=b else 0 for j in range(k+1)]
                counts=[comb(k,i)*sum((-1)**j*comb(k-i,j)*v[i+j] for j in range(k-i+1)) for i in range(k+1)]
                assert sum(counts)==den and min(counts)>=0
                p=np.array([x/den for x in counts])
                m=v[1]/den
                a,sat=costcurve(p,-log(m))
                if k==512:
                    print('h, d/K, predicted, observed, scaled D', h,D,lim,round(k*(sat+log(m)),6),round(k*log(k)*a,6))
                    assert abs(lim-k*(sat+log(m)))<.04
if __name__=='__main__':
    checks();window();sharp()
