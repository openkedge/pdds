"""Check the accuracy sentence on p. 25 and the printed precision in Tables 6-7.
Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. Run with OPENBLAS_NUM_THREADS=1.
No input files. Exact integer count ratios are rounded once to float64.
"""
from math import comb, log
from fractions import Fraction as Q
from itertools import combinations
import numpy as np
import scipy
from scipy.stats import binom,hypergeom
from scipy.optimize import brentq

print("NumPy",np.__version__,"SciPy",scipy.__version__)
def invert(p,L):
    z=np.arange(1,len(p))/(len(p)-1)
    sat=-p[1:]@np.log(z)
    if L>=sat:return p[0]
    def evaluation(t):
        x=np.exp(-t)*(1-z)/z
        excess=p[1:]@(x/(1+x))
        return p[1:]@np.log1p(x)+t*excess,excess
    t=brentq(lambda t:evaluation(t)[0]-(sat-L),0,150,xtol=1.e-13)
    return p[0]+evaluation(t)[1]

for k in (64,256,1024,16384):
    for half in (False, True):
        j=np.arange(k+1)
        raw=hypergeom.pmf(j,2*k,k,k) if half else binom.pmf(j,k,.5)
        w=raw/raw.sum()
        denom=comb(2*k,k) if half else 2**k
        c=1
        total=0
        exact=[]
        for i in range(k+1):
            count=c*c if half else c
            total+=count
            exact.append(count/denom)
            c=c*(k-i)//(i+1)
        assert total==denom
        exact=np.array(exact)
        dev=np.abs(w-exact)
        print(k,"hypergeometric" if half else "binomial","max errors raw / normalized",np.abs(raw-exact).max(),dev.max(),"worst j",dev.argmax())
        if k in (64,1024):
            ix=dev.argmax()
            assert dev[ix]>2e-17
            print("floating PMF and count ratio at that j",repr(float(w[ix])),repr(float(exact[ix])))
        def shift(p):
            return k*(-p[1:]@np.log(j[1:]/k)-log(2))
        print("  finite shift, SciPy / counts",shift(w),shift(exact))
        if k in (256,16384):assert round(shift(w),6)==round(shift(exact),6)
        if k==64:
            a=[k*log(k)*invert(p,log(2)+(.25 if half else .5)/k) for p in (w,exact)]
            assert round(a[0],6)==round(a[1],6)
            print("  normalized detection at kink, SciPy / counts",a)
print("Checks passed for Tables 6-7 at the displayed precision.")

# Illustration for Proposition 10. Two omitted roles share a flag with p=3/5.
# All truthful flags are independent Bernoulli(1/2), independent of that flag.
# Hold the draw fixed by symmetry and average over the six hidden pairs.
print("Likelihood ratios without conditional independence of omitted-role flags")
for y in range(3):
    x=(int(y>0),int(y>1))
    prob=Q(0)
    for H in combinations(range(4),2):
        for common in (0,1):
            p=[Q(2,5),Q(3,5)][common]
            for j,v in enumerate(x):p*=int(v==common) if j in H else Q(1,2)
            prob+=p/6
    print(y,prob/Q(1,4))
    assert prob/Q(1,4)==[Q(29,30),Q(5,6),Q(41,30)][y]

