"""Exact integer law for Figure 2, then numerical cost inversion at the limiting kink."""
from math import comb, log, exp, log1p, fsum
from scipy.optimize import brentq
K=64
for family,coef in [('binomial',0.5),('half',0.25)]:
    a=[comb(K,i)**(1 if family=='binomial' else 2) for i in range(K+1)]
    denom=2**K if family=='binomial' else comb(2*K,K)
    assert sum(a)==denom
    p=[v/denom for v in a]
    sat=fsum(p[j]*log(K/j) for j in range(1,K+1))
    def curve(t):
        # z=j/K, potential Psi=sum p log((1-z)+z*exp(t)).
        suc=fsum(p[j]*j/(j+(K-j)*exp(-t)) for j in range(1,K+1))
        psi=fsum(p[j]*log1p(j/K*(exp(t)-1)) for j in range(1,K+1))
        return t*suc-psi,1-suc
    L=log(2)+coef/K
    assert sat>L
    t=brentq(lambda x:curve(x)[0]-L,0.,35.,xtol=1e-13)
    print(family,'K',K,'limit kink',coef,'finite shift',K*(sat-log(2)),'normalized D at limit kink',K*log(K)*curve(t)[1])
