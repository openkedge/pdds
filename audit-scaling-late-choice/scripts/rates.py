"""Disjoint menus in the sequence d=K^2, h=2, b=d/2.
Exact integer counts by binomial inversion. Floating point tilts and log rates.
"""
from math import log, comb, exp, fsum
from verify import inv
from scipy.optimize import brentq

def distribution(k):
    d=k*k
    b=d//2
    denom=comb(d,b)
    mass=[denom]
    # Mass[i] = number of draws avoiding i given disjoint pairs.
    for j in range(k):
        v=d-2*j
        mass.append(mass[-1]*(v-b)*(v-b-1)//(v*(v-1)))
    counts=[comb(k,i)*sum((-1)**j*comb(k-i,j)*mass[i+j] for j in range(k-i+1)) for i in range(k+1)]
    assert min(counts)>=0 and sum(counts)==denom
    assert sum(i*x for i,x in enumerate(counts))==k*mass[1]
    return [x/denom for x in counts],mass[1]/denom

def eval_cost(p,t):
    k=len(p)-1
    def row(j):
        z=j/k
        den=z+(1-z)*exp(-t)
        fail=(1-z)*exp(-t)/den
        return p[j]*fail,p[j]*(-log(den)-t*fail)
    values=[row(i) for i in range(1,k+1)]
    return p[0]+fsum(x[0] for x in values), fsum(x[1] for x in values)

def detection(p,L):
    sat=fsum(p[i]*log((len(p)-1)/i) for i in range(1,len(p)))
    if L>=sat:return p[0]
    t=brentq(lambda t:eval_cost(p,t)[1]-L,0,100,xtol=1e-13)
    return eval_cost(p,t)[0]
if __name__=="__main__":
    print("K, D_sub, K*(D_sub-floor), D_crit, K*ln(K)*D_crit, D_super, -ln(D_super)/K")
    for k in (8,16,32,64,128,256):
        p,m=distribution(k)
        c=-log(m)
        lower=detection(p,c/2)
        floor=1-inv(c/2,m)
        crit=detection(p,c)
        upper=detection(p,2*c)
        print(k,*[f"{t:.8g}" for t in (lower,k*(lower-floor),crit,k*log(k)*crit,upper,-log(upper)/k)])
