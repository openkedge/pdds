"""Reproduce all numerical examples and the two-panel figure. Only synthetic inputs."""
from math import comb, log, log2, exp
from itertools import combinations
from fractions import Fraction
from random import Random
from collections import Counter
import numpy as np
from scipy.optimize import brentq
from math import isclose
def C(n,k):
    return comb(n,k) if n>=k>=0 else 0
def kl(a,m):
    return (a*log(a/m) if a else 0)+((1-a)*log((1-a)/(1-m)) if a<1 else 0)
def inv(L,m):
    if L>=-log(m):return 1
    if L==0:return m
    return brentq(lambda a:kl(a,m)-L,m,1,xtol=1e-14)
def counts(d,b,h,k):
    assert k*h<=d
    menu=[set(range(h*i,h*i+h)) for i in range(k)]
    cnt=Counter(sum(x.isdisjoint(B) for x in menu) for B in combinations(range(d),b))
    assert all(cnt[n]==C(k,n)*sum((-1)**j*C(k-n,j)*C(d-(n+j)*h,b) for j in range(k-n+1)) for n in range(k+1))
    return np.array([cnt[i] for i in range(k+1)])
def frontier(cnt):
    k=len(cnt)-1
    p=cnt/sum(cnt)
    z=np.arange(k+1)/k
    sat=sum(pi*log2(1/zi) for pi,zi in zip(p,z) if zi>0)
    def ev(t):
        x=np.exp(-t)
        prob=z/(z+(1-z)*x)
        a=prob@p
        l=sum(pi*kl(ai,zi) for ai,pi,zi in zip(prob[1:-1],p[1:-1],z[1:-1]))/log(2)
        return l,1-a
    def D(L):
        if L>=sat:return p[0]
        if L==0:return ev(0)[1]
        return ev(brentq(lambda t:ev(t)[0]-L,0,50))[1]
    return sat,D
def flags(d,b,h,alpha,s,gamma):
    def pm(n,x,p):
        return C(n,x)*p**x*(1-p)**(n-x) if n>=x>=0 else 0
    def viol(y):
        return sum(C(h,r)*C(d-h,b-r)/C(d,b)*
          sum(pm(r,i,s)*pm(b-r,y-i,alpha) for i in range(r+1))
          for r in range(min(b,h)+1))
    q=np.array([pm(b,i,alpha) for i in range(b+1)])
    p=np.array([viol(i) for i in range(b+1)])
    assert isclose(sum(p),1) and isclose(sum(q),1)
    assert np.all(np.diff(p/q)>-1e-9)
    power=0
    for i in reversed(range(b+1)):
        prob=min(1,max(0,gamma/q[i]))
        gamma-=prob*q[i]
        power+=prob*p[i]
    return 1-q[0],1-p[0],power
def matrix(d,b,h):
    draws=list(combinations(range(d),b))
    cols=list(combinations(range(d),h))
    A=np.array([[set(H).isdisjoint(B) for H in cols] for B in draws],dtype=float)
    return A,cols
def grams():
    n=0
    for d in range(4,13):
        for h in range(1,min(3,d//2)+1):
            for b in range(h,d-h+1):
                A,cols=matrix(d,b,h)
                G=A.T@A
                W=np.array([[sum(C(d-2*h,b-j)*C(len(set(H)&set(F)),j) for j in range(h+1)) for H in cols] for F in cols])
                assert np.array_equal(G,W)
                assert np.linalg.eigvalsh(G)[0]>=C(d-2*h,b-h)-1e-7
                assert np.allclose(A.mean(axis=1),C(d-b,h)/C(d,h))
                n+=1
    print("Gram identity, lower bound and row means:",n,"grids")
def covers():
    n=0
    for d in range(3,7):
        edges=list(combinations(range(d),2))
        for b in range(1,d-1):
            r=d-b-1
            a,s=divmod(d,r)
            optimum=(r-s)*C(a,2)+s*C(a+1,2)
            masks=[sum(1<<i for i,e in enumerate(edges) if set(e).isdisjoint(B)) for B in combinations(range(d),b)]
            actual=min(mask.bit_count() for mask in range(1<<len(edges)) if all(mask&m for m in masks))
            assert actual==optimum
            n+=1
    print("All simple graphs through d=6, tested (d,b) pairs:",n)
    A,H=matrix(12,7,2)
    w=np.array([i//3==j//3 for i,j in H])
    assert w.sum()==12 and (A@w).min()>=1
    print("12 roles, b=7, four triangles min missed edges:",int((A@w).min()))
def extra():
    # Verify the changed measure, information cost and sparse-support inequality.
    rng=np.random.default_rng(42)
    A,_=matrix(12,4,2)
    m=A.mean()
    c=C(8,2)/C(12,4)
    n=0
    for k in [1,2,4,5,7,10,18,32,65,66]:
        for rep in range(20):
            F=A[:,rng.choice(66,k,replace=False)]
            r=rng.dirichlet(np.ones(k))
            t=rng.uniform(.001,15)
            Q=np.exp(t*F)*r[None,:]
            Q/=Q.sum(axis=1,keepdims=True)
            a=(Q*F).sum(axis=1).mean()
            I=(Q*np.log(Q/Q.mean(axis=0))).sum(axis=1).mean()
            assert I+1e-10>=kl(a,m)
            assert I+1e-10>=t*a-log(1+(exp(t)-1)*m)+0.5*(1-exp(-t))**2*c*(1/k-1/66)
            n+=1
    print("Random sparse kernels passing KL and support bounds:",n)
def rare():
    # Use an independent random menu and select a missed entry uniformly if possible.
    # In this test Z has the exact binomial count distribution.
    from scipy.stats import binom
    for k in [100,1000,10000]:
        m=k**(-.6)
        z=np.arange(1,k+1)
        p=binom.pmf(z,k,m)
        info=p@np.log(k/z)
        mix=min(1,.3*log(k)/info)
        print("rare event: K, full escape, achieved escape, KL upper",k,
              round(sum(p),6),round(mix*sum(p)+(1-mix)*m,6),round(inv(.3*log(k),m),6))
if __name__=='__main__':
    m=14/33
    print("m, threshold in bits, D at .1 bit, kl(.05,.01) bits",m,-log2(m),1-inv(.1*log(2),m),kl(.05,.01)/log(2))
    print("inspection only",C(4,3)/C(12,3))
    for k in range(1,7):
        cnt=counts(12,4,2,k)
        sat,D=frontier(cnt)
        print("K, counts, saturation bits, D(full), D(.1), D(Lc)",k,cnt,sat,D(10),D(.1),D(-log2(m)))
        if k==4:
            assert cnt.tolist()==[16,176,246,56,1]
            rho=sat/log2(495)
            erasure=lambda L: (1-min(L/log2(495),1))*(1-m)+min(L/log2(495),1)*16/495
            print("rho, D(erasure)",rho,erasure(sat))
    for s in (1,.95):
        for gamma in [0,.01,.05]:
            print("flag sensitivity, cap, clean hold, any-flag power, optimal capped power",s,gamma,flags(12,4,2,.01,s,gamma))
    grams(); covers(); extra(); rare()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("SKIPPED: frontier.pdf figure rendering requires matplotlib (all numerical checks above passed).")
        raise SystemExit(0)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.4,3.65))
    navy='#153652';green='#00746a';orange='#b34d22'
    for a in (ax,bx):
        a.set_xlim(0,1.52);a.set_ylim(-1.8,61.5)
        a.set_xticks([0,.25,.5,.75,1,1.25,1.5])
        a.set_yticks([0,15,30,45,60])
        a.spines[['top','right','left']].set_visible(False)
        a.spines['bottom'].set_color('#afc2cc')
        a.grid(axis='y',color='#d9e3e9',linewidth=.7)
        a.set_axisbelow(True);a.tick_params(length=0,pad=4,labelsize=9,colors=navy)
        a.set_xlabel("Mutual information (bits)",fontsize=10,color=navy,labelpad=7)
    ax.set_ylabel("Detection (%)",fontsize=10,color=navy)
    grid=np.linspace(0,1.52,501)
    ax.set_title("A   How many versions remain selectable?",loc='left',color=navy,fontsize=11,fontweight='bold',pad=10)
    for k,col,sty in [(1,navy,'-'),(4,orange,'-'),(66,green,'--')]:
        if k==66: y=[100*(1-inv(t*log(2),m)) for t in grid]
        else:
            sat,D=frontier(counts(12,4,2,k));y=[100*D(t) for t in grid]
        ax.plot(grid,y,color=col,lw=2,ls=sty,label='K = '+str(k))
    ax.legend(frameon=False,fontsize=9,loc='upper right',bbox_to_anchor=(1,.92))
    ax.annotate("3.23%",(1.39,3.23),(1.24,13.1),color=orange,arrowprops=dict(arrowstyle='-',color=orange),fontsize=9)
    ax.annotate("0%",(1.23,0),(.74,2),color=green,arrowprops=dict(arrowstyle='-',color=green),fontsize=9)
    bx.set_title("B   How useful is the signal?  (K = 4)",loc='left',color=navy,fontsize=11,fontweight='bold',pad=10)
    sat,D=frontier(counts(12,4,2,4))
    bx.plot(grid,[100*erasure(t) for t in grid],color=navy,lw=2)
    bx.plot(grid,[100*D(t) for t in grid],color=orange,lw=2)
    bx.vlines(sat,100*D(sat),100*erasure(sat),ls=':',color='#74889c')
    for func,col in [(D,orange),(erasure,navy)]:
        bx.scatter([sat],[100*func(sat)],s=24,color=col,zorder=3)
    bx.text(.25,43,"Occasional full disclosure",color=navy,fontsize=9)
    bx.text(.44,26,"Menu-tailored signal",color=orange,fontsize=9)
    bx.text(1.19,100*erasure(sat)-6,f"{100*erasure(sat):.2f}%",color=navy,fontsize=9,ha='right')
    bx.text(1.19,12,f"{100*D(sat):.2f}%",color=orange,fontsize=9,ha='right')
    fig.tight_layout(w_pad=2)
    fig.savefig("frontier.pdf",bbox_inches="tight")
