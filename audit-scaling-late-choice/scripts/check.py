"""Independent table reconstruction, exact arithmetic and one-role membership experiment."""
import itertools as it, csv, math
from collections import Counter
from fractions import Fraction as F
import numpy as np
votes=list(csv.reader(open("observations.csv")))[1:]
edits=set(tuple(map(int,x[:2])) for x in list(csv.reader(open('equivalences.csv')))[1:])
summary={int(z['task']):z for z in csv.DictReader(open('claims_first.csv'))}
P=list(it.combinations(range(6),3))
r=[]
for t in range(300):
    block=[list(map(int,x)) for x in votes[16*t:16*t+16]]
    assert all(x[0]==t for x in block)
    if block[0][5]:assert t not in summary;continue
    keep={}
    for z in block:
        if z[3]==block[0][3]:
            keep.setdefault(z[7],z)
    X=list(keep.values())
    Y=[[sum(row[8+j] for j in panel) for panel in P] for row in X]
    ok=[[v==3 for v in y] for y in Y]
    allsix=max(range(len(X)),key=lambda i:sum(X[i][8:]))
    best=max(map(sum,ok));assert best==sum(ok[allsix])
    selected=[max(range(len(X)),key=lambda i:Y[i][j]) for j in range(20)]
    a=sum(ok[i][j] for j,i in enumerate(selected))
    shuffled=sum(ok[i][j] for i in selected for j in range(20))
    opposite=sum(ok[i][P.index(tuple(k for k in range(6) if k not in P[j]))] for j,i in enumerate(selected))
    assert set(j for j in range(20) if ok[allsix][j])<=set(j for j,i in enumerate(selected) if ok[i][j])
    # Known judgments, one role-membership bit. No access to full panel.
    signals=[]
    for k in range(6):
        signals.append(sum(max(sum(hit[j] for j,p in enumerate(P) if (k in p)==yes) for hit in ok) for yes in (0,1)))
    assert all(best<=c<=a for c in signals)
    mismatch=int(not block[0][2] and (t,0) not in edits)
    row=dict(task=t,raw=1-block[0][2],sens=mismatch,integer=block[0][4],fixed=F(best,20),reuse=F(a,20),redraw=F(shuffled,400),disjoint=F(opposite,20),onebit=F(sum(signals),120),worstbit=F(max(signals),20))
    for k in ['raw','sens','fixed','reuse','redraw','disjoint']:
        assert abs(float(summary[t][k])-row[k])<1e-12
    r.append(row)
    if t==220:
        print('Task 220. First six identifiers are numbered 1 to 6.')
        print('support index, votes, number of panels passed',[(x[1],x[8:],sum(u)) for x,u in zip(X,ok)])
        print('conditional response to a single disclosed role, by role',signals,'out of 20')
        print('fixed, reuse, independent redraw',best,a,shuffled/20,'out of 20')
assert len(r)==len(summary)==295
with open('independent.csv','w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=r[0]);out.writeheader();out.writerows(r)
print("Sums over eligible claims. Each entry is the number of passes in expectation.")
for key in ['raw','sens','integer']:
    for bad in [1,0]:
        s=[x for x in r if x[key]==bad]
        names=['fixed','onebit','reuse','redraw','disjoint']
        print(key,bad,len(s),[(c,str(sum(x[c] for x in s))) for c in names])
        print('counts of positive gaps, sum of 20-panel gains, largest gain',sum(x['reuse']>x['fixed'] for x in s),sum((x['reuse']-x['fixed'])*20 for x in s),max((x['reuse']-x['fixed'])*20 for x in s))
# Inclusion of an independent random role with its identity costs exactly one bit.
for l in ['raw','sens','integer']:
    x=[z for z in r if z[l]]
    print('one role diff in pp among',l,float(sum(z['onebit']-z['fixed'] for z in x)/len(x))*100)
# Paired cluster resampling. Net error holds among all eligible tasks.
rng=np.random.default_rng(284)
for key in ['raw','sens']:
    w=np.array([[float((v['reuse']-v['fixed'])*v[key]),float((v['reuse']-v['fixed'])*(1-v[key]))] for v in r])
    print('break-even relative cost, illustrative static utility only',key,w[:,1].sum()/w[:,0].sum())
    sim=rng.multinomial(295,[1/295]*295,20000)@w
    print('net new mismatches minus net new other at unit cost, percentile endpoints', np.percentile((sim[:,0]-sim[:,1])/295,[2.5,97.5]))
