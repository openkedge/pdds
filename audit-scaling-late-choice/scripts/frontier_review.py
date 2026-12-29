"""Independent review checks. Run in a directory with observations.csv and certificates.json.
Requires Python >=3.10 and NumPy >=2.0. Float arithmetic only for percentages and MI.
"""
from pathlib import Path
from itertools import combinations
import csv, hashlib, json
from math import comb, prod
from collections import defaultdict
import numpy as np

path=Path('observations.csv')
assert hashlib.sha256(path.read_bytes()).hexdigest()=='07bc79c3eebd18124261e3d19ea6327bc2ec3c2c0e10f3d5ca6b34e5763b0bb2'
tasks=defaultdict(list)
with path.open() as f:
    reader=csv.reader(f)
    next(reader)
    for row in reader:
        tasks[int(row[0])].append(list(map(int,row)))
panels=list(combinations(range(6),3))
N=20
assert N==len(panels)
# Rows are panels in lexicographic order. Binary cue mask bit j signals 1 on panel j.
# Exchange labels to keep the last panel in cell 0.
cuts=np.arange(1<<(N-1),dtype=np.uint32)
gains=[]
full=[]
names=[]
approved=[]
switches=np.zeros(8,dtype=int)
count=0
policies=defaultdict(list)
label=[]
for i,rows in tasks.items():
    assert rows[0][1]==0
    if rows[0][5]: continue
    unique={}
    for row in rows:
        if not row[5] and row[3]==rows[0][3]:
            unique.setdefault(row[7],row[8:])
    v=np.array(list(unique.values()))
    scores=np.array([v[:,p].sum(1) for p in panels])
    f=(scores==3).astype(int)
    total=f.sum(0)
    best=total.max()
    reuse=scores.argmax(1)
    votes=v.sum(1)
    bind=votes.argmax()
    assert total[bind]==best
    changes=(reuse[:,None]!=np.arange(len(v))).sum(0)
    free=changes[total==best]
    vote_tied=changes[votes==votes.max()]
    switches += [changes[bind],changes[np.argmax(total)],free.min(),free.max(),vote_tied.min(),vote_tied.max(),free[-1],vote_tied[-1]]
    count+=N
    # Same approval on the first panel for all rules. Bind and its score are known before the draw.
    tied=(scores[np.arange(N),bind]==scores.max(1))
    keep=np.where(tied,bind,reuse)
    necessary=np.where(f[:,bind]==f.max(1),bind,reuse)
    for key,sel in [('first',reuse),('prefer Bind on vote ties',keep),('change only for strict approval gains',necessary)]:
        assert np.all(f[np.arange(N),sel]==f.max(1))
        # At d=6 and b=3 complements are reverse lexicographic.
        assert all(set(x).isdisjoint(y) for x,y in zip(panels,panels[::-1]))
        policies[key].append([1-rows[0][2],int((sel!=bind).sum()),int(total[sel].sum()),int(f[::-1][np.arange(N),sel].sum())])
    inc=int(f.max(1).sum()-best)
    if inc==0:continue
    names.append(i)
    label.append(1-rows[0][2])
    full.append(inc)
    approved.append(f)
    left=np.zeros_like(cuts,dtype=np.int16)
    right=left.copy()
    for col in f.T:
        mask=sum(int(x)<<b for b,x in enumerate(col))
        n=np.bitwise_count(cuts & mask).astype(np.int16)
        left=np.maximum(left,n)
        right=np.maximum(right,mask.bit_count()-n)
    gains.append(left+right-best)
assert count==5900 and len(names)==21 and sum(full)==72 and np.dot(label,full)==42
print("Panels and switch counts with first-index Reuse:",count)
print("Earlier Bind (max votes then earliest), earliest max pass, min/max among max pass, min/max among max votes, last max pass, last max votes")
print(switches,100*switches/count)
for key,vals in policies.items():
    v=np.asarray(vals)
    print(key, "switches",v[:,1].sum())
    for bad in [1,0]:
        sub=v[v[:,0]==bad]
        print("Mismatch" if bad else "Match", "Redraw and Complement (%):",sub[:,2:].sum(0)*100/(len(sub)*np.array([400,20])))
    print("Conditional mismatch Redraw and Complement (%):",100*v[v[:,0]==1,2:].sum(0)/v[:,2:].sum(0))
g=np.array(gains)
full=np.array(full)
sat=g==full[:,None]
S=sat.sum(0)
G=g.sum(0)
individual=g.max(1)
print("Separate binary / saturated count, total gain, gain from saturated claims alone",
      (individual==full).sum(),individual.sum(),individual[individual==full].sum())
print("S (saturated), best total panel gain at S, count of binary partitions at S, one best mask, saturated IDs, gain from saturated only")
out=[]
for s in range(int(S.max())+1):
    indices=np.flatnonzero(S==s)
    j=indices[np.argmax(G[indices])]
    print(s,G[j],len(indices),hex(int(j)),np.array(names)[sat[:,j]],g[sat[:,j],j].sum())
    out.append((s,int(G[j]),len(indices),hex(int(j))))
assert [x[1] for x in out]==[29,31,31,32,31,29]
assert np.all(S[G==32]==3)
print("Optimal gain partitions",np.count_nonzero(G==32))
print("Nondominated joint values for deterministic binary signals (saturated, net approval gain)",[(s,k) for s,k,*_ in out if not np.any((S>s)&(G>=k))])
# Gain means net extra approvals above the fixed benchmark. A policy can lose
# approval on some panels that Bind passed.
wit=json.loads(Path("certificates.json").read_text())["feasible"]
incidence=np.array([[int(m>>b&1) for m in wit["masks"]] for b in range(N)])
weights=np.array(wit['weights'],dtype=np.int64)
den=incidence@weights
assert 2**N*prod(map(int,den))>=int(weights.sum())**N
W=incidence*weights[None,:]/den[:,None]
z=den/weights.sum()
prior=W.mean(axis=0)
I=np.sum(W*np.log2(np.where(W>0,W/prior,1)))/N
print("Nine-claim certificate bound and induced MI in bits",-np.log2(z).mean(),I)
observed=[]
for i,f in zip(names,approved):
    
    exact=np.all((incidence.T@f).max(axis=1)==incidence.T@f.max(1))
    if exact:observed.append(i)
assert set(observed)==set(wit["ids"])
print("Exactly saturated by this witness",observed)
# Same-size menus at full disclosure
for pairs in [[(2*i,2*i+1) for i in range(5)],[(0,i) for i in range(1,6)]]:
    n=sum(all(set(b).intersection(pair) for pair in pairs) for b in combinations(range(12),4))
    print("Detected panels at K=5",pairs,n,comb(12,4))

