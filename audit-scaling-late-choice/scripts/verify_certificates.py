"""Brute-force verification of a nine-claim witness and all ten-claim exclusions.

The JSON can be treated as untrusted. No floating-point comparisons or
optimizer calls are needed. A signal output may occur on a subset of panels
only if the decoder can approve every individually approvable panel there.
"""
import csv, hashlib, json, math, itertools
from pathlib import Path
import numpy as np

assert hashlib.sha256(Path("observations.csv").read_bytes()).hexdigest()=="07bc79c3eebd18124261e3d19ea6327bc2ec3c2c0e10f3d5ca6b34e5763b0bb2"
rows=list(csv.reader(open("observations.csv")))[1:]
pr=json.loads(Path("certificates.json").read_text())
triples=list(itertools.combinations(range(6),3))
n=len(triples)
codes=np.arange(1<<n,dtype=np.uint32)
compat=np.zeros_like(codes)
tasks=[]
for i in range(300):
    data=[list(map(int,r)) for r in rows[i*16:i*16+16]]
    if data[0][5]:continue
    masks=[]
    used=set()
    for r in data:
        if r[3]!=data[0][3] or r[5]:continue
        if r[7] in used:continue
        used.add(r[7])
        masks.append(sum(1<<j for j,panel in enumerate(triples) if all(r[8+k] for k in panel)))
    cover=0
    for x in masks:cover |= x
    if cover in masks:continue
    # Re-evaluate each of the 1,048,576 subsets directly by forbidden rows.
    ok=np.zeros(codes.shape,dtype=bool)
    for x in masks:ok|=(codes & (cover ^ x))==0
    compat[ok]|=1<<len(tasks)
    tasks.append(i)
assert len(tasks)==21
def mask(names):
    assert len(names)==len(set(names))
    return sum(1<<tasks.index(i) for i in names)
good=pr['feasible']
s=mask(good['ids'])
assert s.bit_count()==9
w=good['weights']
masks=good['masks']
assert len(w)==len(masks) and all(type(x)==int and x>=0 for x in w) and sum(w)>0
assert all(0<m<1<<n and int(compat[m])&s==s for m in masks)
p=[sum(x for x,m in zip(w,masks) if m>>j & 1) for j in range(n)]
assert math.prod(p)*(1<<n)>=sum(w)**n
print('Verified nine-claim feasible witness',good['ids'])
# Every compatible signal block A for an excluded group satisfies sum_A v<=b.
# Hence for any probability mixture of blocks with inclusion probabilities z,
# sum_j v_j z_j <= b. AM-GM forces prod_j z_j <= (b/n)^n/prod_j v_j.
tens=np.array([sum(1<<j for j in a) for a in itertools.combinations(range(21),10)],dtype=np.uint32)
assert len(tens)==math.comb(21,10)
nseen=len(tens)
for cert in pr['excluded']:
    s=mask(cert['ids'])
    v,b=cert['dual'],cert['bound']
    assert len(v)==n and all(type(a)==int and a>0 for a in v) and type(b)==int and b>0
    assert sum(v)<2**63
    assert math.prod(v)*n**n>(2*b)**n
    a=codes[(compat & s)==s]
    def subsums(items):
        out=np.array([0],dtype=np.int64)
        for u in items:out=np.r_[out,out+u]
        return out
    y=subsums(v[:10])[a & 1023]+subsums(v[10:])[a>>10]
    assert y.max()<=b
    tens=tens[(tens & s)!=s]
assert len(tens)==0
print('All',nseen,'ten-claim subsets excluded using',len(pr['excluded']),'dual witnesses')
x=mask([i for i in tasks if i!=220])
allowed=codes[(compat & x)==x]
print('Compatible subsets for the 20 including empty set',len(allowed),'largest',max(int(v).bit_count() for v in allowed))
