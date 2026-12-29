"""Integer one-bit certificates for the 21 individual claims and a duplicate-text audit.
Only the Python standard library is required. Run with assertions enabled.
"""
from collections import defaultdict
from itertools import product, combinations
from math import prod
from hashlib import sha256
from pathlib import Path
import csv
import sys

src=Path(sys.argv[1] if len(sys.argv)>1 else 'observations.csv')
assert sha256(src.read_bytes()).hexdigest()=='07bc79c3eebd18124261e3d19ea6327bc2ec3c2c0e10f3d5ca6b34e5763b0bb2'
tasks=defaultdict(lambda:defaultdict(list))
with src.open() as f:
    rows=csv.reader(f)
    next(rows)
    for row in rows:
        t,i,match,g,integer,missing,literal,sol,*v=map(int,row)
        if g or missing:continue
        panels={j for j,p in enumerate(combinations(range(6),3)) if all(v[h] for h in p)}
        tasks[t][sol].append(panels)
assert len(tasks)==295
U=set(range(20))

def counts(cols):
    return max(map(len,cols)),len(set.union(*cols))

def compositions(n,k):
    if k==1:
        yield n,
        return
    for a in range(n+1):
        for w in compositions(n-a,k-1):
            yield (a,*w)

def primal(keys,sets):
    # Complete every support with the panels where approval is impossible.
    # For a proposed prior w/sum(w), test the product form of Eq. (20).
    # Discard dominated supports in searching for a positive witness.
    maximal=[k for k in keys if not any(sets[k]<c for c in sets.values())]
    for total in range(1,9):
        for w in compositions(total,len(maximal)):
            p=[sum(w[j] for j,k in enumerate(maximal) if b in sets[k]) for b in U]
            if 2**20*prod(p)>=total**20:
                return {k:n for k,n in zip(maximal,w) if n}
    raise AssertionError('No small witness found. This would not prove infeasibility.')

vary_counts={}
vary_gains={}
passed=failed=0
for t,groups in tasks.items():
    # Work with sets for set.union, deduplicating repeated identical pass sets first.
    alternatives=[[set(x) for x in set(map(frozenset,g))] for g in groups.values()]
    variants={counts(row) for row in product(*alternatives)}
    if len(variants)>1:vary_counts[t]=sorted(variants)
    gains={b-a for a,b in variants}
    if len(gains)>1:vary_gains[t]=sorted(gains)
    f={k:group[0] for k,group in groups.items()}
    C=set.union(*f.values())
    if C in f.values():continue
    blocks={k:x|(U-C) for k,x in f.items()}
    if t!=220:
        prior=primal(list(blocks),blocks)
        assert 2**20*prod(sum(w for k,w in prior.items() if b in blocks[k]) for b in U)>=sum(prior.values())**20
        print(t,"integer weights by solution group",prior)
        passed+=1
    else:
        # For any prior, v dot z <= D. AM-GM implies product(z) <= (D/20)^20 / product(v).
        v=(14,28,28,14,21,21,14,84,28,28,28,28,14,12,28,28,84,28,28,12)
        D=max(sum(v[j] for j in A) for A in blocks.values())
        assert D==241 and 20**20*prod(v)>(2*D)**20
        print(t,"dual exclusion, maximum block weight",D)
        failed+=1
assert (passed,failed)==(20,1)
assert sorted(vary_counts)==[94,139,244,295] and sorted(vary_gains)==[94,244,295]
print('Certified individually at <=1 bit:',passed,'of',passed+failed)
print('Duplicate choices varying (Bind, Reuse) counts:',vary_counts)
print('Duplicate choices varying the gain:',vary_gains)

