"""Sensitivity to which evaluation of an identical support text is retained."""
from collections import defaultdict
from itertools import combinations,product
import hashlib,csv
from pathlib import Path
assert hashlib.sha256(Path('observations.csv').read_bytes()).hexdigest()=='07bc79c3eebd18124261e3d19ea6327bc2ec3c2c0e10f3d5ca6b34e5763b0bb2'
panels=list(combinations(range(6),3))
groups=defaultdict(lambda:defaultdict(list))
bad={}
for row in list(csv.reader(open('observations.csv')))[1:]:
    t,i,ok,g,strict,miss,l,u,*v=map(int,row)
    if g or miss: continue
    groups[t][u].append(tuple(v))
    bad[t]=1-ok
def passing(v):
    return sum(1<<k for k,p in enumerate(panels) if all(v[j] for j in p))
def gain(cols):
    cover=0
    for m in cols:cover|=m
    return cover.bit_count()-max(x.bit_count() for x in cols)
print('Identical-text groups with multiple vote vectors',sum(len(set(u))>1 for s in groups.values() for u in s.values()))
print('Claims with such groups',sum(any(len(set(u))>1 for u in s.values()) for s in groups.values()))
rows=[]
for t,s in groups.items():
    choices=[set(map(passing,v)) for v in s.values()]
    gains=[gain(x) for x in product(*choices)]
    first=gain([passing(v[0]) for v in s.values()])
    last=gain([passing(v[-1]) for v in s.values()])
    rows.append([t,bad[t],first,last,min(gains),max(gains)])
    if min(gains)!=max(gains):print('Variable gain',rows[-1])
with open('duplicates.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['claim','mismatch','first','last','min','max'])
    w.writerows(rows)
for a in [0,1]:
    part=[r for r in rows if r[1]==a]
    print('Mismatch indicator',a, 'n',len(part))
    for j,k in enumerate(['first','last','min','max'],2):
        print(k,'strict gains',sum(r[j]>0 for r in part),'added panels',sum(r[j] for r in part),'gain pp',5*sum(r[j] for r in part)/len(part))
