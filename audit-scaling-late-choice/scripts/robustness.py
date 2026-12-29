"""Optional sensitivity of channel comparisons to changing duplicate selection."""
import shared_signal as m
from duplicate_check import passing,groups,product
from itertools import combinations
variants={}
for i,s in groups.items():
    avail=[set(map(passing,v)) for v in s.values()]
    families=set()
    for cols in product(*avail):
        c=m.union(cols)
        if c in cols:
            families.add(())
        else:
            families.add(tuple(sorted(u|(m.allrows^c) for u in m.maximal(cols))))
    if len(families)>1:variants[i]=sorted(families)
    else:assert tuple(sorted(m.pass_or_free.get(i,()))) in families
print('All tasks whose compatible output sets vary',list(variants))
assert set(variants)=={94,244,295}
for changed in product(*variants.values()):
    fam=m.pass_or_free.copy()
    for i,values in zip(variants,changed):
        if values: fam[i]=values
        else: fam.pop(i,None)
    pos=[i for i in m.order if i in fam]
    num=sum(m.feasible_family(tuple(fam[i]))[0] for i in pos)
    best=0
    def walk(start,dep,blocks):
        global best
        best=max(best,dep)
        for j in range(start,len(pos)):
            if len(pos)-j+dep<=best:break
            alt=tuple(sorted(m.maximal(x&y for x in blocks for y in fam[pos[j]])))
            if m.feasible_family(alt)[0]:walk(j+1,dep+1,alt)
    walk(0,0,[m.allrows])
    print('Variant',tuple(variants[t].index(q) for t,q in zip(variants,changed)), 'positive claims',len(pos),'individually saturated',num,'simultaneously saturated',best)
