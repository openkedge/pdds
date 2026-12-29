"""Check the one-bit comparison with a single common panel-to-signal rule.

Use the numeric MAV archive from the manuscript. A common cue can depend on
the panel but is conditionally independent of the task given the panel.
The support decoder knows the task and the pass matrix. No model traffic.
"""
from itertools import combinations
from collections import defaultdict
from pathlib import Path
import csv, hashlib, math
import numpy as np
from scipy.optimize import minimize

src=Path('observations.csv')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='07bc79c3eebd18124261e3d19ea6327bc2ec3c2c0e10f3d5ca6b34e5763b0bb2'
rosters=list(combinations(range(6),3))
P=len(rosters)
allrows=(1<<P)-1
tasks=defaultdict(dict)
elig=0
seen=0
label={}
with src.open() as f:
    for row in csv.DictReader(f):
        t,i,m,g,strict,miss,l,u,*vote=map(int,row.values())
        seen+=1
        if miss or g!=0: continue
        elig+=1
        label[t]=1-m
        tasks[t].setdefault(u,sum(1<<k for k,p in enumerate(rosters) if all(vote[j] for j in p)))
print('archive rows, same-answer rows, deduplicated supports, claims', seen,elig,sum(map(len,tasks.values())),len(tasks))
assert (seen,elig,sum(map(len,tasks.values())),len(tasks))==(4800,2822,2545,295)
def maximal(ms):
    ms=sorted(set(ms),key=lambda a:-a.bit_count())
    ret=[]
    for m in ms:
        if not any(m|x==x for x in ret): ret.append(m)
    return ret
def union(ms):
    r=0
    for m in ms:r|=m
    return r
def saturate(ms):
    # Solve minimum average information over signals supported on masks in ms.
    # A covered row can use an output only if the corresponding bit is 1.
    assert union(ms)==allrows
    F=np.asarray([[(m>>j)&1 for m in ms] for j in range(P)],dtype=float)
    if len(ms)==1:return 0.,0.
    def f(r):return -np.log2(np.maximum(F@r,1e-100)).mean()
    def grad(r):return -F.T@(1./np.maximum(F@r,1e-100))/(P*np.log(2.))
    opt=minimize(f,np.full(len(ms),1./len(ms)),jac=grad,method='SLSQP',
                 constraints={'type':'eq','fun':lambda x:x.sum()-1,'jac':lambda x:np.ones_like(x)},
                 bounds=[(0.,1.)]*len(ms),options={'ftol':1e-14,'maxiter':3000})
    assert opt.success
    r=np.maximum(opt.x,0.)
    r/=r.sum()
    p=F@r
    assert min(p)>0
    g=grad(r)
    # Any convex combination has gradient product no smaller than min gradient.
    lo=f(r)-(g@r-g.min())
    hi=f(r)
    assert hi-lo<5e-6
    return lo,hi
def common(names):
    # A symbol may pool draws on which a given task has no possible approval.
    # Intersect admissible sets across tasks, discarding subsets at every stage.
    masks=[allrows]
    for i in names:
        masks=maximal([m&t for m in masks for t in pass_or_free[i]])
    lo,hi=saturate(masks)
    sizes=[x.bit_count() for x in masks]
    print('common channel',len(names),'claims, maximal admissible blocks',len(masks),'largest',max(sizes),'bits interval',lo,hi)
    return masks
pass_or_free={}
per_task=[]
for t,vs in tasks.items():
    ms=maximal(vs.values())
    u=union(ms)
    fixed=max(q.bit_count() for q in ms)
    inc=u.bit_count()-fixed
    if inc==0:continue
    pass_or_free[t]=[x|(allrows^u) for x in ms]
    lo,hi=saturate(pass_or_free[t])
    nsel=next(s for s in range(1,len(ms)+1) if any(union(c)==u for c in combinations(ms,s)))
    two=max((x|y).bit_count() for x in ms for y in ms)
    per_task.append(dict(task=t,mismatch=label[t],gain=inc,bind=fixed,reuse=u.bit_count(),
                         optimal_binary=two,min_symbols=nsel,sat_lower_bits=lo,sat_upper_bits=hi))
ids=[z['task'] for z in per_task]
small=[z['task'] for z in per_task if z['sat_upper_bits']<=1]
assert len(ids)==21 and set(ids)-set(small)=={220}
print('Number saturated individually by binary alphabet, aggregate extra panels',sum(x['min_symbols']<=2 for x in per_task),sum(x['optimal_binary']-x['bind'] for x in per_task))
for name,group in [('all',ids),('20',small),('bad',[i for i in ids if label[i]]),('good',[i for i in ids if not label[i]])]:
    print(name)
    masks=common(group)
    if name=='20':
        Path('maximal_blocks.csv').write_text('panel_indices_0_based\n'+''.join(' '.join(str(j) for j in range(P) if (x>>j)&1)+'\n' for x in masks))
with open('task_costs.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(per_task[0]));w.writeheader();w.writerows(per_task)

# Every binary cue can use a deterministic response. Optimizing any average
# or reaching perfect gains for specified tasks admits deterministic encoding.
# Test every partition up to symbol exchange, with panel 19 fixed in cell 0.
def score_masks(z):
    layers=[]
    for i in ids:
        cols=maximal(tasks[i].values())
        best=max(m.bit_count() for m in cols)
        val0=np.maximum.reduce([np.bitwise_count((allrows^z)&m) for m in cols])
        val1=np.maximum.reduce([np.bitwise_count(z&m) for m in cols])
        layers.append(val0+val1-best)
    return np.array(layers)
z=np.arange(1<<(P-1),dtype=np.uint32)
g=score_masks(z)
gmax=np.array([q['gain'] for q in per_task])
assert (g.max(axis=1)==[q['optimal_binary']-q['bind'] for q in per_task]).all()
print('binary common cue, max gained panels',g.sum(axis=0).max(),'of',gmax.sum(),'max number saturating',(g==gmax[:,None]).sum(axis=0).max())
zroles=np.array([sum(1<<j for j,p in enumerate(rosters) if role in p) for role in range(6)],dtype=np.uint32)
a=score_masks(zroles)
print('shared role 1-6, gains',a.sum(axis=0),'number saturating',(a==gmax[:,None]).sum(axis=0))
print('best separately chosen role, gains',a.max(axis=1).sum(), 'number saturating',(a.max(axis=1)==gmax).sum())

# An independent exhaustive scan of masked panel subsets for the 20 tasks.
# A block is usable if each task has one support passing ALL its covered rows there.
subsets=np.arange(1<<P,dtype=np.uint32)
keep=subsets
for i in reversed(small):
    keep=keep[np.logical_or.reduce([(keep & (allrows^m))==0 for m in pass_or_free[i]])]
print('nonempty compatible subsets',len(keep)-1,'largest size',np.bitwise_count(keep).max())
assert np.bitwise_count(keep).max()==4 and len(maximal([int(x) for x in keep]))==25

# Optimize the number of simultaneously saturated tasks at one bit, using
# monotonicity and exact rational threshold comparisons for pruning.
import json
from functools import lru_cache
@lru_cache(None)
def feasible_family(ms):
    A=np.asarray([[(m>>j)&1 for m in ms] for j in range(P)],dtype=float)
    r=np.ones(len(ms))/len(ms)
    for k in range(20001):
        z=A@r
        g=(1./z)@A/P
        v=np.prod(z)*(1<<P)
        if v>1+1e-8 or v*g.max()**P<1-1e-8 or k in [0,100,500,5000,20000]:
            # Round weights to a simplex point with rational entries and check
            # the witness (upper) or AM-GM tangent (lower) by exact arithmetic.
            if k in [500,5000,20000]:
                # An optimum exactly at one bit may require zero weights.
                for denom in range(1,201):
                    w=[int(round(float(x)*denom)) for x in r]
                    if sum(w) and math.prod(sum(wei for m,wei in zip(ms,w) if m>>j&1) for j in range(P))*(1<<P)>=sum(w)**P:
                        return True,w
            w=[int(round(float(x)*10**11)) for x in r]
            n=sum(w)
            zs=[sum(wei for m,wei in zip(ms,w) if m>>j & 1) for j in range(P)]
            if min(zs)>0:
                prod=math.prod(zs)
                if prod*(1<<P)>=n**P: return True,w
                # With z_j=zs_j/n, any attainable y obeys
                # prod(y) <= prod(z)*[max_m sum_{j in m} 1/z_j / P]^P.
                hi=max(sum(prod//zs[j] for j in range(P) if m>>j&1) for m in ms)
                if hi**P*(1<<P)<prod**(P-1)*P**P:return False,zs
        r*=g
    print('near boundary',ms,v,g.max())
    raise ArithmeticError('unresolved one-bit decision')
order=sorted(ids,key=lambda t:next(z['sat_lower_bits'] for z in per_task if z['task']==t),reverse=True)
best=()
proof={"excluded":[],"feasible":{}}
def dfs(chosen,rest,blocks):
    global best
    if len(chosen)>len(best):best=chosen
    for j,i in enumerate(rest):
        if len(chosen)+len(rest)-j<=len(best):break
        ms=tuple(sorted(maximal([m&x for m in blocks for x in pass_or_free[i]])))
        yes,w=feasible_family(ms)
        group=chosen+(i,)
        if yes:
            if len(group)>len(best):proof["feasible"]=dict(ids=list(group),masks=list(ms),weights=w)
            dfs(group,rest[j+1:],ms)
        else:
            # Positive integers approximate the supporting functional. It is
            # enough that sum(y_b)<=1 on every block and prod(y_b)>(2/P)^P.
            v=[max(1,10**22//s) for s in w]
            bound=max(sum(v[j] for j in range(P) if m>>j & 1) for m in ms)
            assert math.prod(v)*P**P>(2*bound)**P
            proof["excluded"].append(dict(ids=list(group),dual=v,bound=bound))
dfs((),order,[allrows])
print('maximum simultaneously saturated claims at common one-bit mutual information',len(best),'one maximizing set',best)
common(best)
print('subset cache',feasible_family.cache_info())

Path("certificates.json").write_text(json.dumps(proof,indent=1)+"\n")
