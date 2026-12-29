"""Independent checks for The Cost of Late Choice, using the numerical MAV archive.
Python 3.10+, NumPy and SciPy. Usage: python replay_review.py [observations.csv]
Produces saturation.csv and writes a text summary to stdout. No model calls.
"""
import csv, hashlib, itertools, sys, json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import minimize, brentq

path = Path(sys.argv[1] if len(sys.argv)>1 else 'observations.csv')
assert hashlib.sha256(path.read_bytes()).hexdigest() == '07bc79c3eebd18124261e3d19ea6327bc2ec3c2c0e10f3d5ca6b34e5763b0bb2'
print('numpy', np.__version__, 'scipy', scipy.__version__)
tasks=defaultdict(list)
with path.open() as fp:
    for row in csv.DictReader(fp):
        t,i,m,g,im,missing,l,u,*v=map(int,row.values())
        assert i==len(tasks[t]) and len(v)==6
        tasks[t].append((g,missing,1-m,u,i,np.array(v)))
assert len(tasks)==300 and all(len(v)==16 for v in tasks.values())
panels=np.array(list(itertools.combinations(range(6),3)))
log2=np.log(2.)

def frontier(F, inverse_tilt):
    # Minimize -mean(log(delta+(1-delta)*F@r)) on covered rows.
    # delta=exp(-t). The case delta=0 gives the saturation cost.
    A=F[F.any(axis=1)]
    if not len(A): return 0.,0.,0.,np.zeros(0)
    # Only inclusion-maximal, distinct pass sets matter at every positive tilt.
    C=np.unique(A,axis=1)
    keep=[j for j,c in enumerate(C.T) if not np.any(np.all(C[:,np.arange(C.shape[1])!=j]>=c[:,None],axis=0))]
    C=C[:,keep].astype(float)
    h=C.shape[1]
    if h==1: return 0.,len(A)/20,0.,np.ones(1)
    D=inverse_tilt+(1-inverse_tilt)*C
    def fun(w): return -np.log(np.maximum(D@w,1e-60)).sum()/20
    def grad(w): return -D.T@(1/np.maximum(D@w,1e-60))/20
    result=minimize(fun,np.ones(h)/h,jac=grad,method='SLSQP',bounds=[(0.,1.)]*h,
            constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(h)},
            options={'ftol':1e-14,'maxiter':1000})
    assert result.success,result.message
    w=result.x/result.x.sum()
    # For a convex differentiable minimum on the simplex, value minus optimum
    # is bounded by max_v <gradient,w-v>. Report that gap in bits.
    gap=(grad(w)@w-grad(w).min())/log2
    assert gap<1e-6 and min(D@w)>0
    if not inverse_tilt: return fun(w)/log2,len(A)/20,gap,w
    p=((C@w)/(D@w)).sum()/20
    info=(fun(w)+np.log(inverse_tilt)*(len(A)/20-p))/log2
    return info,p,gap,w

def analyze220(F,ids):
    H=F[:,[ids.index(j) for j in (9,15,0)]]
    assert all(any((c<=y).all() for y in H.T) for c in F.T)
    print('Task 220 multiplicities in column order 9,15,0',dict(Counter(''.join(map(str,r)) for r in H)))
    w=(4-np.sqrt(2))/6
    r=np.array([w,w,1-2*w])
    Z=H@r
    covered=Z>0
    I=-np.log2(Z[covered]).sum()/20
    assert np.allclose(H[covered].T@(1/Z[covered]),18.)
    # Check the induced MI directly. Rows with no approving support sample r.
    Q=np.tile(r,(20,1))
    Q[covered]=H[covered]*r/Z[covered,None]
    assert np.allclose(Q.mean(axis=0),r)
    idx=Q>0
    assert abs((Q[idx]*np.log2((Q/r)[idx])).sum()/20-I)<1e-12
    assert abs(frontier(F,0)[0]-I)<1e-10
    print('Task 220 saturated weights', r, 'minimum bits',I)
    print('Task 220 best two-column approval',max(np.maximum(a,b).mean() for a,b in itertools.combinations(F.T,2)))
    # Solve the Gibbs dual at I=1 bit. SLSQP computes candidate marginal.
    def at_t(t):
        delta=np.exp(-t)
        # The three columns are maximal. Symmetry gives r=(x,x,1-2x).
        # The concave log partition function has a scalar derivative root here.
        def slope(x):
            z=H@np.array([x,x,1-2*x])
            return ((H@np.array([1.,1.,-2.]))/(delta+(1-delta)*z)).sum()
        x=brentq(slope,0,.5,xtol=1e-15)
        r=np.array([x,x,1-2*x])
        W=delta+(1-delta)*H
        den=W@r
        Q=(W*r)/den[:,None]
        actual=(Q*np.log2(Q/Q.mean(axis=0))).sum()/20
        a=(Q*H).sum()/20
        # A tangent gives an upper bound on the maximum log partition.
        grad_max=(((delta+(1-delta)*F)/den[:,None]).mean(axis=0)).max()
        upper=(log2+t+np.log(den).mean()+max(0.,grad_max-1))/t
        assert np.allclose(Q.mean(axis=0),r,rtol=0,atol=1e-12)
        return actual,a,upper
    t=brentq(lambda z:at_t(z)[0]-1.,5.,10.,xtol=1e-14)
    actual,a,upper=at_t(t-1e-9)
    assert actual<1 and 0<=upper-a<1e-9
    assert abs(frontier(F,np.exp(-t))[1]-a)<1e-7
    print('Task 220 tailored signal at one bit. Numerical tilt, feasible MI, pass, dual upper',t,actual,a,upper)
    cues=[float(sum(F[(panels==j).any(axis=1)==s].sum(axis=0).max() for s in (False,True))/20) for j in range(6)]
    print('Fixed membership cues in role order',cues)
    task220=dict(blind=float(F.mean(axis=0).max()),random_role=float(np.mean(cues)),best_role=max(cues),
                 tailored_one_bit=float(a),full=float(F.max(axis=1).mean()),saturation_bits=float(I))
    Path("task220.json").write_text(json.dumps(task220,indent=2)+'\n')
    
out=[]
allgroups=[]
for t,T in sorted(tasks.items()):
    groups=defaultdict(dict)
    for g,missing,bad,u,i,v in T:
        if not missing: groups[g].setdefault(u,(bad,i,v))
    for g,G in groups.items():
        bads,ids,votes=zip(*G.values())
        assert len(set(bads))==1
        bad=bads[0]
        V=np.array(votes)
        scores=V[:,panels].sum(axis=2).T
        F=(scores==3).astype(int)
        bind=F.sum(axis=0).max()
        reuse=F.max(axis=1).sum()
        redraw=F.sum(axis=0)[scores.argmax(axis=1)].sum()/20
        assert redraw<=bind<=reuse
        allgroups.append([bad,1/len(groups),bind/20,reuse/20,redraw/20])
        if T[0][1] or g!=T[0][0]: continue
        if t==220: analyze220(F,ids)
        bits,pass_prob,gap,_=frontier(F,0.)
        assert abs(pass_prob-reuse/20)<1e-12 and ((reuse>bind)==(bits>1e-7))
        out.append(dict(task=t,raw_mismatch=bad,bind_panels=bind,reuse_panels=reuse,extra_panels=reuse-bind,
                        expected_redraw_panels=redraw,min_bits=bits,convex_gap_bits=max(gap,0)))
with open('saturation.csv','w',newline='') as fp:
    writer=csv.DictWriter(fp,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
X=np.array(allgroups)
assert X.shape==(1389,5) and X[:,0].sum()==1136 and len(out)==295
badgroups=X[X[:,0]==1]
print('All groups raw mismatch Bind, Reuse, Redraw. Percentages')
for name,w in [('equal across tasks then groups',badgroups[:,1]),('equal across groups',np.ones(len(badgroups)))]:
    print(name,np.average(badgroups[:,2:],axis=0,weights=w)*100)
sel=[v['min_bits'] for v in out if v['extra_panels']>0]
print('Strict gains',len(sel),'saturation bits, min, median, max',np.percentile(sel,[0,50,100]),'largest gap bits',max(v['convex_gap_bits'] for v in out))
B=np.array([v['raw_mismatch'] for v in out])
G=np.array([v['extra_panels'] for v in out])/20
f=np.array([v['bind_panels'] for v in out])/20
r=f+G
print('Approvals for mismatches then matches, counts over 20 panels')
for val in (1,0):
    mask=B==val
    print(val, mask.sum(), np.round([f[mask].sum()*20,r[mask].sum()*20]),'gain pp',100*G[mask].mean())
# All comparisons resample the same eligible tasks with replacement.
Y=np.stack([B,1-B,B*G,(1-B)*G,f,r,B*f,B*r],axis=1)
def contrasts(totals):
    n1,n0,g1,g0,fb,rr,bf,br=totals.T
    return np.stack([g1/n1,g0/n0,g1/n1-g0/n0,br/rr-bf/fb],axis=-1)*100
rng=np.random.default_rng(20261228)
sample=np.vstack([contrasts(rng.multinomial(len(Y),[1/len(Y)]*len(Y),500)@Y) for _ in range(40)])
print('Paired effects in pp. Raw mismatch gain, match gain, difference, change in mismatch among passes')
print(contrasts(Y.sum(axis=0)))
print('Paired task bootstrap percentile intervals, 20000 resamples, seed 20261228')
print(np.percentile(sample,[2.5,97.5],axis=0))
print('Strict gains saturating at <= 1 bit',sum(x<=1 for x in sel),'of',len(sel))
print('Mean minimum bits over ALL tasks conditional on task identity',sum(sel)/len(out))
