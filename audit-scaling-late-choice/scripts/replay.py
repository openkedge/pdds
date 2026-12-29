"""Same-claim selector experiment from the archived six-verifier matrix."""
import csv, hashlib, math, itertools as it, collections
from pathlib import Path
import numpy as np
from functools import lru_cache
from statistics import mean
def check(f,h):assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
check('observations.csv','07bc79c3eebd18124261e3d19ea6327bc2ec3c2c0e10f3d5ca6b34e5763b0bb2')
check('equivalences.csv','ccde613d5ac439e68417df18f77a433e54c42427f51fc195726850b63d99abd9')
E={(int(x['task']),int(x['answer_group'])) for x in csv.DictReader(open('equivalences.csv'))}
R=collections.defaultdict(list)
for z in csv.DictReader(open('observations.csv')):
    t,i,m,g,im,missing,l,u,*v=map(int,z.values())
    assert len(v)==6 and i==len(R[t]) and not(im and (m or (t,g) in E))
    R[t].append(dict(t=t,i=i,g=g,sol=u,miss=missing,raw=1-m,sens=int(not (m or (t,g) in E)),inte=im,
                     y=sum(b<<j for j,b in enumerate(v))))
assert len(E)==27 and len(R)==300 and all(len(x)==16 for x in R.values())
def save(name,rows):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@lru_cache(None)
def calc(cols,b):
    # Each support is a bit mask of the six verifier endorsements.
    panels=[j for j in range(64) if j.bit_count()==b]
    fixed=max(range(len(cols)),key=lambda i:cols[i].bit_count())
    f=cols[fixed]
    times=len(panels)
    picked=[max(range(len(cols)),key=lambda i:(cols[i]&j).bit_count()) for j in panels]
    sel=[cols[i] for i in picked]
    full=lambda c: math.comb(c.bit_count(),b)/times
    et=lambda c:c.bit_count()/6
    passB=lambda c,j:int(c&j==j)
    m=full(f)
    late=mean(passB(c,j) for c,j in zip(sel,panels))
    fresh=mean(full(c) for c in sel)
    # Independent identity using distinct pass sets only.
    sets=[{j for j in panels if passB(c,j)} for c in set(cols)]
    assert abs(max(map(len,sets))/times-m)<1e-10 and abs(len(set.union(*sets))/times-late)<1e-10
    assert fresh<=m+1e-12 and m<=late+1e-12
    assert all(passB(c,j)>=passB(f,j) for c,j in zip(sel,panels))
    return dict(fixed=m,reuse=late,redraw=fresh,
        disjoint=mean(passB(c,63^j) for c,j in zip(sel,panels)) if b==3 else 0.,
        changed=mean(int(x!=fixed) for x in picked),
        fixscore=et(f),latescore=mean((c&j).bit_count()/b for c,j in zip(sel,panels)),
        freshscore=mean(et(c) for c in sel),nsol=len(cols),patterns=len(set(cols)), 
        distinct=len(set(map(frozenset,sets))),strict=int(late>m+1e-12))
def groups(T,mode,k=16,b=3):
    gs=collections.defaultdict(list)
    for x in T[:k]:
        if x['miss']:continue
        if mode=='first' and (T[0]['miss'] or x['g']!=T[0]['g']):continue
        if any(y['sol']==x['sol'] for y in gs[x['g']]):continue
        gs[x['g']].append(x)
    for g,A in gs.items():
        assert len({(x['raw'],x['sens'],x['inte']) for x in A})==1
        w=1/len(gs)
        yield dict(task=T[0]['t'],group=g,w=w,raw=A[0]['raw'],sens=A[0]['sens'],inte=A[0]['inte'],
            **calc(tuple(x['y'] for x in A),b))
def get(mode,k=16,b=3):
    return [z for T in R.values() for z in groups(T,mode,k,b)]
def summary(M,label):
    def av(col,test=lambda x:True):
        return sum(x['w']*x[col] for x in M if test(x))/sum(x['w'] for x in M if test(x))
    allw=sum(x['w'] for x in M)
    out=dict(tasks=len({x['task'] for x in M}),claims=len(M),mismatch=av(label),multi=sum(x['w'] for x in M if x['nsol']>1)/allw,
        varied=sum(x['w'] for x in M if x['patterns']>1)/allw,strict=av('strict'),strict_bad=sum(x['w']*x['strict']*x[label] for x in M)/allw,switch=av('changed'))
    for col in ['fixed','reuse','redraw','disjoint','fixscore','latescore','freshscore']:
        out[col]=av(col)
        out[col+'_bad']=av(col,lambda x:x[label])
        out[col+'_other']=av(col,lambda x:not x[label])
        out[col+'_error_freq']=out[col+'_bad']*av(label)
        out[col+'_risk']=out[col+'_error_freq']/out[col] if out[col] else float('nan')
    return out
def boot(M,label,mode,rng):
    # Cluster resampling over eligible task IDs. Reuse the same sample weights for all arms.
    ts=sorted(set(x['task'] for x in M));ix={t:i for i,t in enumerate(ts)}
    buf=np.zeros((len(ts),7))
    for x in M:
        u=x[label]
        buf[ix[x['task']]]+=x['w']*np.array([u,x['fixed'],x['reuse'],x['redraw'],x['fixed']*u,x['reuse']*u,x['redraw']*u])
    def contrasts(a):
        u,f,r,y,bf,br,by=a.T
        return np.array([r-f,r-y,br-bf,br-by,(br-bf)/u,(br-by)/u,br/r-bf/f,br/r-by/y,(r-f-br+bf)/(1-u)]).T
    point=contrasts(buf.mean(axis=0,keepdims=True))[0]
    sam=np.vstack([contrasts(rng.multinomial(len(ts),np.ones(len(ts))/len(ts),size=500)@buf/len(ts)) for _ in range(40)])
    lo,hi=np.percentile(sam,[2.5,97.5],axis=0)
    for j,name in enumerate(('pass_diff_fixed','pass_diff_redraw','joint_diff_fixed','joint_diff_redraw','mismatch_diff_fixed','mismatch_diff_redraw','risk_diff_fixed','risk_diff_redraw','other_diff_fixed')):
        yield dict(mode=mode,label=label,contrast=name,estimate=point[j],low=lo[j],high=hi[j])
def main():
    rows=[];ci=[];rng=np.random.default_rng(20261228)
    for mode in ['first','all']:
        M=get(mode);save('claims_'+mode+'.csv',M)
        print(mode,'tasks',len(set(x['task'] for x in M)),'groups',len(M),'multi, varied, strictly larger',*[sum(x[col]>cut for x in M) for col,cut in [('nsol',1),('patterns',1),('strict',0)]])
        for label in ['raw','sens','inte']:
            s=summary(M,label)
            print(label, 'bad claims',sum(x[label] for x in M),'strict among bad',sum(x[label]*x['strict'] for x in M),'total bad weight',round(s['mismatch']*s['tasks'],3))
            print('per bad',*[round(s[f+'_bad']*100,4) for f in ['fixed','reuse','redraw','disjoint']],'per approved',*[round(s[f+'_risk']*100,4) for f in ['fixed','reuse','redraw','disjoint']])
            ci.extend(boot(M,label,mode,rng))
        for b in range(1,6):
            for k in [1,2,4,8,16]:
                X=get(mode,k,b)
                for l in ['raw','sens','inte']:
                    s=summary(X,l)
                    for col in list(s):
                        if b!=3 and col.startswith('disjoint'):s[col]=''
                    rows.append(dict(mode=mode,b=b,k=k,label=l,**s))
    save('grid.csv',rows);save('intervals.csv',ci)
    print('ordered policies: best fixed, reuse, independent roster redraw, complement')
    for s in ci:
        if s['label']=='sens':print(s['mode'],s['contrast'],*[round(s[c]*100,3) for c in ('estimate','low','high')])
if __name__=='__main__':main()
