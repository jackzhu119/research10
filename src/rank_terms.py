"""S141. An exact decomposition of the value of a known opposite pair.

For each ordered pair, let g in {+1,-1} be the true sign of the evaluated
slot, V its score and U the other slot's score. With H(0)=1/2, the success
indicator of the difference rule is H(g(V-U)). In a mixed-orientation run
replace U by a uniform observation from its slot conditional on label -g.
Average first over occurrences of each g and then over g. The result is
  1/2 [Pr(V+ > U-) + Pr(U+ > V-)],
counting ties by halves and using products of *empirical* marginals. No
probabilistic assumptions enter. A within-slot AUC uses that slot twice.
All-slot AUC in the balanced run is the corresponding weighted sum of the
four products. Its weights depend on the orientation frequencies.

Replacing the paired score by either conditioned class equally often
defines a blind random reference. Replacing the reference by the mean
of other pairs is a separate diagnostic. The four successive changes
telescope for any common set of weights. Neither donor replacement nor
the leave-pair-out midpoint is an online decoder. Comparison at the first
slot also requires a future observation. No drift attribution is assumed.
"""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from stats_common import describe,holm
from multisite_source import sha
from local_balance import segments
from order_evidence import decisions

def auc(a,b):
    a=np.asarray(a);b=np.asarray(b)
    rank=rankdata(np.r_[a,b])
    return (rank[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))

def breakdown(y,v,u):
    """Each row is oriented to the label y of v. u has the opposite label."""
    if not (len(y)==len(v)==len(u) and set(y)=={0,1} and np.isfinite([v,u]).all()):raise ValueError
    right=y==1
    g=y.astype(float)*2.-1.
    current=decisions(g*v)
    mid=(v+u)/2.
    centered=decisions(g*(v-(mid.sum()-mid)/(len(y)-1)))
    z=decisions(g[:,None]*(v[:,None]-u))
    opposite=(y[:,None]==y)
    matched=(z*opposite).sum(1)/opposite.sum(1)
    same=(z*~opposite).sum(1)/(~opposite).sum(1)
    empirical=0.5*(matched[right].mean()+matched[~right].mean())
    one=auc(v[right],u[right]);two=auc(u[~right],v[~right])
    a=auc(v[right],v[~right]);b=auc(u[~right],u[right])
    combined=auc(np.where(right,v,u),np.where(right,u,v))
    r=right.mean()
    assert abs(empirical-(one+two)/2)<1.e-12
    assert abs(combined-(r*r*one+(1-r)**2*two+r*(1-r)*(a+b)))<1.e-12
    blind=(matched+same)/2
    paired=decisions(g*(v-u))
    metrics=dict(single=current,midpoint=centered,blind=blind,opposite=matched,paired=paired,
                 baseline=centered-current,random_cost=blind-centered,class_gain=matched-blind,
                 proximity=paired-matched,net=paired-current)
    metrics.update({k:np.full(len(y),x) for k,x in [('rank',combined),('cross',empirical),
        ('slot_rank',a),('other_rank',b),('rank_discrepancy',empirical-combined),('same_rate',.5*(same[right].mean()+same[~right].mean()))]})
    return metrics

def align(y,groups):
    order=[];pure=0;violations=0;allpairs=0;tails=0
    for ix in groups:
        tails+=len(ix)%2
        f,s=ix[:len(ix)//2*2].reshape(-1,2).T
        allpairs+=len(f)
        ok=y[f]!=y[s]
        violations+=int((~ok).sum());f=f[ok];s=s[ok]
        if len(np.unique(y[s]))<2:
            pure+=len(f);continue
        order.append((f,s))
    n=sum(len(f) for f,s in order)
    assert n+pure+violations==allpairs
    return order,dict(records=len(y),tails=tails,pairs=allpairs,violations=violations,pure=pure,used=n,eligible=int(n>0))

def person(y,s,order,slot):
    seq=[];rows=[]
    for i,j in order:
        v,u=(j,i) if slot=='second' else (i,j)
        seq.append(y[v]);rows.append(breakdown(y[v],s[v],s[u]))
    key=np.concatenate(seq)
    w=np.where(key==0,.5/(key==0).sum(),.5/(key==1).sum())
    out={k:100*(w@np.concatenate([r[k] for r in rows])) for k in rows[0]}
    out['identity']=abs(out['net']-sum(out[k] for k in ('baseline','random_cost','class_gain','proximity')))
    if out['identity']>1.e-10:raise ArithmeticError
    return out

def margins(base,only=None):
    d=pd.read_csv(base/'receipts.csv')
    if d.duplicated(['dataset','person']).any():raise ValueError('Duplicate key')
    for r in d.itertuples():
        if only is not None and r.dataset not in only:continue
        f=base/r.file
        assert sha(f)==r.sha256 and f.stat().st_size==r.bytes
        with np.load(f,allow_pickle=False) as z:
            yield r.dataset,r.person,{k:z[k] for k in z.files if k not in ('wave','cov','x')}

def run(wide,narrow,dest):
    trio={(d,p):v for d,p,v in margins(narrow,['PhysioNet','Pan','ZJU','HUST'])}
    rows=[];audit=[]
    for d,p,v in margins(wide):
        a=trio[d,p]
        for name in ('y','run','visit','event'):np.testing.assert_array_equal(a[name],v[name])
        y=v['y'];order,counts=align(y,segments(v,'run'))
        audit.append(dict(dataset=d,person=p,**counts))
        if not order:continue
        methods={key:v['scores'][:,:,-1,j] for j,key in enumerate(v['heads'])}
        methods['core']=a['score'][None]
        for head,q in methods.items():
            for fold,s in enumerate(q):
                for slot in ('first','second'):
                    rows.append(dict(dataset=d,person=p,head=head,slot=slot,fold=fold,**person(y,s,order,slot)))
    dest.mkdir(exist_ok=True,parents=True)
    z=pd.DataFrame(audit).drop(columns='person').groupby('dataset').sum()
    z.to_csv(dest/'support.csv')
    t=pd.DataFrame(rows)
    keys=['dataset','head','slot']
    x=t.drop(columns='fold').groupby(keys+['person']).mean()
    summary=x.groupby(level=keys).mean()
    summary['max_error']=t.groupby(keys).identity.max()
    summary.drop(columns='identity').to_csv(dest/'decomposition.csv')
    eff=[]
    for (ds,head,slot),g in x.groupby(level=keys):
        for k in ['baseline','random_cost','class_gain','proximity','net','rank_discrepancy']:
            primary=ds in ('PhysioNet','ZJU') and head=='ea_mdm' and slot=='second' and k in ('class_gain','proximity')
            eff.append(dict(dataset=ds,head=head,slot=slot,term=k,primary=primary,**describe(g[k])))
    effects=pd.DataFrame(eff)
    assert effects.primary.sum()==4
    effects.loc[effects.primary,'holm']=holm(effects.loc[effects.primary,'p'])
    effects.to_csv(dest/'effects.csv',index=False)
    print(z.to_string())
    print(summary.xs(('ea_mdm','second'),level=['head','slot']).round(3).to_string())
    print(effects[effects.primary][['dataset','term','n','estimate','lo','hi','positive','negative','holm']].to_string(index=False))

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
