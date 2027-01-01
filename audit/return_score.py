"""S739. Recipient-paired scoring only after sealing all predictions."""
import numpy as np,pandas as pd
from scipy.stats import binomtest
from first_order import ROOT,BASE,tab
from return_forecast import GROUPS,SHIN,path,verify,HEADS,triples,target,prefix,save,digest
from quiet_risk import brier,rates
from return_risk import changes,permute_changes
from rest_compare import holm

OUT=BASE/'s739results'
EPS=1e-12


def truth(g):
    if g==SHIN:
        prefix.verify(True)
        return [tuple(prefix.truth(i))for i in prefix.IDS]
    return [(target(b),target(c))for a,b,c in triples(g)]


def inputs(g):
    with np.load(path(g))as t:q=dict(t)
    assert list(q['heads'])==list(HEADS)
    y=truth(g)
    np.testing.assert_array_equal(q['n'],[[len(a),len(b)]for a,b in y])
    err=[];offset=0
    for dates in y:
        e=[]
        for z in dates:
            s=q['task'][:,offset:offset+len(z)]
            e.append(np.stack([rates(z,r>0)for r in s]))
            offset+=len(z)
        err.append(e)
    assert offset==q['task'].shape[1]
    e=np.stack(err)
    assert q['risk'].shape==e.shape==(len(y),2,2,2)
    return q,e


def describe(t,ix):
    assert t.ndim==1 and len(t)==ix.shape[1]
    lo,hi=np.quantile(t[ix].mean(1),[.025,.975])
    w,l=int((t>=EPS).sum()),int((t<=-EPS).sum())
    return dict(n=len(t),mean=t.mean(),lo=lo,hi=hi,better=w,worse=l,tied=len(t)-w-l,
                p_sign=binomtest(w,w+l).pvalue if w+l else 1.)


def components(x,y):
    """Separate average error level from half the cue-specific gap."""
    assert x.shape==y.shape and x.shape[-1]==2
    return x.mean(-1)*y.mean(-1),np.diff(x,axis=-1)[...,0]*np.diff(y,axis=-1)[...,0]/4


def run(g,tests,details,mechanism,checks,receipts):
    q,e=inputs(g)
    p=q['risk']
    r=changes(p,e)
    dp,de=r['dp'],r['de']
    level,gap=components(dp,de)
    indiv_l,indiv_g=components(dp-dp.mean(0),de-de.mean(0))
    r['outside']=brier(q['donor'],e[:,1])
    np.testing.assert_allclose(level+gap,r['product'].mean(-1),atol=1e-14,rtol=0)
    np.testing.assert_allclose(indiv_l+indiv_g,r['individual'].mean(-1),atol=1e-14,rtol=0)
    rng=np.random.default_rng(739)
    n=len(e);ix=rng.integers(n,size=(20000,n))
    for a,b in [('fresh','stored'),('updated','known'),('fresh','known'),('fresh','outside')]:
        z=r[b]-r[a]
        pr=dict(panel=g,method=a,control=b,events=int(q['n'][:,1].sum()),
                loss=r[a].mean(),baseline=r[b].mean(),**describe(z.mean((1,2)),ix))
        if b=='stored'or a=='updated':tests.append(pr)
        else:checks.append(pr)
    for h,sl in zip((*HEADS,'both'),(slice(1),slice(1,2),slice(2))):
        def mean(x):
            return float(x[:,sl].mean())
        d=dp[:,sl];z=de[:,sl]
        active=(abs(d)>=EPS)&(abs(z)>=EPS)
        details.append(dict(panel=g,head=h,people=n,earlier_task_error=mean(e[:,0]),
                later_task_error=mean(e[:,1]),risk_movement=mean(abs(dp)),
                error_movement=mean(abs(de)),quiet_ties=np.mean(abs(d)<EPS),
                nonzero=int(active.sum()),concordant=int((active&(d*z>0)).sum()),
                risk_outside=((e[:,0,sl]+d<0)|(e[:,0,sl]+d>1)).mean(),
                level=mean(level),asymmetry=mean(gap),personal_level=mean(indiv_l),
                personal_asymmetry=mean(indiv_g),
                **{k:mean(r[k])for k in ['stored','fresh','known','updated','outside',
                'repeat_gain','known_gain','fresh_vs_known','crossed','matched','product','individual']}))
    mix=permute_changes(p,e)
    np.testing.assert_allclose(mix['residual'],r['individual'].mean(),atol=1e-14,rtol=0)
    # Recenter the participants separately in each bootstrap sample.
    raw=r['product'].mean((1,2))
    boot=raw[ix].mean(1)-(dp[ix].mean(1)*de[ix].mean(1)).mean((1,2))
    lo,hi=np.quantile(boot,[.025,.975])
    mechanism.append(dict(panel=g,n=n,crossed=r['crossed'].mean(),matched=r['matched'].mean(),
        total=raw.mean(),common=r['common'].mean(),level=indiv_l.mean(),asymmetry=indiv_g.mean(),
        residual_lo=lo,residual_hi=hi,**mix))
    f=OUT/(g+'.npz')
    save(f,probability=p,error=e,level=level,asymmetry=gap,**r)
    receipts.append(dict(panel=g,**digest([f])))


def main():
    verify()
    a=[];b=[];c=[];d=[];u=[]
    for g in GROUPS:run(g,a,b,c,d,u)
    assert len(a)==6 and len(c)==3 and len(d)==6
    for t,k in [(a,'p_sign'),(c,'p_permutation')]:
        for item,v in zip(t,holm([i[k]for i in t])):item['holm']=v
    for name,records in [('primary',a),('diagnostic',b),('changes',c),('descriptive',d),('readout',u)]:
        tab(739,name,records)
    for t in (a,c):print(pd.DataFrame(t).round(7).to_string(index=False))


if __name__=='__main__':main()
