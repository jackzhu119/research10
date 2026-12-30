"""S673/674. All overlays are scripted controls, never actual published scores."""
import numpy as np,pandas as pd
from count_ledger import Ledger,pairs,rate
from first_order import BASE,ROOT,tab
from impact_value import stats,finish
from typing_packets import digest
from stratified_advance import loss

METHODS=['plain','omit','within','matched','estimate','weighted']
OVER=['original','quota','hard','priority']
CHECKS=[a+'_'+b for a in ['within','between']for b in ['pairs','wins','ties']]


def priority(q,score):
    """Equal proportion and equal score get one midrank. No scale to tune."""
    idx=np.lexsort((score,q))
    value=np.zeros(len(q),int)
    value[idx]=np.cumsum(np.r_[0,(np.diff(q[idx])!=0)|(np.diff(score[idx])!=0)])
    return value


def read(a,x,all_controls=True):
    v=a.evaluate(x)
    certain=np.where(a.r==0,-np.inf,np.where(a.s==0,np.inf,x))
    priority_score=priority(a.q,x)
    d={'original':v,'priority':a.evaluate(priority_score)}
    if all_controls:d.update(quota=a.evaluate(a.q),hard=a.evaluate(certain))
    for k,u in d.items():
        if k=='quota':
            if u['status']=='supported':assert u['estimate']==.5
            continue
        for key in CHECKS:
            assert v[key]==u[key]
    if all_controls:
        for key in ['omit_pairs','omit_wins','omit_ties']:
            assert v[key]==d['hard'][key]
    return d


def reference(y,x):
    row=pairs(y,x,np.zeros_like(y))
    u=rate(row)
    np.testing.assert_allclose(u,1-loss(y,x)/row[0],rtol=0,atol=1.e-12)
    return u


def scores(y,f,file):
    models=np.empty((2,len(y)))
    for j in range(5):
        with np.load(file(j))as a:
            assert list(a['models'])==['oas','xdawn']
            np.testing.assert_array_equal(a['test'],np.flatnonzero(f==j))
            models[:,a['test']]=a['scores']
    assert np.isfinite(models).all()
    return dict(zip(['oas','xdawn'],models))


def baseline(g,i):
    if g=='yagan':
        from benchmark_models import features,files,splits
        _,_,_,y,x,_=features(i)
        fs=splits(i)
        get=lambda k,j:files(i,k,j)
        n,r=13,2
    else:
        from transport_splits import inputs,splits,CONFIG
        from transport_fit import path
        _,y,x,_=inputs(g,i)
        y,x=y.ravel(),x.ravel()
        fs=splits(g,i)
        get=lambda k,j:path(g,i,k,j)
        n,r=CONFIG[g][:2]
    ledger=Ledger(y,fs['event'],np.arange(len(y))//n,n,r,'stratified')
    given=scores(y,fs['event'],lambda j:get('event',j))
    group=scores(y,fs['group'],lambda j:get('group',j))
    a=fs['group'].astype(int)
    result=[]
    for model,u in [('fixed',x),*given.items()]:
        if model=='fixed':group_score=np.nan
        else:group_score=rate(pairs(y,group[model],a))
        record=read(ledger,u)
        base=reference(y,u) if model=='fixed'else record['original']['plain']
        assert record['original']['status']=='supported'
        for k in OVER:
            result.append(dict(panel=g,person=i,model=model,overlay=k,target=base,group=group_score,**record[k]))
    return result


def report(t):
    result=[];extra=[]
    for (g,m,o),v in t.groupby(['panel','model','overlay']):
        matched=v.within_pairs+v.between_pairs
        target=v.target
        z=stats(v.estimate-target,673)
        result.append(dict(panel=g,model=m,overlay=o,n=len(v),target=target.mean(),group=v.group.mean(),
            **{k:v[k].mean()for k in METHODS},
            error=z['mean'],lo=z['lo'],hi=z['hi'],mae=abs(v.estimate-target).mean(),
            forced=v.forced.sum(),plain_pairs=v.plain_pairs.sum(),within_pairs=v.within_pairs.sum(),
            matched_pairs=matched.sum(),unsupported=(v.status!='supported').sum()))
        if o=='quota':continue
        for k in METHODS:
            e=v[k]-target;z=stats(e,673)
            extra.append(dict(panel=g,model=m,overlay=o,method=k,n=len(v),target=target.mean(),estimate=v[k].mean(),
                 error=z['mean'],lo=z['lo'],hi=z['hi'],mae=abs(e).mean(),rmse=np.mean(e**2)**.5,
                 grouped_difference=(v[k]-v.group).mean()))
    tab(673,'scores',result);tab(673,'error',extra)


def main():
    import benchmark_read,transport_read
    from benchmark_models import IDS
    from transport_splits import ALL
    benchmark_read.check()
    transport_read.check()
    data=[v for g,i in [('yagan',i)for i in IDS]+ALL for v in baseline(g,i)]
    t=pd.DataFrame(data)
    assert len(t)==101*3*4
    ref=pd.read_csv(ROOT/'results/S671/levels.csv').assign(panel='yagan')
    ref=pd.concat([ref,pd.read_csv(ROOT/'results/S672/levels.csv')],ignore_index=True)
    for b in ref.itertuples():
        h=t[(t.model==b.model)&(t.panel==b.panel)&(t.overlay=='original')]
        x=h.target if b.plan=='event'else h.group
        # Grouped AUC is weighted by pairs in the present check.
        np.testing.assert_allclose(x.mean(),b.pooled,rtol=0,atol=1.e-11)
    for g in ('yagan','eye','won'):
        m=t[(t.model=='fixed')&(t.panel==g)&(t.overlay=='quota')]
        if g=='yagan':
            q=pd.read_csv(ROOT/'results/S670/summary.csv')
            ref=q.loc[(q['mode']=='event')&(q.access=='known')].iloc[0]
        else:
            q=pd.read_csv(ROOT/'results/S672/reference.csv')
            ref=q.loc[(q['plan']=='event')&(q.panel==g)].iloc[0]
        np.testing.assert_allclose(m.plain.mean(),ref['observed'],rtol=0,atol=1.e-11)
    d=BASE/'s673ledger';d.mkdir(exist_ok=True)
    t.to_csv(d/'individual.csv',index=False)
    tab(673,'seal',[digest([d/'individual.csv'])])
    report(t)


if __name__=='__main__':main()
