"""S139. Multisite, no target fitting. Save row-level results only in private storage."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from order_evidence import SOURCE,HOLDOUT,PAIRED,features,fit,sources,Pair,decisions,performance,oracle
from local_balance import cohorts,segments
from stats_common import describe,holm
from multisite_source import sha

def extract(roots,folder):
    training={};meta={};receipts=[];seen=set()
    for ds,p,v in cohorts(roots):
        x,count=features(v['wave'])
        mirror,_=features(v['wave'][:,::-1])
        residual=np.max(np.abs(x+mirror))
        if residual>1.e-7:raise ArithmeticError('Montage reflection failure')
        if ds not in HOLDOUT+SOURCE:raise ValueError('Unplanned cohort')
        for q in v['wave']:
            raw=q.tobytes()
            import hashlib
            key=hashlib.sha256(raw).digest()
            if key in seen:raise ValueError('Repeated observation')
            seen.add(key)
        if ds in SOURCE:training.setdefault(ds,{})[p]=(x,v['y'])
        del v['wave'];v['x']=x
        meta[ds,p]=v
        receipts.append(dict(dataset=ds,person=p,trials=len(x),missing=int(count.sum()),flip_error=residual))
    assert len(seen)==73802
    return training,meta,receipts

def frozen(training):
    models={};results=[];weights={}
    for ds in HOLDOUT+SOURCE:
        names=sources(ds)
        assert ds not in names
        if names in models:continue
        model,n,err=fit(training,names)
        models[names]=model
        label='external' if names==SOURCE else 'omit_'+'_'.join(k for k in SOURCE if k not in names)
        results.append(dict(test=label,sources='|'.join(names),training=n,class_flip_error=err))
        weights[label]=np.stack([model.scale,model.beta])
    return models,results,weights

def predict(s,groups):
    pair=np.full(len(s),np.nan);lag=pair.copy();slot=np.full(len(s),-1)
    for group in groups:
        engine=Pair()
        for position,i in enumerate(group):
            pair[i]=engine.read(s[i])
            if position:lag[i]=s[group[position-1]]
            slot[i]=position
    if (slot<0).any() or not np.isfinite(pair).all():raise ValueError
    return pair,lag,slot

def score(ds,p,v,s):
    y=v['y']
    groups=list(segments(v,'run'))
    pair,lag,slot=predict(s,groups)
    first=slot%2==0;second=~first
    shifted=first&(slot>0)
    np.testing.assert_array_equal(pair[first],s[first])
    np.testing.assert_array_equal(pair[second],s[second]-lag[second])
    donor=np.full(len(y),np.nan)
    for ix in groups:
        j=ix[:2*(len(ix)//2)]
        donor[j[1::2]]=oracle(s[j],y[j])
    earlier=-lag
    alltrue=np.ones(len(y),bool)
    methods=dict(single=decisions(s),pair=decisions(pair),previous=decisions(earlier),
                 difference=decisions(s-lag),donor=donor)
    rows=[]
    def measure(scope,j,names):
        if not j.any():return
        for name in names:
            rows.append(dict(dataset=ds,person=p,scope=scope,method=name,**performance(y[j],methods[name][j])))
    measure('all',alltrue,('single','pair'))
    for label,j in [('second',second),('shifted',shifted)]:
        measure(label,j,('single','difference','previous'))
    measure('donor',np.isfinite(donor),('difference','single','donor'))
    if ds=='ZJU':
        for k in ['calibration','feedback']:measure(k,second&(v['phase']==k),('single','difference','previous'))
    if ds=='HUST':
        flag=v['flag'].copy()
        i=np.nonzero(second)[0];flag[i]|=flag[i-1]
        measure('without_flagged_pairs',second&~flag,('single','difference','previous'))
    return rows

def summarize(t,rec,dest):
    dest.mkdir(exist_ok=True,parents=True)
    g=t.groupby(['dataset','scope','method'])
    table=g[['events','correct']].sum()
    table['people']=g.person.nunique();table['defined']=g.ba.count()
    for a in ['ba','accuracy','right_pct']:table[a]=g[a].mean()
    table.to_csv(dest/'scores.csv')
    a=pd.DataFrame(rec).groupby('dataset')
    q=a[['trials','missing']].sum();q['max_flip_error']=a.flip_error.max();q.to_csv(dest/'feature_check.csv')
    effects=[]
    for (ds,scope),v in t.groupby(['dataset','scope']):
        z=v.pivot(index='person',columns='method',values='ba')
        name='pair' if scope=='all' else 'difference'
        for ref in sorted(set(z)-{name}):
            primary=(scope=='second' and ds in PAIRED)
            shift=(z[name]-z[ref]).dropna()
            if len(shift)<2:continue
            effects.append(dict(dataset=ds,scope=scope,baseline=ref,primary=primary,**describe(shift)))
    s=pd.DataFrame(effects);assert s.primary.sum()==6
    s.loc[s.primary,'holm']=holm(s.loc[s.primary,'p'])
    s.to_csv(dest/'effects.csv',index=False)
    print(table.xs('second',level='scope').ba.unstack().round(3).to_string())
    print(s[s.primary][['dataset','baseline','n','estimate','lo','hi','positive','negative','holm','sign_p']].round(7).to_string(index=False))
    print(s[s.baseline=='single'].pivot(index='dataset',columns='scope',values='estimate')[['all','second','shifted']].round(3).to_string())

def run(roots,folder,dest):
    folder.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    training,meta,received=extract(roots,folder)
    models,checks,weights=frozen(training)
    pd.DataFrame(checks).to_csv(dest/'fit.csv',index=False)
    np.savez_compressed(folder/'model.npz',**weights)
    records=[];summary=[]
    for (ds,p),v in meta.items():
        model=models[sources(ds)]
        v['score']=model.predict(v['x'])
        name=folder/f'{ds}-{p:03}.npz'
        np.savez_compressed(name,**v)
        summary.append(dict(dataset=ds,person=p,file=name.name,sha256=sha(name),bytes=name.stat().st_size))
        records.extend(score(ds,p,v,v['score']))
    pd.DataFrame(summary).to_csv(folder/'receipts.csv',index=False)
    summarize(pd.DataFrame(records),received,dest)
if __name__=='__main__':run(list(map(Path,sys.argv[3:])),Path(sys.argv[1]),Path(sys.argv[2]))
