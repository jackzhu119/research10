"""S500. Static controls require a common scoring function in the evaluated fold."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from reciprocal_auc import audit
from appliance_eeg import idx,interval
from balance_panels import OUT as PRIOR

OUT=BASE/'s500out'


def prior(train,k):
    if len(train)==0:raise ValueError('empty training panel')
    x=train.assign(cue=train.y.astype(int))
    if x.cue.min()<0 or x.cue.max()>=k:raise ValueError('command outside alphabet')
    p={n:np.bincount(a.cue,minlength=k)/len(a)for n,a in x.groupby('number')}
    fallback=np.bincount(x.cue,minlength=k)/len(x)
    return p,fallback


def run(d,test):
    k=int(d.k.unique().item())
    dev=d.loc[~d.person.isin(test)]
    target=d.loc[d.person.isin(test)]
    assert len(target)>0 and set(dev.person).isdisjoint(target.person)
    f,base=prior(dev,k)
    index=np.arange(k)
    preds=target[['p'+str(i)for i in index]].to_numpy()
    np.testing.assert_allclose(preds.sum(1),1)
    pack=[(index==y,n*k+index,dict(wave=u,ordinal=f.get(n,base)))
            for y,n,u in zip(target.y,target.number,preds)]
    return pack,dict(people=len(set(target.person)),donors=len(set(dev.person)),
                     unsupported_ordinal=(~target.number.isin(f)).sum())


def freeze():
    records=[];total=[]
    for file in sorted((BASE/'s386out').glob('*.csv')):
        d=pd.read_csv(file).query("model=='eeg'")
        people=sorted(d.person.unique())
        rows=[]
        for h in (0,1):
            packets,meta=run(d,people[h::2])
            info=audit(packets)
            if info['retained']>0 and abs(info['balanced']['ordinal']-.5)>1e-12:
                raise ValueError('fixed lookup lost neutrality')
            row=dict(panel=file.stem,fold=h,**meta,blocks=len(packets),coverage=info['positive_support'],
                retained=info['retained'],retained_blocks=info['retained']*len(packets),
                wave_raw=info['raw']['wave'],ordinal_raw=info['raw']['ordinal'],
                wave_balanced=info['balanced']['wave'],ordinal_balanced=info['balanced']['ordinal'])
            records.append(row);rows.append(row)
        v=pd.DataFrame(rows,dtype=None)
        meta=dict(panel=file.stem,people=len(people),packets=len(d),coverage=v.coverage.sum(),
            unsupported_ordinal=v.unsupported_ordinal.sum(),retained=v.retained_blocks.sum()/len(d))
        for m in ('wave','ordinal'):
            meta[m+'_raw']=np.average(v[m+'_raw'],weights=v.blocks)
            u=v.loc[v.retained_blocks>0]
            meta[m+'_balanced']=np.average(u[m+'_balanced'],weights=u.retained_blocks) if len(u)else np.nan
        total.append(meta)
    tab(500,'folds',records)
    tab(500,'comparison',total)
    print(pd.DataFrame(total).round(4).to_string(index=False))


def paired():
    view=pd.read_csv(PRIOR/'support.csv.gz')
    t=view[view.scope!='position_and_id']
    report=[]
    for (task,scope,method),b in t.groupby(['task','scope','method']):
        u=b.dropna(subset=['balanced'])
        m=u.groupby('unit')[['balanced','before']].mean()
        if not len(m):continue
        diff=(m.balanced-m.before).to_numpy()
        I=idx(task,[0]*len(m),seed=500)
        report.append(dict(task=task,scope=scope,model=method,all_people=b.unit.nunique(),people=len(m),
                   packets=u.packets.sum(),raw=m.before.mean(),balanced=m.balanced.mean(),**interval(diff,I)))
    tab(500,'paired',report)
    print(pd.DataFrame(report).query("task=='CORE'").round(4).to_string(index=False))


if __name__=='__main__':freeze();paired()
