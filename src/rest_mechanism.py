"""S577. Evaluation-only centers and unpaired-donor cancellation. No target refit."""
import sys
import numpy as np
import pandas as pd
from rest_compare import (roster, read, assess, holm, average, BASE, ROOT, DEST,
                          tab, donor_test, MAIN, true_metrics)


def evaluate(name,keys,all_data):
    group=[]
    for i,(k,(y,d))in enumerate(zip(keys,all_data)):
        if 'full_rest'not in d:continue
        offsets=dict(self=d['full_rest'],zero=np.zeros(5))
        if 'full_closed'in d:offsets['closed']=d['full_closed']
        if name.startswith('Lee2'):
            offsets['prior_day']=read(k.replace('-2-','-1-'))[1]['full_rest']
        if name.startswith('Lee')and'_test'in name:
            offsets['offline_rest']=read(k.replace('-test','-train'))[1]['full_rest']
        for timing,mask in [('first20',d['prefix']),('later',~d['prefix']),('all',np.ones(len(y),bool))]:
            x=d['full'][:,mask]
            a=y[mask]
            valid=len(np.unique(a))==2
            center=(x[:,a==0].mean(1)+x[:,a==1].mean(1))/2 if valid else np.full(5,np.nan)
            for key,o in offsets.items():
                u=x-o[:,None];pred=u>0
                if valid:m=average(a,u,x)
                else:m=dict(accuracy=(pred==a).mean())
                m['benefit']=np.mean(center**2-(center-o)**2)
                m['cross']=2*np.mean(o*center)
                m['cost']=np.mean(o**2)
                m['center_mse']=np.mean((center-o)**2)
                if valid:np.testing.assert_allclose(m['benefit'],m['cross']-m['cost'],atol=2.e-13)
                row=dict(dataset=name,i=i,timing=timing,reference=key,valid=valid,events=len(a),**m)
                for label,hand in [(0,'left'),(1,'right')]:
                    sel=a==label
                    ok=(pred==a)[:,sel];prev=((x>0)==a)[:,sel]
                    row[hand+'_opportunities']=int(sel.sum())
                    row[hand+'_fix']=np.mean((ok&~prev).sum(1))
                    row[hand+'_loss']=np.mean((~ok&prev).sum(1))
                group.append(row)
    return pd.DataFrame(group)


def mechanism(name,keys,all_data):
    # No label is used except for defining the evaluation center.
    centers=[];offsets=[]
    for k,(y,t)in zip(keys,all_data):
        s=t['full'];q=~t['prefix']
        assert set(y[q])=={0,1}
        centers.append((s[:,q&(y==0)].mean(1)+s[:,q&(y==1)].mean(1))/2)
        offsets.append(t['full_rest'])
    c=np.asarray(centers);o=np.asarray(offsets)
    mse=np.mean((c[:,None,:]-o[None,:,:])**2,axis=2)
    n=len(mse)
    gain=((mse.sum(1)-mse.diagonal())/(n-1)-mse.diagonal()).mean()
    pred=2*np.sum((o-o.mean(0))*(c-c.mean(0)))/(5*(n-1))
    if not np.isclose(gain,pred,atol=5.e-12,rtol=0.):raise ValueError('Matched covariance identity')
    r=donor_test(-mse,577)
    np.testing.assert_allclose(r['mean'],pred,atol=1.e-12)
    return dict(dataset=name,predicted=pred,max_error=abs(gain-pred),correlation=np.mean(
        [np.corrcoef(x,z)[1,0]for x,z in zip(c.T,o.T)]),**r)


def run(tag):
    change=[];match=[];table=[]
    for name,keys in roster(tag):
        if name.startswith('Stieger'):continue
        data=[read(k)for k in keys]
        group=evaluate(name,keys,data)
        group.to_csv(DEST/f'early-{name}.csv',index=False)
        if len(data)>1:match.append(mechanism(name,keys,data))
        for timing,b in group.groupby('timing'):
            base=b[b.reference=='zero'].set_index('i')
            for method,g in b.groupby('reference'):
                x=g.set_index('i')
                info=dict(dataset=name,timing=timing,reference=method)
                val={m:x[m].mean()for m in ('ba','lower','left','right','accuracy','benefit','cross','cost','center_mse')}
                info2={m:x[m].sum()for m in x if m.endswith(('_fix','_loss','_opportunities'))}
                table.append(dict(**info,n=len(x),valid=x.valid.sum(),**val,**info2))
                if method=='zero':continue
                for met in ('ba','lower','left','right','accuracy','benefit'):
                    z=(x[met]-base[met]).dropna().to_numpy()
                    if len(z):change.append(dict(**info,metric=met,**assess(z,577)))
        print(name,len(data),flush=True)
    tab(577,'early_'+tag,table)
    tab(577,'changes_'+tag,change)
    tab(577,'matching_'+tag,match)


def conclude():
    t=pd.concat([pd.read_csv(ROOT/f'results/S577/changes_{j}.csv')for j in ('base','1')])
    a=t[t.dataset.isin(MAIN)&(t.reference=='self')&(t.timing=='first20')&t.metric.isin(['ba','lower'])].copy()
    assert len(a)==4
    a['holm']=holm(a.p_sign)
    tab(577,'primary',a)
    print(a[['dataset','metric','mean','lo','hi','better','worse','holm']].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='primary':conclude()
    else:run(sys.argv[1])
