"""S606. Subject-weighted loss replay immediately after quiet calibration."""
import numpy as np
import pandas as pd
from rest_ready import DEST,BASE,ROOT,verify,tab,MOTOR,PRIMARY,METHODS,ROOT2
from rest_compare import read,assess,holm,true_metrics,auc
from transport_blind import verified

SCORES=BASE/'s606score'
FIELDS=['ba','lower','agree','mae','corrected','broken','auc','left','right','accuracy']


def person(k,name):
    return ('Graz_MI',int(k.split('-')[1]))if name.startswith('Graz')else (name,int(k.split('-')[1]))


def past():
    for tag in ['base','1','2','cho','dreyer','graz']:
        for name,keys in verified(tag):
            yield name,keys


def one(name,k):
    a,i=person(k,name)
    y,_=read(k)
    with np.load(DEST/(k+'.npz'))as z:
        s={key:z[key]for key in METHODS if key!='keep'}
        s['keep']=np.broadcast_to(z['keep'],(7,len(y))).copy()
    out=[]
    with np.load(ROOT2/(k+'.npz'))as old:
        q=dict(history=np.stack([old[ch+'_personal'].mean(0)for ch in MOTOR]),
               history_spline=np.stack([old[ch+'_spline'].mean(0)for ch in MOTOR]))
    for window,sl in [('all',slice(None)),('later',slice(20,None)),('first20',slice(None,20))]:
        yy=y[sl]
        b={key:r[:,sl]for key,r in s.items()}
        if window=='later':b.update(q)
        v=np.stack(list(b.values()))
        ok=v>0
        orig=b['keep']
        m={'accuracy':(ok==yy).mean(-1),'agree':(ok==(orig>0)).mean(-1)}
        if len(np.unique(yy))==2:
            m.update(true_metrics(yy,v,orig))
            m['auc']=auc(yy,v)
        m['mae']=abs(v-orig).mean(-1)
        for p,key in enumerate(b):
            for j,ch in enumerate(MOTOR):
                out.append(dict(dataset=a,record=k,i=i,site=ch,method=key,window=window,trials=len(yy),
                    **{metric:z[p,j]for metric,z in m.items()if metric in FIELDS}))
    return out


def summarize(r):
    assert r.record.nunique()==369
    trials=r.drop_duplicates('record').groupby('dataset').agg(n=('i','nunique'),
             records=('record','count'),trials=('trials','sum')).reset_index()
    tab(606,'trials',trials)
    assert trials.trials.sum()==48798
    mid=r.groupby(['dataset','i','site','method','window'],as_index=False)[FIELDS].mean()
    pooled=mid.groupby(['dataset','i','method','window'],as_index=False)[FIELDS].mean().assign(site='all')
    m=pd.concat([mid,pooled],ignore_index=True)
    levels=m.groupby(['dataset','site','window','method'])[FIELDS].mean().reset_index()
    tab(606,'levels',levels)
    effects=[]
    for (name,site,window),b in m.groupby(['dataset','site','window']):
        if site!='all' and window!='all':continue
        matrix={key:u.set_index('i').sort_index()for key,u in b.groupby('method')}
        for method,v in matrix.items():
            if method=='quiet':continue
            if site!='all' and method not in ('spline','refit','keep'):continue
            fields=['accuracy','agree','mae'] if window=='first20'else ['agree','ba','lower','mae','broken','corrected','auc']
            if site!='all':fields=['agree','ba']
            for field in fields:
                z=(matrix['quiet'][field]-v[field]).values
                effects.append(dict(dataset=name,window=window,site=site,method='quiet',reference=method,
                                    metric=field,**assess(z,606)))
    e=pd.DataFrame(effects)
    tab(606,'effects',e)
    q=e[(e.window=='all')&(e.site=='all')&(
            ((e.metric=='agree')&(e.reference=='spline'))|((e.metric=='ba')&(e.reference=='refit')))].copy()
    h=q[q.dataset.isin(PRIMARY)].copy()
    assert len(h)==6
    h['holm']=holm(h.p_sign.values)
    tab(606,'primary',h)
    print(h[['dataset','metric','mean','lo','hi','better','worse','holm']].round(6).to_string(index=False))


def run():
    SCORES.mkdir(exist_ok=True)
    cases=list(verify())
    assert cases==list(past())
    r=pd.DataFrame([row for name,keys in cases for k in keys for row in one(name,k)])
    r.to_csv(SCORES/'subjects.csv',index=False)
    summarize(r)


if __name__=='__main__':run()
