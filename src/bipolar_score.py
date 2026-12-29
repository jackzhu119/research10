"""External scoring: exact self-refit is not superiority to a different classifier."""
import numpy as np
import pandas as pd
from bipolar_seal import sealed,BASE,ROOT,TARGET,DEST,MASKS,tab
from rest_compare import read,assess,holm,true_metrics,auc
from rest_ready import PRIMARY
from ready_score import person

STORE=BASE/'s611score'
MEAS=['ba','auc','lower','gap','accuracy','agree','left','right','corrected','broken','weak_count']
SELS=['bipolar','mdm']
SITES=np.array([len(m)for m in MASKS])


def evaluate(name,k,y,bundle,known=None):
    ds,i=person(k,name)
    out=[]
    assert set(y)=={0,1}
    for quiet,s in bundle.items():
        assert s.shape==(2,len(MASKS),len(y))
        # Agreement / repairs are always versus that classifier's own seven-site output.
        z=true_metrics(y,s,s[:,:1,:])
        z['auc']=auc(y,s)
        less=0 if (y==0).sum()<(y==1).sum()else 1
        z['weak_count']=z['ba'] if np.sum(y==1)==np.sum(y==0) else z['left'if less==0 else 'right']
        for j,method in enumerate(SELS):
            for n in [7,6,5]:
                mask=SITES==n
                out.append(dict(dataset=ds,i=i,record=k,condition=quiet,method=method,nsite=n,
                    masks=int(mask.sum()),trials=len(y),**{m:z[m][j,mask].mean()for m in MEAS}))
    if known is not None:
        cond=known['quiet']
        z=true_metrics(y,cond,known['keep'])
        z['auc']=auc(y,cond)
        z['weak_count']=z['ba'] if np.sum(y==1)==np.sum(y==0) else z['left'if (y==0).sum()<(y==1).sum() else 'right']
        out.append(dict(dataset=ds,i=i,record=k,condition='ready',method='quiet7',nsite=6,masks=7,
               trials=len(y),**{m:z[m].mean()for m in MEAS}))
    return out


def one(name,k):
    y,_=read(k)
    with np.load(DEST/(k+'.npz'))as w,np.load(TARGET/(k+'.npz'))as z:return evaluate(name,k,y,z,w)


def compare(r,label):
    STORE.mkdir(exist_ok=True)
    r.to_csv(STORE/(label+'_records.csv'),index=False)
    a=r.groupby(['dataset','i','condition','nsite','method'])[MEAS].mean().reset_index()
    levels=[];tests=[]
    for (name,cond,n),part in a.groupby(['dataset','condition','nsite']):
        b={m:g.set_index('i').sort_index()for m,g in part.groupby('method')}
        info=dict(dataset=name,condition=cond,nsite=n)
        for m,v in b.items():
            levels.append(dict(**info,method=m,n=len(v),**v[MEAS].mean().to_dict()))
            if m=='bipolar':continue
            for col in MEAS:
                d=(b['bipolar'][col]-v[col]).values
                tests.append(dict(**info,method='bipolar',reference=m,metric=col,**assess(d,611)))
    e=pd.DataFrame(tests)
    tab(611,'effects_'+label,e);tab(611,'levels_'+label,levels)
    q=e[(e.nsite==6)&(e.reference=='mdm')&(e.metric=='ba')&(e.condition=='ready')]
    print(q[['dataset','mean','lo','hi','better','worse','tied','p_sign']].round(6).to_string(index=False))
    return e


def family():
    e=pd.concat([pd.read_csv(ROOT/f'results/S611/effects_{k}.csv')for k in ['current','external']])
    select=((e.dataset.isin(PRIMARY))&(e.condition=='ready'))|((e.dataset=='TESSmain')&(e.condition=='zero'))
    q=e[(e.nsite==6)&(e.reference=='mdm')&(e.metric=='ba')&select].copy()
    assert q.dataset.nunique()==len(q) and len(q) in [3,4]
    q['holm']=holm(np.r_[q.p_sign.values,np.ones(4-len(q))])[:len(q)]
    tab(611,'primary',q)


if __name__=='__main__':
    compare(pd.DataFrame([v for name,keys in sealed()for k in keys for v in one(name,k)]),'current')
