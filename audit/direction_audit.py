"""S696, S698. Audit the actual target of an archived rest-error forecast.
All observations and previous overall results were available before locking.
"""
from functools import lru_cache
import sys
import numpy as np,pandas as pd
from first_order import ROOT,BASE,tab
from quiet_transfer import MODELS,path,study,labels,PANEL,MDM,check,combos
from quiet_risk import rates,brier
from cue_components import coordinates,compare,decompose
from impact_value import stats
from rest_compare import holm
from rotation_decomposition import save

OUT=BASE/'s696parts'
CROSS=BASE/'s698cross'


@lru_cache(None)
def table(n,kind):
    a=pd.read_csv(ROOT/f'results/S{n}/{kind}.csv')
    return (a if kind=='models'else a[a.endpoint=='full']).set_index(['panel','head','route'])


def read(g,h,m,k):
    with np.load(path(g,h,m,k))as z:
        assert z['models'].tolist()==MODELS
        q=z['quiet'];prob=z['predictions'];task=z['task']
    y=labels(g,k)
    err=rates(y,task)
    u=coordinates(err)
    wrong=task!=y
    frequency=np.mean([task[y==j].mean()for j in [0,1]])
    np.testing.assert_allclose(u,[np.mean([wrong[y==j].mean()for j in [0,1]]),frequency-.5],
                               atol=1.e-15,rtol=0)
    left,right=prob[:2]
    loss=np.mean([((prob[:2,j,None]-wrong[None,y==j])**2).mean(1)for j in [0,1]],axis=0)
    np.testing.assert_allclose(loss,brier(prob[:2],err).mean(1),atol=1.e-15,rtol=0)
    return q,left,right,err,int(y[0]),int(wrong[0])


def dataset(key):
    return tuple(np.stack(a)for a in zip(*(read(*key,k)for k in study(key[0]))))


def first(p,y,e):
    return (p[np.arange(len(y)),y]-e)**2


def adjust(rows):
    for r,p in zip(rows,holm([r['p_sign']for r in rows])):r['holm']=p
    return rows


def corr(x,y):
    if min(np.std(x),np.std(y))<=1.e-14:return np.nan
    return np.corrcoef(x,y)[0,1]


def levels():
    check()
    rows={682:[],683:[]};total=[]
    for key in combos():
        g,h,m=key;n=682 if m=='raw'else 683
        q,p,r,e,_,_=dataset(key)
        gain=compare(p,r,e)
        full=brier(r,e).mean(1)-brier(p,e).mean(1)
        np.testing.assert_allclose(full,gain.sum(1),atol=1.e-15,rtol=0)
        target=table(n,'primary').loc[key]
        np.testing.assert_allclose(full.mean(),target['mean'],atol=1.e-12,rtol=0)
        raw=coordinates(e);f=coordinates(p)
        state=q.mean(1)-.5
        save(OUT/f'{g}-{h}-{m}.npz',actual=raw,forecast=f,reference=coordinates(r),gain=gain,state=state)
        d=dict(panel=g,head=h,route=m)
        for j,name in enumerate(('level','direction')):
            rows[n].append(dict(**d,component=name,forecast_mse=decompose(p,e)[:,j].mean(),
                        reference_mse=decompose(r,e)[:,j].mean(),**stats(gain[:,j],696)))
        total.append(dict(**d,n=len(e),full=full.mean(),level=gain[:,0].mean(),direction=gain[:,1].mean(),
                     error_mean=raw[:,0].mean(),half_gap=raw[:,1].mean(),
                     r_right_rate=corr(state,raw[:,1]),r_error_abs_vote=corr(abs(state),raw[:,0]),
                     r_forecast_level=corr(f[:,0],raw[:,0]),r_forecast_direction=corr(f[:,1],raw[:,1]),
                     max_residual=max(abs(full-gain.sum(1)))))
    assert len(rows[682])==14 and len(rows[683])==22
    tab(696,'raw',adjust(rows[682]));tab(696,'adjusted',adjust(rows[683]))
    tab(696,'identity',total)
    print(pd.DataFrame([r for r in total if r['route']=='raw']).to_string(index=False))


def predict(fraction,c):
    from scipy.special import expit
    return expit([c.left,c.right]+c.slope*(2*fraction[:,None]-1)*np.array([1.,-1.]))


def crossover():
    check();main=[];detail=[];direction=[]
    for g in PANEL:
        heads=['tangent','csp']
        inputs=[dataset((g,h,'raw'))for h in heads]
        np.testing.assert_array_equal(inputs[0][4],inputs[1][4])
        q=np.stack([a[0].mean(1)for a in inputs])
        d=np.stack([coordinates(a[3])[:,1]for a in inputs])
        dq=q[0]-q[1];dd=d[0]-d[1]
        gains=[];initial=[]
        for j,h in enumerate(heads):
            _,p,_,e,y,w=inputs[j]
            c=table(682,'models').loc[(g,h,'raw')]
            np.testing.assert_allclose(p,predict(q[j],c),rtol=0,atol=2.e-12)
            # Preserve the exact sealed ranks for the own-input curve, and
            # ensure tied inputs yield bitwise equal forecasts for comparisons.
            for name,r in [('crossed',q[1-j]),('mean',q.mean(0))]:
                v=predict(r,c);v[r==q[j]]=p[r==q[j]]
                z=compare(p,v,e)
                earlier=first(v,y,w)-first(p,y,w)
                detail.append(dict(panel=g,head=h,reference=name,n=len(v),base=brier(v,e).mean(),
                     own=brier(p,e).mean(),mean=z.sum(1).mean(),level=z[:,0].mean(),
                     direction=z[:,1].mean(),first=earlier.mean()))
                if name=='crossed':
                    gains.append(z);initial.append(earlier)
        a=np.stack(gains).mean(0);first_gain=np.stack(initial).mean(0)
        assert np.all(a[dq==0]==0)
        main.append(dict(panel=g,**stats(a.sum(1),698),level=a[:,0].mean(),
                         direction=a[:,1].mean(),first=first_gain.mean()))
        direction.append(dict(panel=g,n=len(dq),different=np.count_nonzero(dq),
                opposite=int(sum(np.prod(q-.5,axis=0)<0)),with_tie=int(sum(((q==.5).any(axis=0))&(dq!=0))),
                vote_gap_abs=abs(dq).mean(),task_gap_abs=abs(dd).mean(),covariance=np.mean(dq*dd),
                r_change=corr(dq,dd)))
        save(CROSS/f'{g}.npz',gains=np.stack(gains),first=np.stack(initial),vote=q,direction=d)
    tab(698,'primary',adjust(main));tab(698,'head',detail);tab(698,'agreement',direction)
    print(pd.DataFrame(main).to_string(index=False))


if __name__=='__main__':{'levels':levels,'crossover':crossover}[sys.argv[1]]()
