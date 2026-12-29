"""S583. Compare intact-decision recovery and actual BA after matched perturbations."""
import sys
import numpy as np
import pandas as pd
from transport_blind import ROOT2,TESTS,verified
from rest_compare import read,assess,average,holm,auc,tab,ROOT,BASE
from rest_mdm import MOTOR
from side_forecast import LOCK

STORE=BASE/'s583score'
BASELINES=['taskcov','spline_matched','refit','project','conditional','spline']
MEASURES=['agree','ba','gap','lower','mae','corrected','broken','auc','flip']
METHOD='paired_personal'


def assess_one(name,i,k):
    y,w=read(k)
    u=~w['prefix'];y=y[u]
    z=w['intact'][:,u]-w['intact_rest'][:,None]
    rows=[]
    with np.load(ROOT2/(k+'.npz'))as g:
        for ch in MOTOR:
            d={'intact':z}
            d.update({key:w[ch+'_'+key]for key in BASELINES})
            d.update({'paired_'+key:g[ch+'_'+key]for key in TESTS})
            s=np.stack(list(d.values()))
            m=average(y,s,z)
            m['mae']=np.abs(s-z).mean(axis=(1,2))
            m['auc']=auc(y,s).mean(1)
            m['flip']=1-m['agree']
            for key,ref in [('personal','taskcov'),('spline','spline'),('project','project'),('refit','refit')]:
                np.testing.assert_allclose(auc(y,d['paired_'+key]),auc(y,d[ref]),atol=1.e-13)
            for j,method in enumerate(d):
                rows.append(dict(dataset=name,i=i,site=ch,method=method,events=len(y),
                    **{f:m[f][j]for f in MEASURES}))
    return rows


def run(tag):
    STORE.mkdir(exist_ok=True)
    trials=[];meas=[];effects=[]
    for name,keys in verified(tag):
        r=pd.DataFrame([row for i,k in enumerate(keys)for row in assess_one(name,i,k)])
        r.to_csv(STORE/(name+'.csv'),index=False)
        pooled=r.groupby(['method','i'],as_index=False)[MEASURES].mean()
        trials.append(dict(dataset=name,n=len(keys),sites=len(MOTOR),events=r.drop_duplicates('i').events.sum()))
        for site,b in [('all',pooled),*r.groupby('site')]:
            matrix={key:u.set_index('i').sort_index()for key,u in b.groupby('method')}
            info=dict(dataset=name,site=site)
            for method,g in matrix.items():
                meas.append(dict(**info,method=method,n=len(g),**g[MEASURES].mean().to_dict()))
                if method==METHOD:continue
                if site!='all' and method not in ('paired_spline','refit'):continue
                for field in (['agree','ba','mae','lower','flip']if site=='all'else ['agree','ba']):
                    x=matrix[METHOD][field]-g[field]
                    effects.append(dict(**info,method=METHOD,reference=method,metric=field,**assess(x.values,583)))
    tab(583,'counts_'+tag,trials)
    tab(583,'levels_'+tag,meas)
    tab(583,'effects_'+tag,effects)
    e=pd.DataFrame(effects)
    print(selected(e)[['dataset','reference','metric','mean','lo','hi','better','worse','p_sign']].round(6).to_string(index=False))


def selected(t):
    return t[(t.site=='all')&(((t.reference=='paired_spline')&(t.metric=='agree'))|
                ((t.reference=='refit')&(t.metric=='ba')))].copy()


def finish():
    x=pd.concat([pd.read_csv(ROOT/f'results/S583/effects_{tag}.csv')for tag in ['cho','dreyer','2']])
    a=selected(x)
    assert sorted(a.dataset)==sorted(LOCK*2)
    a['holm']=holm(a.p_sign.to_numpy())
    tab(583,'primary',a)
    print(a[['dataset','metric','reference','mean','lo','hi','holm']].round(6).to_string(index=False))


if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='primary':finish()
        else:run(tag)
