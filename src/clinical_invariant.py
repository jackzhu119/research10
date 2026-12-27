"""S514. Re-score sealed clinical predictions at the original packet grain."""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from typing_packets import digest
from clinical_phase import OUT as PRE,PANELS,split,target
from invariant_auc import evaluate,frontier,plans
from appliance_eeg import idx,interval

OUT=BASE/'s514out'


def analysis(tag,p,h):
    rows=[]
    with np.load(PRE/'pred'/f'{tag}-{p}.npz')as z:
        b=z['prior']
        keys=dict(enumerate(b))
        for a in h.itertuples():
            k=str(a.number)+'_'
            path=z[k+'real_path']
            j=np.arange(len(b))
            assert np.array_equal(j,np.sort(path))
            # S513 required ground-truth equality for every recovered rank.
            y=target(a.file)
            data={name:z[k+'real_'+name][path]for name in ['wave','rank','joint']}
            np.testing.assert_equal(data['rank'],b)
            rows.append((y,j,data))
    states,W,result=evaluate(rows,keys)
    np.testing.assert_equal(states,np.arange(len(b)))
    w=plans(W,b)
    base=dict(study=tag,person=p,comparisons=sum(x.sum()*(~x).sum()for x,j,d in rows))
    extreme=(b==0)|(b==1)
    compact=[]
    for method,v in result.items():
        used=w[method]
        keep=(used.sum(0)+used.sum(1))>0
        limit=int(np.sum(keep&extreme))
        aux=v.copy()
        auc=aux.pop('auc')
        if method=='protected'and v['mass']:
            assert limit==0 and v['up']==v['down']==0
            np.testing.assert_allclose(auc['wave'],auc['joint'],atol=2.e-13,rtol=0)
            np.testing.assert_allclose(auc['rank'],.5,atol=2.e-13,rtol=0)
        if v['mass']and method in ['protected','reciprocal']:
            model,cap=frontier(W,b,v['mass'])
            np.testing.assert_allclose(model,used,atol=1.e-12,rtol=0)
            np.testing.assert_allclose(v['up'],cap,atol=1.e-12,rtol=0)
        compact.append(dict(**base,method=method,active_extremes=limit,valid_levels=keep.sum(),
                   **aux,**auc,realized=auc['joint']-auc['wave']if v['mass']else np.nan))
    return compact


def run():
    ref=pd.read_csv(ROOT/'results/S513/seal.csv').set_index('kind')
    assert digest(list((PRE/'pred').glob('*.npz')))==ref.loc['pred'].to_dict()
    OUT.mkdir(exist_ok=True)
    result=[]
    for tag in PANELS:
        t=split(tag)
        for p,g in t[t.test].groupby('person'):result.extend(analysis(tag,p,g))
    d=pd.DataFrame(result)
    d.to_csv(OUT/'weights.csv',index=False)
    totals=[];stats=[]
    for (tag,method),g in d.groupby(['study','method']):
        b=g.dropna(subset=['wave'])
        base=dict(study=tag,method=method,people=len(g),supported_people=len(b),commands=g.packets.sum(),
           covered=g.covered.sum(),pairs=g.pairs.sum(),available=g.comparisons.sum(),
           positive=g.positives.sum(),negative=g.negatives.sum(),maximum_extremes=g.active_extremes.max())
        metrics=['rank','wave','joint','realized','up','down','static_bound']
        totals.append(dict(**base,mass=g.mass.mean(),**b[metrics].mean().to_dict()))
        if len(b):
            I=idx(tag,[0]*len(b),seed=514)
            for k in ['mass']+metrics:
                stats.append(dict(**base,metric=k,**interval(b[k].to_numpy(),I)))
    tab(514,'support',totals);tab(514,'scores',stats)
    t=pd.DataFrame(totals)
    print(t[['study','method','covered','mass','rank','wave','joint','realized','up','maximum_extremes']].round(6).to_string(index=False))


if __name__=='__main__':run()
