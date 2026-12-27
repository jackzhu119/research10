"""S464. Fixed-predictor test of alignment beyond the target histogram.
Exact expectation over per-person cyclic shifts. Conditional Monte Carlo tail within fold.
"""
import sys
import numpy as np
import pandas as pd
from command_parity import top
from command_traces import TAGS
from first_order import BASE,tab
from common_commands import OUT
from appliance_eeg import interval
from marker_inference import adjust

def shifts(pred,y):
    n=len(y)
    if (n<2 or len(pred)!=n or pred.ndim!=2 or (y<0).any()or (y>=pred.shape[1]).any()
            or not np.allclose(pred.sum(1),1) or (pred<0).any()):
        raise ValueError('invalid top weights')
    k=np.arange(n)
    score=pred[k[:,None],y[(k[:,None]+k)%n]].mean(0)
    q=pred.mean(0)@np.bincount(y,minlength=pred.shape[1])/n
    np.testing.assert_allclose(q,score.mean(),atol=1e-12)
    return score

def conjunction(p,k=3):
    n=len(p)
    if k<1 or k>n or not np.isfinite(p).all() or min(p)<0 or max(p)>1:raise ValueError('p values')
    return min(1.,(n-k+1)*sorted(p)[k-1])

def stratum(person,tag):
    if tag!='LCD':return 'all'
    # S462 uses DL_01 while S400 and S472 use DL1. Both belong to DL.
    label=str(person)[:2]
    if label not in ('DL','EL','TV'):raise ValueError('unrecognized appliance')
    return label

def evaluate(pred,y,people,fold,tag,name,draws=99999):
    if len(set(fold))!=5:raise ValueError('expected 5 folds')
    rng=np.random.default_rng([464,TAGS.index(tag)])
    rows=[];whole=[];tested=set();strata=[]
    for k in range(5):
        group=sorted(set(people[fold==k]))
        if set(group)&tested:raise ValueError('person across folds')
        tested.update(group)
        obs=[]
        null=np.zeros(draws)
        for p in group:
            m=people==p
            d=shifts(pred[m],y[m])
            obs.append(d);whole.append(d)
            strata.append(stratum(p,tag))
            null+=rng.choice(d,size=draws)
        null/=len(group)
        base=np.mean([x.mean()for x in obs])
        sigma=np.sqrt(sum(x.var()for x in obs))/len(group)
        act=np.mean([x[0]for x in obs])
        hits=(null>=act-1e-12).sum()
        rows.append(dict(tag=tag,model=name,fold=k,n=(fold==k).sum(),people=len(group),
            score=act,shift_mean=base,shift_sd=sigma,p=(1+hits)/(draws+1),draws=draws))
    v=np.array([x[0]-x.mean()for x in whole])
    st=np.array(strata)
    g=np.column_stack([rng.choice(np.flatnonzero(st==a),size=(10000,(st==a).sum()))for a in sorted(set(st))])
    return rows,dict(tag=tag,model=name,n=len(y),ties=(pred.max(1)<1).sum(),people=len(whole),
          score=np.mean([x[0]for x in whole]),shift_mean=np.mean([x.mean()for x in whole]),
          replicated=conjunction([v['p']for v in rows]),**interval(v,g))

def run(arm):
    foldstats=[];summary=[]
    for t in TAGS if arm=='engineered'else ['PC','VR']:
        if arm=='engineered':
            with np.load(OUT/(t+'.npz'))as f:
                P={'schedule_real':top(f['schedule_real'])}
                y=f['y'];people=f['person'];fold=f['fold']
        else:
            from display_conventional import scores
            z,people,y,fold=scores(t)
            P={k:z[k]for k in ['xd_clock','xd_disjoint','xd_fixation','xd_mismatched','both_clock','graph_clock','oas_clock','both_disjoint']}
        for name,v in P.items():
            d,b=evaluate(v,y,people,fold,t,name)
            foldstats+=d;summary.append(b)
    for r,p in zip(summary,adjust([r['replicated']for r in summary])):r['holm']=p
    tab(464,arm+'_folds',foldstats);tab(464,arm,summary)
    print(pd.DataFrame(summary)[['tag','model','score','shift_mean','estimate','replicated','holm']].round(6).to_string(index=False))

if __name__=='__main__':
    for x in sys.argv[1:]:
        assert x in ('engineered','ordinary')
        run(x)
