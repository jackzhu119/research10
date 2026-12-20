"""Joint estimation of history source and two signed montages on named groups."""
import sys,gc
from pathlib import Path
import numpy as np
import pandas as pd
from wide_data import streams,plans,LABELS,ROOT,template
from wide_moments import MODES,assemble
from inverse_projection import score,project,orient,agree
from joint_search import Joint
from stop_mixture import block_cost
from plane import basis
from stats_common import describe,holm

def fit(design,threads):
    engine=Joint(design,threads)
    w,log=engine.solve_joint()
    w,meta=basis(design,w)
    assert np.isclose(meta['best'],engine.loss(w))
    return w,meta,log

def estimate(train,threads):
    models={}
    for ref in MODES:
        design=train.design(ref)
        w,meta,log=fit(design,threads)
        name,votes=orient(project(design,w),train.cmd,design.early)
        models[ref]=(w,name,meta,log)
    return models

def compare(key,models,test,prior):
    rank=sorted(MODES,key=lambda ref:models[ref][2]['best'])
    active,second=rank[:2]
    ties=sum(models[r][2]['best']==models[active][2]['best'] for r in rank)
    fits=[];vects=[];curves=[]
    outcome=test.actual
    valid=outcome>0
    wrong=valid&(outcome!=test.cmd)
    def agg(v,mask):
        return pd.Series(v[mask]).groupby(test.person[mask]).mean()*100
    bench=template(key['task'])
    by={}
    for i,ref in enumerate(rank):
        w,names,meta,log=models[ref]
        info=dict(**key,ref=ref,rank_by_calibration=i+1,selected=i==0)
        design=test.design(ref)
        q=block_cost(design,w)
        z=project(design,w)
        good=agree(z,outcome,names)
        goal=agree(z,test.cmd,names)
        by[ref]=dict(cost=pd.Series(q).groupby(test.person[::25]).mean(),reached=agg(good,valid),
                     misses=agg(good,wrong),goal_on_miss=agg(goal,wrong))
        matches=[]
        for j,t in enumerate(names):
            for k,row in enumerate(t.T@w):
                signed=np.array_equal(row,bench[k])
                matches.append(signed)
                vects.append(dict(**info,orientation=j,axis='xy'[k],source_axis='xy'[abs(t[:,k]).argmax()],
                                   signed=signed,**dict(zip(LABELS,row.astype(int)))))
        fits.append(dict(**info,reference_from_s49=prior,**meta,best_ties=ties,naming_ties=len(names),
                      signed_rows=sum(matches)/len(names),held_blocks=len(q),events=sum(valid),mistakes=sum(wrong),
                      **{x:s.mean() for x,s in by[ref].items()}))
        curves.extend([dict(**info, **{('selected_start' if k=='selected' else k):v for k,v in t.items()}) for t in log])
    effects=[]
    for base in [second,prior]:
        for metric,s in by[active].items():
            b=by[base][metric]
            diff=b-s if metric in ['cost','goal_on_miss'] else s-b
            effects.append(dict(**key,metric=metric,model=active,base=base,
                    comparison='runner_up' if len(effects)<4 else 'known',
                    primary=len(effects)<4 and metric=='cost' and key['split']=='primary',
                    better_mean=s.mean(),base_mean=b.mean(),**describe(diff)))
    return fits,vects,curves,effects

def run(base,dest,threads):
    dest.mkdir(exist_ok=True,parents=True)
    data=[[],[],[],[]]
    for key,a,b,prior,_ in plans():
        train=assemble(list(streams(base,key,a)),2)
        fits=estimate(train,threads)
        del train
        gc.collect()
        test=assemble(list(streams(base,key,b)),3)
        result=compare(key,fits,test,prior)
        for rows,part in zip(data,result,strict=True):rows.extend(part)
        print(key['dataset'],key['split'],key['task'],result[0][0]['ref'],result[0][0]['reached'],flush=True)
        del test
        gc.collect()
    fits,weights,trace,effect=map(pd.DataFrame,data)
    assert effect.primary.sum()==6
    effect.loc[effect.primary,'holm']=holm(effect.loc[effect.primary,'p'])
    prev=pd.read_csv(ROOT/'results/S49/agreement.csv').query('metric=="reached"')
    chk=fits[fits.ref==fits.reference_from_s49].merge(prev,on=['dataset','task','split'],validate='one_to_one')
    assert len(chk)==11
    np.testing.assert_allclose(chk.reached,chk.new,atol=1e-9)
    for name,t in [('profiles',fits),('weights',weights),('trace',trace),('contrasts',effect)]:
        t.to_csv(dest/(name+'.csv'),index=False)
    print(fits[fits.selected][['dataset','task','split','ref','signed_rows','cost','reached','misses','goal_on_miss']].round(5).to_string(index=False))
    print(effect[effect.primary][['dataset','task','model','base','estimate','lo','hi','holm']].round(6).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
