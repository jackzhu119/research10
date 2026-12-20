"""Empirical validation of the joint, unlabelled time-and-sensor inversion."""
from dataclasses import replace
from pathlib import Path
import sys,gc
import numpy as np
import pandas as pd
from blind_sparse import learn,name,forecast,route,views
from wide_data import fer_blocks,template,LABELS
from wide_moments import assemble
from mixed_evaluation import score_test,contingency,adjusted_rand,match
from stats_common import describe

def raw(base):
    parts=[]
    for task in ['MI','MIOSA','MIOSA1','MIOSA2','OSA']:
        parts.extend((task,b) for b in fer_blocks(base,range(1,26),task))
    assert len(parts)==369
    return parts

def scramble(b,r):
    index=r.permutation(len(LABELS))
    return replace(b,steps=[x[:,index] for x in b.steps],pre=b.pre[:,:,index,:])

def order(parts,odd,seed,null):
    keep=[x for x in parts if x[1].person%2==int(odd)]
    rng=np.random.default_rng(seed)
    chosen=[keep[j] for j in rng.permutation(len(keep))]
    if null:chosen=[(key,scramble(b,rng)) for key,b in chosen]
    return np.array([key for key,b in chosen]),[b for key,b in chosen]

def extract(tags,modes,naming,dictionary):
    rows=[]
    for h,(m,T) in enumerate(zip(modes,naming,strict=True)):
        t=dictionary[h] if dictionary is not None else ''
        bench=template(t) if t else None
        for j,perm in enumerate(T):
            for a,w in enumerate(perm.T@m.w):
                rows.append(dict(**tags,cluster=h,matched=t,ref=m.ref,ties=len(T),orientation=j,
                 axis='xy'[a],source_axis='xy'[np.abs(perm[:,a]).argmax()],
                 signed_match=np.array_equal(w,bench[a]) if t else None,nonzero=np.count_nonzero(w),
                 **dict(zip(LABELS,w.astype(int)))))
    return rows

def experiment(parts,split,null,threads):
    primary=split=='primary'
    design='scrambled' if null else 'shared'
    key=dict(split=split,design=design)
    tr,blocks=order(parts,primary,520001,null)
    te,held=order(parts,not primary,520002,null)
    assert not {q.person for q in blocks}&{q.person for q in held}
    train=assemble(blocks,2)
    bank=views(train)
    model,assigned,log,single=learn(bank,threads)
    naming=name(bank,train.cmd,model,assigned)
    pooled=name(bank,train.cmd,single,np.zeros(len(assigned),int))
    del bank,train,blocks
    gc.collect()
    new=assemble(held,2)
    mat=route(new,model)
    selected=mat.argmin(1)
    del new
    gc.collect()
    test=assemble(held,3)
    output=dict(Mixture=forecast(test,model,naming,selected),
                Single=forecast(test,single,pooled,np.zeros(len(selected),int)))
    # Start evaluation only after both models and all predictions are fixed.
    levels=np.unique(tr)
    assert len(levels)==len(model) and np.array_equal(levels,np.unique(te))
    legend=match(contingency(tr,assigned,levels),levels)
    counts=[];conf=[]
    for phase,labels,indices in [('train',tr,assigned),('test',te,selected)]:
        table=contingency(labels,indices,levels)
        counts.append(dict(**key,phase=phase,blocks=len(labels),correct=sum(legend[indices]==labels),
                   accuracy=100*np.mean(legend[indices]==labels),ari=adjusted_rand(table),
                   objective=log[-1]['cost'] if phase=='train' else mat.min(1).mean(),
                   tie_count=None if phase=='train' else int(sum((mat==mat.min(1,keepdims=True)).sum(1)>1))))
        for j,row in enumerate(table):conf.append(dict(**key,phase=phase,cluster=j,matched=legend[j],**dict(zip(levels,row))))
    params=extract(dict(**key,method='Mixture'),model,naming,legend)+extract(dict(**key,method='Single'),single,pooled,None)
    scores=[dict(design=design,**row) for row in score_test(test,split,te,output)]
    for row in scores:row['primary']=row['primary'] and not null
    good=test.actual>0
    by=pd.DataFrame({k:100*p[np.arange(len(test.n)),test.actual-1][good] for k,(p,_) in output.items()}).groupby(test.person[good]).mean()
    comp=dict(**key,model='Mixture',base='Single',primary=primary and not null,**describe(by.Mixture-by.Single))
    return [counts,conf,params,scores,[comp],[dict(**key,**l) for l in log]]

def run(base,dest,threads,subset='all'):
    dest.mkdir(parents=True,exist_ok=True)
    parts=raw(base)
    paths=['identification','confusion','weights','scores','changes','convergence']
    data=[[] for _ in paths]
    for s,null in [('primary',False),('reverse',False),('primary',True)]:
        tag=s+('_scrambled' if null else '')
        if subset!='all' and subset!=tag:continue
        result=experiment(parts,s,null,threads)
        for buf,group,path in zip(data,result,paths,strict=True):
            buf.extend(group)
            pd.DataFrame(buf).to_csv(dest/(path+'.csv'),index=False)
        print(pd.DataFrame(result[0]).round(5).to_string(index=False))
        print(pd.DataFrame(result[3]).query('task=="all"').pivot(index='metric',columns='method',values='mean').round(4).to_string())
        print(pd.DataFrame(result[4]).round(4).to_string(index=False),flush=True)
        gc.collect()

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),*sys.argv[4:])
