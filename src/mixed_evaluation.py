"""S44. Names and outcomes are joined after the blind physical outputs are computed."""
from pathlib import Path
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from inverse_data import process,Sufficient
from inverse_projection import cosines,unit
from stop_mixture import learn,refit,costs,name_models,forecast
from stream_input import forenzo,ROOT
from controller import MAPS
from stats_common import describe
SENSORS=['C3','C4','P3','P4','PZ','POZ']

def combine(blocks,rng,odd):
    subset=[(name,x) for name,x in blocks if (x.person[0]%2==1)==odd]
    order=rng.permutation(len(subset))
    meta=[subset[j][0] for j in order]
    d=Sufficient.concatenate([subset[j][1] for j in order])
    # Replace source-order indices before handing the sufficient summaries to fitting.
    d.block=np.repeat(np.arange(len(order)),50)
    return np.array(meta),d.subset(d.run==2),d.subset(d.run==3)

def contingency(true,k,levels):
    a=np.zeros((len(levels),len(levels)),int)
    np.add.at(a,(k,np.searchsorted(levels,true)),1)
    return a

def adjusted_rand(a):
    pairs=lambda n:n*(n-1)/2
    m=pairs(a.sum())
    q=pairs(a.sum(0)).sum()
    p=pairs(a.sum(1)).sum()
    expect=q*p/m
    return (pairs(a).sum()-expect)/(.5*(q+p)-expect)

def match(a,levels):
    i,j=linear_sum_assignment(-a)
    assert np.array_equal(i,np.arange(len(levels)))
    return levels[j]

def benchmark(test,arm,split):
    # The task-specific reference is available only to this post hoc comparator.
    df=pd.read_csv(ROOT/'results/S42/weights.csv')
    g=df[(df.dataset=='Forenzo')&(df.split==split)&df.selected]
    w=[];labels,indices=np.unique(arm,return_inverse=True)
    t=[]
    for qa in labels:
        a=g[g.task==qa].sort_values('axis')
        assert len(a)==2
        perm=np.argsort(a.source_axis.to_numpy())
        w.append(a[SENSORS].to_numpy()[perm])
        t.append(np.eye(2)[perm][None,...])
    return forecast(test,w,t,indices)

def score_test(test,tag,truth,pred):
    labels=truth[test.block]
    answers=test.actual
    error=(answers>0)&(answers!=test.cmd)
    row=np.arange(len(answers))
    records=[]
    for task,f in [('all',np.ones(len(row),bool))]+[(s,labels==s) for s in np.unique(labels)]:
        for key,sel in [('reached',answers>0),('on_miss',error),('goal_on_miss',error),('goal_all',np.ones(len(f),bool)),('cost',np.ones(len(f),bool))]:
            mask=f&sel;y=test.cmd if key.startswith('goal') else answers
            q={}
            for name,(p,loss) in pred.items():
                s=p[row,y-1]*100 if key!='cost' else loss[test.block]
                q[name]=s[mask]
            d=pd.DataFrame(q).groupby(test.person[mask]).mean()
            for name,x in d.items():
                records.append(dict(split=tag,task=task,metric=key,method=name,
                               n=len(d),events=int(mask.sum()),mean=x.mean(),sd=x.std(),median=x.median(),
                               primary=tag=='primary' and task=='all' and key=='reached' and name=='Single'))
    return records

def run(base,dest,jobs):
    dest.mkdir(exist_ok=True,parents=True)
    totals=[];vectors=[];trace=[];cells=[];effects=[];ablations=[]
    with Pool(jobs) as pool:
        all_blocks=[(task,d) for (_,task),d in pool.imap(process,enumerate(forenzo(base)))]
        assert len(all_blocks)==369
        for j,name in enumerate(['primary','reverse']):
            seed=440000+j*10000
            rng=np.random.default_rng(seed)
            y,train,_=combine(all_blocks,rng,j==0)
            z,cal,test=combine(all_blocks,rng,j!=0)
            assert not set(train.person)&set(test.person)
            assert np.array_equal(cal.block,test.block)
            trainD=train.design('own');calD=cal.design('own');testD=test.design('own')
            model,task,records=learn(trainD,pool,seed)
            naming=name_models(trainD,train.cmd,model,task)
            trace.extend([dict(split=name,**t) for t in records])
            loss=costs(calD,model)
            guess=loss.argmin(1)
            single=[refit((trainD,seed+3000,None))]
            units=name_models(trainD,train.cmd,single,np.zeros(len(task),int))
            frozen=dict(Mixture=forecast(testD,model,naming,guess),
                        Single=forecast(testD,single,units,np.zeros(len(guess),int)))
            # Only the following evaluation may use the crosswalk between arms and blocks.
            labels=np.unique(y)
            assert np.array_equal(labels,np.unique(z))
            training=contingency(y,task,labels);held=contingency(z,guess,labels)
            arm=match(training,labels)
            for phase,k,g,true in [('train',training,task,y),('test',held,guess,z)]:
                totals.append(dict(split=name,phase=phase,blocks=len(true),correct=sum(arm[g]==true),
                     match=100*np.mean(arm[g]==true),adjusted_rand=adjusted_rand(k),
                     objective=records[-1]['objective'] if phase=='train' else loss.min(1).mean(),
                     ties=sum((loss==loss.min(1,keepdims=True)).sum(1)>1) if phase=='test' else np.nan))
                for l,arr in enumerate(k):
                    cells.append(dict(split=name,phase=phase,cluster=l,matched_arm=arm[l],**dict(zip(labels,arr))))
            for h,(w,r) in enumerate(zip(model,naming)):
                template=unit(np.array(MAPS['sum' if arm[h]=='MIOSA' else arm[h]]))
                for idx,t in enumerate(r):
                    for comp,vec in enumerate(t.T@w):
                        vectors.append(dict(split=name,cluster=h,axis='xy'[comp],assignment=arm[h],source_axis='xy'[abs(t[:,comp]).argmax()],
                            orientation=idx,ties=len(r),**dict(zip(SENSORS,vec)),cos=vec@template[comp],orbit=cosines(w,template).mean()))
            frozen['NamedFit']=benchmark(testD,z,name)
            effects.extend(score_test(test,name,z,frozen))
            good=test.actual>0
            P=pd.DataFrame({k:p[np.arange(len(test.n)),test.actual-1][good]*100 for k,(p,_) in frozen.items()}).groupby(test.person[good]).mean()
            for col in ['Single','NamedFit']:
                ablations.append(dict(split=name,model='Mixture',base=col,primary=name=='primary' and col=='Single',
                                      **describe(P.Mixture-P[col])))
    for f,rows in [('identification',totals),('weights',vectors),('convergence',trace),('confusion',cells),('scores',effects),('changes',ablations)]:
        pd.DataFrame(rows).to_csv(dest/(f+'.csv'),index=False)
    print(pd.DataFrame(totals).round(5).to_string(index=False))
    print(pd.DataFrame(effects).query('task=="all"').pivot(index=['split','metric'],columns='method',values='mean').round(4).to_string())

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
