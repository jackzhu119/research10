"""S28. Identify on run 2 from time alone, score on run 3, reset each block."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from terminal_order import MODELS,trajectories,measurements,calibrate,weights
from transport_replay import MAPS,groups,ledger
from public_files import rows
from reconstruct import FIRST
from stats_common import describe,holm

ROOT=Path(__file__).resolve().parents[1]
ALL_MAPS=tuple(MAPS)

def stieger(base,visits,hide=False):
    for (p,v),_ in sorted(rows().items()):
        if v not in visits:continue
        with np.load(base/'spectral'/f'V{v:02d}/S{p:02d}.npz') as q:
            k=q['keys'];assert q['first']==FIRST
            ix=np.flatnonzero(k[:,1]==3);assert len(ix)==150
            amp=np.sqrt(q['power'][ix,1-FIRST:]);k=k[ix]
        if hide:
            with np.load(base/'posterior'/f'V{v:02d}/S{p:02d}.npz') as q:
                assert q['first']==FIRST and q['sensors'].tolist()==['P3','P4','PZ','POZ']
                np.testing.assert_array_equal(q['keys'],k)
                amp=np.concatenate([amp,np.sqrt(q['power'][:,1-FIRST:])],axis=-1)
        for number,ids in enumerate(np.split(np.arange(len(k)),2),1):
            t=k[ids]
            assert len(t)==75 and np.all(np.diff(t[:,0])==1)
            assert np.all(t[:,2]==t[0,2]+np.arange(75)//25)
            assert np.all((t[:,6]%40==0)&(t[:,6]>0))
            if not all(np.isfinite(amp[i,:k[i,6]//40]).all() for i in ids):
                raise ValueError(f'non-finite component in S{p} V{v} block {number}')
            maps=ALL_MAPS if hide else ('MI',)
            mat=np.array([MAPS[m] for m in maps]).reshape(-1,6)[:,:amp.shape[2]].T
            x=[(amp[i,:k[i,6]//40]@mat).reshape(-1,len(maps),2) for i in ids]
            meta=dict(person=p,visit=v,task='MI',block=number,regular=True)
            yield meta,x,t[:,4],t[:,5],25,25,maps

def forenzo(base,source):
    src,meta=ledger(source)
    mat=np.array(list(MAPS.values())).reshape(-1,6).T
    for info,events,start in groups(base,src,meta):
        if info['axis']!='2D':continue
        x=[(a@mat).reshape(len(a),len(MAPS),2) for r,s,a,y,u in events]
        commands=np.array([y for r,s,a,y,u in events]);edges=np.array([u for r,s,a,y,u in events])
        second=sum(e[0]==2 for e in events)
        assert all(e[0]==3 for e in events[start+second:])
        yield info,x,commands,edges,start,second,ALL_MAPS

def pick(record,ncal,indices,edges):
    # Labels enter a separate supervised control only after all blind weights exist.
    w,losses=calibrate(record,slice(0,ncal),indices)
    k=len(indices)
    w['average']=np.ones(k)/k
    known=np.flatnonzero(edges[:ncal]>0)
    if len(known):
        acc=record['answer'][known,:,edges[known]-1][:,indices].mean(0)
        w['supervised']=weights(-acc)
    else:w['supervised']=w['average']
    return w,losses

def estimate_one(item):
    meta,x,cmd,edge,start,ncal,maps=item
    rec=measurements(trajectories(x,cmd,start))
    all_idx=np.arange(rec['peak'].shape[1])
    assigned=np.arange(len(MODELS))+maps.index(meta['task'])*len(MODELS)
    assert len(rec['length'])==len(x)-start
    schedules=[('known',assigned)]
    if len(maps)>1:schedules.append(('hidden',all_idx))
    events=[];mass=[];elig=[]
    j=start+ncal
    e=edge[j:];c=cmd[j:];slot=np.arange(len(e))
    for scope,indices in schedules:
        w,losses=pick(rec,ncal,indices,edge[start:j])
        tags=dict(**meta,setting=scope)
        elig.append(dict(**tags,history=start,calibration=ncal,early=int(sum(rec['length'][:ncal]<151)),
                     test=len(e),reached=int(sum(e>0)),errors=int(sum((e>0)&(e!=c))),ties=int(sum(w['order']>0))))
        for m,ix in enumerate(indices):
            sensor=maps[ix//len(MODELS)];ref=MODELS[ix%len(MODELS)]
            mass.append(dict(**tags,reference=ref,mapping=sensor,matched=sensor==meta['task'],
                         **{k:v[m] for k,v in w.items() if k!='average'},**{'cost_'+k:v[m] for k,v in losses.items()}))
        full={k:np.bincount(indices,weights=v,minlength=len(all_idx)) for k,v in w.items()}
        for a,b in zip(assigned,MODELS):full[b]=np.eye(len(all_idx))[a]
        if 'sum' in maps and meta['task']=='MIOSA':
            full['sum_own']=np.eye(len(all_idx))[maps.index('sum')*len(MODELS)+MODELS.index('own')]
        for horizon,src in [('end','answer'),('1000','early')]:
            z=rec[src][ncal:]
            supported=np.isfinite(z).all(axis=(1,2))
            assert np.array_equal(supported,(rec['length'][ncal:]>25) if src=='early' else np.ones(len(e),bool))
            if not supported.any():continue
            score=z[slot,:,e-1]
            goal=z[slot,:,c-1]
            hit=(e==c);wrong=(e>0)&(~hit)
            for metric,ok,outcome in [('reached',e>0,score),('goal',c>0,goal),('on_errors',wrong,score),
                                      ('goal_on_errors',wrong,goal),('on_hits',hit,score)]:
                use=ok&supported
                if not use.any():continue
                sums=outcome[use].sum(axis=0)*100
                events.append(dict(**tags,metric=metric,horizon=horizon,events=int(use.sum()),
                            **{k:sums@v for k,v in full.items()}))
    return events,mass,elig

def summarize(records,dataset,out):
    tags=['task','setting','metric','horizon']
    methods=['order','average','supervised','terminal','within','reverse',*MODELS]
    rows=[];stats=[]
    for (task,scope,metric,h),g in records.groupby(tags):
        values=methods+(['sum_own'] if task=='MIOSA' else [])
        b=g.groupby('person')[['events']+values].sum()
        a=b[values].div(b.events,axis=0)
        for k in values:
            q=a[k]
            if len(q)<2:continue
            m=dict(task=task,setting=scope,metric=metric,horizon=h,method=k)
            rows.append(dict(**m,events=int(b.events.sum()),n=len(q),mean=q.mean(),sd=q.std(),median=q.median(),
                             pooled=g[k].sum()/b.events.sum(),minimum=q.min(),maximum=q.max()))
            if k=='order' or metric!='reached':continue
            main=scope=='known' and task=='MI' and h=='end' and k in ('F','P')
            stats.append(dict(**m,primary=main,**describe(a.order-q)))
    a=pd.DataFrame(rows);b=pd.DataFrame(stats)
    a.to_csv(out/'scores.csv',index=False)
    b.to_csv(out/'contrasts.csv',index=False)
    key=a[(a.metric=='reached')&(a.horizon=='end')]
    print(dataset,key.pivot(index=['task','setting'],columns='method',values='mean').round(2).to_string())
    return b[b.primary].assign(dataset=dataset)

def analyze(dataset,generator,dest):
    dest.mkdir(exist_ok=True,parents=True)
    perf=[];assignment=[];eligibility=[]
    for item in generator:
        events,mass,eligible=estimate_one(item)
        perf.extend(events);assignment.extend(mass);eligibility.extend(eligible)
    e=pd.DataFrame(eligibility);b=pd.DataFrame(assignment)
    group=['task','setting'];which=group+['reference','mapping']
    mcols=['order','average','supervised','terminal','within','reverse']
    measures=[k for k in mcols if k!='average']+[k for k in b.columns if k.startswith('cost_')]
    s=b.groupby(which+['person'])[measures].mean().groupby(which).mean()
    s.to_csv(dest/'selection.csv')
    q=e.groupby(group).agg(people=('person','nunique'),blocks=('person','size'),history=('history','sum'),
        calibration=('calibration','sum'),early=('early','sum'),test=('test','sum'),reached=('reached','sum'),
        errors=('errors','sum'),tied_blocks=('ties',lambda x:sum(x>1)),missing_early=('early',lambda x:sum(x==0)))
    q.to_csv(dest/'coverage.csv')
    # No person-level scores or identifiers in outputs.
    assert np.allclose(s.groupby(group).order.sum(),1)
    return summarize(pd.DataFrame(perf),dataset,dest)

def run(base,out,early=False):
    if early:
        a=analyze('Stieger V1-4',stieger(base,range(1,5)),out/'Stieger_early')
        b=analyze('Stieger hidden V1-4',stieger(base,range(1,5),True),out/'Stieger_hidden')
        np.testing.assert_allclose(a.estimate,b.estimate,rtol=0,atol=1e-12)
        assert len(a)==2
        filename='transport.csv'
    else:
        a=pd.concat([analyze('Stieger V5-11',stieger(base,range(5,12)),out/'Stieger'),
                     analyze('Forenzo',forenzo(base,ROOT/'results/S27/source.csv'),out/'Forenzo')],ignore_index=True)
        assert len(a)==4
        filename='family.csv'
    a['holm']=holm(a.p)
    a.to_csv(out/filename,index=False)
    print(a[['dataset','method','n','estimate','lo','hi','positive','holm']].round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--early',action='store_true')
    a=p.parse_args()
    run(a.base,a.out,a.early)
