"""S159/160. Pre-locked binary predictions from a hidden origin or a known clock.

Only the training portion is labelled to fit the classifier. No test label
is an argument of any inference function. Preserve real runs and rates.
"""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from translation import train
from quota import normalize,outcomes
from unknown_order import replay,fraction
from mi_four import tangent
from blind_energy import score
from blind_energy_eval import masked
from longitudinal_clock import pair_counts
from multisite_source import sha,ROOT
from stats_common import describe,holm

def ticks(cue,rate,period):
    if rate<=0 or period<=0:raise ValueError
    delta=np.rint(np.diff(cue)/rate/period).astype(int)
    if np.min(delta)<1:raise ValueError('Clock cannot be mapped to whole trials')
    return np.r_[0,delta.cumsum()]

def left_edge(clock):
    return np.r_[False,(np.diff(clock)==1)&(clock[1:]%2==1)]

def sequential(r,g,clock):
    k=2;n=len(r);row=np.arange(n)
    if r.shape!=(n,k) or g.shape!=(k,k) or clock.shape!=(n,):raise ValueError
    raw=r-.5*np.diag(g)
    delta=np.r_[np.zeros((1,k)),r.cumsum(0)[:-1]/np.arange(1,n)[:,None]]
    unary=normalize(raw-delta)
    out=dict(unary=unary,standard=normalize(raw))
    for tag,phase in [('timed',clock),('row',row),('wrong',clock+1)]:
        j=np.flatnonzero(left_edge(phase))
        # Given the previous member, opposite labels give the score difference.
        z=unary.copy()
        z[j]=normalize(raw[j]-raw[j-1])
        out[tag]=z
    j=np.flatnonzero(left_edge(clock))
    history=np.full_like(unary,-np.log(2.))
    history[j]=unary[j-1,::-1]
    out['history']=history
    return out

def hidden(r,g,features):
    masks=masked(features,2)
    a=score(masks,2)
    for c,u in enumerate(masked(r,2)):
        choices,expert,final,h=replay(u,g)
        yield c,a[c],final,choices

def read(folder,p):
    rows=pd.read_csv(folder/'receipts.csv')
    for r in rows[rows.person==p].itertuples():
        src=folder/r.file
        if sha(src)!=r.sha256 or src.stat().st_size!=r.bytes:raise ValueError
        with np.load(src) as v:
            assert v['y'].shape==(r.n,)
            yield r.day,r.run,{k:v[k] for k in v.files}

def events(index,r,vote):
    for method,a in vote.items():
        u=outcomes(r,a)
        yield dict(**index,method=method,n=len(r),**{m:t.mean() for m,t in u.items()})

def collect(args):
    key,folder,p,dest=args
    calibration=[];test=[]
    for d,h,v in read(folder,p):
        if (d==1 if key=='NET' else h==0):calibration.append(v)
        else:test.append((d,h,v))
    assert (len(calibration),len(test))==((6,18) if key=='NET' else (1,6))
    period=float(np.median(np.concatenate([np.diff(v['cue'])/v['fs'] for v in calibration])))
    y=np.concatenate([v['y'] for v in calibration])
    model={a:train(np.concatenate([v[a] for v in calibration]),y,2) for a in ['task','early','pre']}
    payload=dict(y_train=y,period=period)
    for name,t in model.items():
        for field,b in dict(**vars(t.model),center=t.center,G=t.G,a=t.a,held=t.held,fold=t.fold).items():
            payload[name+'_'+field]=b
    records=[];scores=[];phases=[];allies=[];full=[]
    for d,h,v in test:
        who=dict(person=p,day=d,run=h);tag=f'd{d}r{h}_'
        clock=ticks(v['cue'],float(v['fs']),period)
        nominal=np.arange(len(clock))
        # No target fields in calculation of any predictions.
        comparisons={}
        for name,t in model.items():
            r=t.predict(v[name])*t.a;g=t.G*t.a
            blind=tangent(v[name],np.eye(13))
            choices=sequential(r,g,clock)
            mixtures=list(hidden(r,g,blind))
            comparisons[name]=(choices,mixtures,r,g)
        # Release outcomes only to evaluation from this point on.
        target=v['y']
        pair=left_edge(clock);row_pair=left_edge(nominal)
        row_n,row_bad=pair_counts(target,nominal)
        timed_n,timed_bad=pair_counts(target,clock)
        changed=pair!=row_pair
        same=np.r_[False,v['stim'][1:]==v['stim'][:-1]]
        records.append(dict(**who,period=period,n=len(clock),clock_skips=int(clock[-1]+1-len(clock)),
                changed=int(changed.sum()),row_n=row_n,row_bad=row_bad,timed_n=timed_n,timed_bad=timed_bad,
                aligned_same=int((pair&same).sum()),cross_same=int((left_edge(clock+1)&same).sum())))
        for k in ('cue','stim','y','feedback','end'):
            if k in v:payload[tag+k]=v[k]
        payload[tag+'clock']=clock
        for name,(choices,mixtures,r,g) in comparisons.items():
            base=dict(**who,signal=name)
            prefix=tag+name+'_'
            payload[prefix+'r']=r
            for method,lp in choices.items():
                payload[prefix+method]=lp
                z=outcomes(target,lp)
                for scope,i in [('all',np.ones(len(clock),bool)),('paired',pair),('unpaired',~pair),
                     ('changed',changed),('routine',~changed),('same_context',same&pair),
                     ('shift_same_context',left_edge(clock+1)&same)]:
                    if not i.any():continue
                    scores.append(dict(**base,scope=scope,method=method,n=i.sum(),
                                  **{m:t[i].mean() for m,t in z.items()}))
                if name=='task' and key=='Brandl':
                    for a in np.unique(v['stim']):
                        i=v['stim']==a
                        allies.append(dict(**base,condition=a,method=method,n=i.sum(),
                                     **{m:t[i].mean() for m,t in z.items()}))
            for c,a,b,combo in mixtures:
                end=c+len(combo['unary'])
                flag=dict(**base,crop=c,continuous=not changed.any())
                for method,s in [('untrained',a),('trained',b[0]),('iid',b[1])]:
                    phases.append(dict(**flag,method=method,accuracy=100*fraction(s,c),difference=s[c]-s[1-c]))
                    payload[prefix+f'phase{c}_'+method]=s
                for method,w in combo.items():
                    payload[prefix+f'mix{c}_'+method]=w
                full.extend(events(flag,target[c:end],combo))
    f=dest/f'{key}-{p:02}.npz'
    np.savez_compressed(f,**payload)
    rec=dict(study=key,person=p,file=f.name,bytes=f.stat().st_size,sha256=sha(f),
             n_train=len(y),n_test=sum(len(t['y']) for d,h,t in test))
    return records,scores,phases,full,allies,rec

def by_subject(t,keys,metrics=('accuracy','log_score','brier')):
    t=t.copy()
    for m in metrics:t[m]*=t.n
    v=t.groupby(['person']+keys)[[*metrics,'n']].sum()
    for m in metrics:v[m]/=v.n
    return v.reset_index()

def estimate(g,cluster,keys,metrics):
    t=g[g.person.isin(cluster)].copy();t['unit']=t.person.map(cluster)
    h=t.groupby(keys+['unit'])[metrics].mean().reset_index()
    b=h.groupby(keys)[metrics].mean();b['units']=h.groupby(keys).size()
    if 'n' in t:b['events']=t.groupby(keys).n.sum()
    return h,b.reset_index()

def groups(base,key):
    if key=='Brandl':return {'main':{p:p for p in range(1,17)}}
    z=pd.read_csv(base/'NetCheck/crosswalk.csv')
    overlap=set(z[z.digest.duplicated(False)].person)
    excluded=set(z[z.self_copy].person)
    m=z.groupby('person').cluster.first().to_dict()
    main={p:p for p in m if p not in overlap}
    assert len(main)==14 and excluded=={7}
    return dict(main=main,release={p:p for p in m},
       component={p:q for p,q in m.items() if p not in excluded})

def show(base,folder,key,dest):
    dest.mkdir(exist_ok=True,parents=True)
    clock,t,phase,online=[pd.read_csv(folder/(name+'.csv')) for name in ['clock','trial','phase','online']]
    features=['accuracy','log_score','brier']
    buckets=['signal','scope','method'];pairs=['signal','method']
    u=by_subject(t,buckets);o=by_subject(online,pairs)
    v=phase.groupby(['person']+pairs)[['accuracy','difference']].mean().reset_index()
    q=phase[phase.continuous].groupby(['person']+pairs)[['accuracy','difference']].mean().reset_index()
    tables={s:[] for s in ['task','phase','hidden','continuous','calendar']}
    contrasts=[]
    for cohort,cluster in groups(base,key).items():
        d={}
        for name,frame,indices,w in [('task',u,buckets,features),('phase',v,pairs,['accuracy','difference']),
                                      ('hidden',o,pairs,features),('continuous',q,pairs,['accuracy','difference'])]:
            h,b=estimate(frame,cluster,indices,w)
            tables[name].append(b.assign(cohort=cohort))
            d[name]=h[h.signal=='task'].set_index(['method','unit']) if name!='task' else h[(h.signal=='task')&(h.scope=='all')].set_index(['method','unit'])
        c=clock[clock.person.isin(cluster)]
        totals=c[['n','clock_skips','changed','row_n','row_bad','timed_n','timed_bad','aligned_same','cross_same']].sum()
        tables['calendar'].append(pd.DataFrame([dict(cohort=cohort,identifiers=c.person.nunique(),runs=len(c),
                changed_runs=(c.changed>0).sum(),**totals)]))
        if cohort!='main':continue
        a=d['task'];b=d['hidden'];r=d['phase']
        diffs=[('untrained','accuracy',r.loc['untrained'].accuracy-50),
               ('trained','accuracy',r.loc['trained'].accuracy-50),
               ('timed','accuracy',a.loc['timed'].accuracy-a.loc['unary'].accuracy),
               ('hidden','accuracy',b.loc['invariant'].accuracy-b.loc['unary'].accuracy),
               ('timed','log_score',a.loc['timed'].log_score-a.loc['unary'].log_score),
               ('phase_vs_iid','accuracy',r.loc['trained'].accuracy-r.loc['iid'].accuracy),
               ('timed_vs_row','accuracy',a.loc['timed'].accuracy-a.loc['row'].accuracy),
               ('timed_vs_wrong','accuracy',a.loc['timed'].accuracy-a.loc['wrong'].accuracy),
               ('hidden_vs_static','accuracy',b.loc['invariant'].accuracy-b.loc['static'].accuracy),
               ('hidden_vs_iid','accuracy',b.loc['invariant'].accuracy-b.loc['iid'].accuracy),
               ('hidden_vs_static','log_score',b.loc['invariant'].log_score-b.loc['static'].log_score)]
        for j,(effect,metric,x) in enumerate(diffs):
            contrasts.append(dict(contrast=effect,metric=metric,primary=j<5,**describe(x)))
    for name,a in tables.items():
        w=pd.concat(a);w.to_csv(dest/(name+'.csv'),index=False)
        if name=='calendar':print(w.to_string(index=False))
        else:
            x=w[w.signal=='task']
            if name=='task':x=x[x.scope=='all']
            print(name,x.pivot(index='method',columns='cohort',values='accuracy').round(3).to_string())
    h=pd.DataFrame(contrasts)
    h['test']=np.where(np.isfinite(h.p),'t','sign')
    h.loc[h.primary,'holm']=holm(h.p.fillna(h.sign_p)[h.primary])
    h.loc[h.primary,'sign_holm']=holm(h.sign_p[h.primary])
    h.to_csv(dest/'effects.csv',index=False)
    print(h[h.primary][['contrast','metric','estimate','lo','hi','positive','holm','sign_holm']].round(5).to_string(index=False))
    if key=='Brandl':
        v=by_subject(pd.read_csv(folder/'context.csv'),['condition','method'])
        v.groupby(['condition','method'])[features].mean().to_csv(dest/'contexts.csv')
def run(base,key,folder,dest):
    folder.mkdir(exist_ok=True,parents=True)
    inp=base/(key+'Inputs')
    end={'NET':19,'Brandl':16}[key]
    with ProcessPoolExecutor(3) as ex:results=list(ex.map(collect,[(key,inp,p,folder) for p in range(1,end+1)]))
    for j,name in enumerate(['clock','trial','phase','online','context','receipts']):
        rows=[r[-1] for r in results] if j==5 else [row for result in results for row in result[j]]
        if rows:pd.DataFrame(rows).to_csv(folder/(name+'.csv'),index=False)
    show(base,folder,key,dest)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],*map(Path,sys.argv[3:]))
