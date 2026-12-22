"""S171. Check exact integer viability in independent resting EEG."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,hashlib
import numpy as np
import pandas as pd
from stats_common import describe,holm
from single_read import verify,packets,MATCH
from paired_feedback import native
from digital_partitions import library,partition
from fixed_observation import physio
from fixed_drive import rightward

def unit(job):
    root,ds,p,standard,signature=job
    rng=np.random.default_rng([171,p,{'MI':1,'ME':2,'Rest':3}[ds]])
    if ds=='Rest':
        with np.load(root/'rest171'/f'R{p:03}.npz') as v:
            assert hashlib.sha256(v['amp'].tobytes()).hexdigest()==signature
            x=rightward(v['amp'])
    else:
        x=physio(root/'physio128',p,ds)[:36]
    tags=dict(dataset=ds,person=p,standard=standard)
    q=[dict(**tags,**r) for r in verify(x,rng)]
    s=[]
    if ds=='Rest':
        s=[dict(**tags,**r) for r in partition(packets(x,MATCH),750,54.6,rng.integers(2,size=18),True)]
    return q,s

def summarize(t,q,dest):
    dest.mkdir(exist_ok=True,parents=True)
    assert (t.one<=t.prefix).all() and (t.prefix<=t.all_ticks).all()
    assert len(t)==(165+2*109)*7 and len(q)==165*3*17
    keys=['dataset','person','standard']
    pc=t.groupby(keys)
    s=pc[['one','prefix','all_ticks','contact']].sum()
    for a in ['one','prefix','all_ticks','contact']:s['all7_'+a]=pc[a].prod()
    s['zero_prefix']=pc.prefix.apply(lambda a:np.prod(1.-a))
    s['analog_nonsingular']=pc.analog.apply(lambda a:np.sum(a>0))
    s=s.reset_index()
    v=pd.concat([s,s[(s.dataset=='Rest')&s.standard.eq(1)].assign(dataset='Rest160')])
    w=v.drop(columns=['person','standard']).groupby('dataset').mean().join(v.groupby('dataset').size().rename('people'))
    w.to_csv(dest/'recovery.csv')
    t.groupby(['dataset','after','read_pair','older'])[['one','prefix','all_ticks','contact']].mean().to_csv(dest/'lag.csv')
    q.groupby(['view','probe'])[['bits','hard','mode','unique','forced','closed_change','open_change']].mean().to_csv(dest/'probe.csv')
    d=q[q['view']=='both'].groupby(['person','standard'])
    a=d[['hard','mode','open_change']].mean().join(d[['bits','forced','unique']].last())
    u=pd.DataFrame([dict(dataset=k,people=len(z),**z.mean().to_dict()) for k,z in [
        ('Rest',a),('Rest160',a.xs(1,level='standard'))]])
    u.to_csv(dest/'current.csv',index=False)
    e=[dict(dataset=k,test='prefix_one',**describe(g.prefix-g.one)) for k,g in s.groupby('dataset')]
    e.append(dict(dataset='Rest',test='current',**describe(a.hard-.5)))
    e=pd.DataFrame(e);e['holm']=holm(e.p);e['sign_holm']=holm(e.sign_p)
    e.to_csv(dest/'effects.csv',index=False)
    print(w.round(6).to_string());print(u.round(7).to_string(index=False));print(e.round(6).to_string(index=False))

def run(root,log,dest,workers):
    native();library()
    meta=pd.concat([pd.read_csv(root/'rest171'/f'audit-{k:02}.csv') for k in range(1,6)])
    jobs=[(root,'Rest',z.person,z.standard,z.packets) for z in meta.itertuples()]
    jobs.extend([(root,ds,p,1,None) for ds in ['MI','ME'] for p in range(1,110)])
    with ProcessPoolExecutor(workers) as pool:v,z=zip(*pool.map(unit,jobs),strict=True)
    t=pd.DataFrame(sum(v,[]));q=pd.DataFrame(sum(z,[]))
    log.mkdir(exist_ok=True,parents=True)
    t.to_csv(log/'reads.csv',index=False);q.to_csv(log/'current.csv',index=False)
    summarize(t,q,dest)

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
