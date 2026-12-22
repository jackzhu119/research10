"""S172. Exact stop-dependent partitions, scored before viewing current duration."""
from pathlib import Path
import hashlib,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from stopped_pairs import engine,tree,audit,views,product_check
from digital_partitions import library
from fixed_observation import physio
from fixed_drive import rightward
from stats_common import describe,holm

def unit(job):
    root,ds,p,flag,signature=job
    if ds=='Rest':
        with np.load(root/'rest171'/f'R{p:03}.npz') as v:
            assert hashlib.sha256(v['amp'].tobytes()).hexdigest()==signature
            x=rightward(v['amp'])
    else:x=physio(root/'physio128',p,ds)[:36]
    x=x[:,:99].copy()
    assert x.shape==(36,99)
    rng=np.random.default_rng([172,p,{'Rest':1,'MI':2,'ME':3}[ds]])
    records=[]
    for s in [False,True]:
        levels=tree(x,stop=s)
        for code in [0,2**17-1,rng.integers(2**17)]:audit(levels,x,code,stop=s)
        n,d,j=product_check(levels[:7])
        for t in views(levels,s):
            records.append(dict(dataset=ds,person=p,standard=int(flag),stop=int(s),small_orders=n,
                    small_outputs=d,small_cells=j,**t))
    return records

MEASURES=['hard','mode','target','increment','new_target','extra_past']
MOTION=['ticks_first','ticks_second','contact_first','contact_second','correct_first','correct_second',
        'random_second','invalid_first','invalid_second']
def summarize(t,root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    assert len(t)==(165+2*109)*17*2*5
    ids=['dataset','person','standard','stop','view']
    g=t.groupby(ids)
    z=g[MEASURES].mean().join(g[['bits','forced','unique']].last())
    p=z.reset_index()
    a=p[(p.stop==0)&(p['view']=='open')&(p.dataset=='Rest')].sort_values('person')
    q=pd.read_csv(root/'s171/current.csv')
    q=q[q['view']=='open'].groupby('person')
    w=q[['hard','mode']].mean().join(q[['bits','forced','unique']].last())
    np.testing.assert_allclose(a[list(w.columns)],w,rtol=0,atol=1e-12)
    b=t[t.stop.eq(1)&(t['view']=='open')]
    r=b.groupby(['dataset','person','standard'])[MOTION].mean()
    r.groupby(['dataset']).mean().to_csv(dest/'motion.csv')
    out=[]
    for ds,v in p.groupby('dataset'):
        rate=v.pivot(index='person',columns=['stop','view'],values='hard')
        terms={'uniform':rate[1,'open']-.5,'current':rate[1,'open']-rate[1,'current'],'fixed':rate[1,'open']-rate[0,'open']}
        for key,y in terms.items():out.append(dict(dataset=ds,comparison=key,**describe(y)))
    e=pd.DataFrame(out);e['holm']=holm(e.p);e['sign_holm']=holm(e.sign_p)
    e.to_csv(dest/'effects.csv',index=False)
    v=pd.concat([p,p[(p.dataset=='Rest')&p.standard.eq(1)].assign(dataset='Rest160')])
    s=v.drop(columns=['person','standard']).groupby(['dataset','stop','view']).mean()
    s.to_csv(dest/'scores.csv')
    t[t.stop==1].groupby(['dataset','probe','view'])[MEASURES+['bits','forced','unique']].mean().to_csv(dest/'curves.csv')
    c=t[t.probe.eq(2)&(t['view']=='open')].groupby(['dataset','stop'])[['small_orders','small_outputs','small_cells']].sum()
    c.to_csv(dest/'product.csv')
    print(s.loc[('Rest',),:].round(6).to_string())
    print(r.groupby(['dataset']).mean().round(6).to_string())
    print(e[['dataset','comparison','estimate','lo','hi','positive','holm','sign_holm']].round(7).to_string(index=False))

def run(root,log,dest,workers):
    engine();library()
    h=pd.read_csv(root/'rest171/headers.csv')
    a=pd.concat([pd.read_csv(root/'rest171'/f'audit-{n:02}.csv') for n in range(1,6)])
    assert h.standard.tolist()==a.standard.tolist()
    jobs=[(root,'Rest',v.person,v.standard,v.packets) for v in a.itertuples()]
    jobs.extend((root,ds,p,1,None) for ds in ['MI','ME'] for p in range(1,110))
    with ProcessPoolExecutor(workers) as pool:
        t=pd.DataFrame([r for rows in pool.map(unit,jobs) for r in rows])
    log.mkdir(exist_ok=True,parents=True)
    t.to_csv(log/'results.csv',index=False)
    summarize(t,root,dest)

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
