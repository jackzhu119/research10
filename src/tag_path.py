"""S193. Prequential replay with no test-label adaptation of likelihoods or design."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from tag_evidence import WINDOWS,REGIONS,OMIT
from translation import slope
from order_generalize import read
from path_forecast import online,conditional,audit
from stats_common import describe,holm

N=(5,)*4
NUM=['slot','past','now','unary','total','old','current','history','choice','surprisal','forced','unary_score']
def samples(folder,log):
    data=read(folder)
    for analysis,omit in [('primary',OMIT),('all',())]:
        for mode in [1,2]:
            pool=[(p,r,d) for (s,p,h,r),d in sorted(data.items()) if p not in omit and d['mode']==mode]
            for person in sorted({p for p,r,d in pool}):
                tr=[d for p,r,d in pool if p!=person]
                te=[(r,d) for p,r,d in pool if p==person]
                assert len(te)==4 and len(tr)==4*(29-len(omit))
                archive=np.stack([d['y'] for d in tr])
                raw=np.concatenate([d['posterior_action_joint'] for d in tr])
                scale=slope(raw,archive.ravel())
                stack=np.stack([d[f'{area}_{window}_joint'] for area in REGIONS for window in WINDOWS for r,d in te])
                scores=online(stack*scale,N,archive)
                np.savez_compressed(log/f'{analysis}-{mode}-{person:02}.npz',scale=scale,archive=archive,
                    test_runs=[r for r,d in te],raw=stack,
                    **{method+'_'+k:v for method,a in scores.items() for k,v in a.items() if k!='unary'})
                # First access to tested labels
                i=0
                for area in REGIONS:
                    for window in WINDOWS:
                        for r,d in te:
                            y=d['y']
                            law=conditional(y,N,archive)
                            known='library' in law
                            for method,v in law.items():
                                out=audit(y,stack[i]*scale,{k:z[i] for k,z in scores[method].items()},v)
                                yield pd.DataFrame(dict(sample=analysis,mode=mode,region=area,window=window,
                                    person=person,run=r,method=method,known=known,scale=scale,
                                    position=np.arange(1,len(y)+1),label=y,**out))
                            i+=1
                assert i==len(stack)

def aggregate(t,keys):
    q=t.groupby(keys+['person'])[NUM].mean()
    return q.groupby(keys).mean().join(t.groupby(keys).agg(people=('person','nunique'),events=('now','size')))

def summarize(t,dest):
    keys=['sample','mode','region','window','method']
    t['forced']=t.forced.astype(float)
    s=aggregate(t,keys)
    s.to_csv(dest/'scores.csv')
    a=t.query('sample=="primary" and region=="posterior" and window=="action"')
    b=aggregate(a,['mode','method','known'])
    b.to_csv(dest/'coverage.csv')
    for name in ['position','label']:
        aggregate(a,['mode','method',name]).to_csv(dest/f'{name}.csv')
    effects=[]
    for mode,v in a[a.method=='mixture'].groupby('mode'):
        q=v.groupby('person')[NUM].mean()
        assert len(q)==27
        for label,z in [('past_slot',q.past-q.slot),('now_unary',q.now-q.unary),('old_log',q.old)]:
            effects.append(dict(mode=mode,measure=label,**describe(z)))
    e=pd.DataFrame(effects);assert len(e)==6
    for k in ['p','sign_p']:e['holm_'+k]=holm(e[k])
    e.to_csv(dest/'effects.csv',index=False)
    print(s.reset_index().query('sample=="primary" and region=="posterior" and window=="action"').round(5).to_string(index=False))
    print(b.reset_index().query('method=="mixture"').round(5).to_string(index=False))
    print(e[['mode','measure','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
def run(folder,log,dest):
    for f in [dest,log]:f.mkdir(exist_ok=True,parents=True)
    t=pd.concat(samples(folder,log),ignore_index=True)
    t.to_csv(log/'decisions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summarize(t,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
