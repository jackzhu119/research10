"""S183. Measured EEG and training-only design libraries."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from order_generalize import read
from joint_risk import audit_counts
from template_audit import pack,process,evaluate,library_history

def samples(root):
    inp=read(root/'new/GrazInputs');n=(12,)*4
    def path(i,d):
        return np.concatenate([inp['Graz',i,d,j]['y'] for j in range(1,7)])
    archive=np.stack([path(i,1) for i in range(1,10)])
    for i in range(1,10):
        y=path(i,2)
        for signal in ['task','pre']:
            f=root/f's182/Graz-{i:02}-{signal}'
            with np.load(str(f)+'-fit.npz') as fit,np.load(str(f)+'.npz') as e:
                x=fit['scale']*(np.vstack([e[f'r{j}'] for j in range(6)])-.5*np.diag(fit['G']))
                np.testing.assert_array_equal(y,np.concatenate([e[f'y{j}'] for j in range(6)]))
                ref={k:np.vstack([e[f'cal_{j}_{k}'] for j in range(6)]) for k in ['quota','unary']}
            for lib in ['first','others']:
                tr=archive if lib=='first' else np.delete(archive,i-1,axis=0)
                for mode in ['unique','empirical']:
                    bank,w=pack(tr,mode)
                    scores=process(x,n,bank,w)
                    for a,b in ref.items():np.testing.assert_allclose(scores[a],b,atol=1.e-9)
                    tag=dict(person=i,library=lib,mode=mode,signal=signal,templates=len(w))
                    v,missing=library_history(bank,w,y,4)
                    if missing is not None:
                        yield pd.DataFrame(dict(**tag,match=False,first_absent=[missing]))
                        continue
                    u=audit_counts(y,n)
                    for name,s in scores.items():
                        z=evaluate(s,y,u);m=evaluate(s,y,v)
                        np.testing.assert_array_equal(z['total'],m['total'])
                        yield pd.DataFrame(dict(**tag,method=name,match=True,first_absent=np.nan,
                             position=np.arange(1,len(y)+1),accuracy=z['accuracy'],total=z['total'],
                             quota_score=z['conditional'],library_score=m['conditional'],
                             library_bound=m['upper'],forced=m['forced'],quota_bound=z['upper']))
def run(root,log,dest):
    for f in [log,dest]:f.mkdir(parents=True,exist_ok=True)
    d=pd.concat(samples(root),ignore_index=True)
    d.to_csv(log/'paths.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    all_keys=['library','mode','signal']
    g=d.groupby(all_keys+['person']).agg(match=('match','min'),templates=('templates','first'),
        divergence=('first_absent','min'))
    g.groupby(all_keys).agg(covered=('match','sum'),people=('match','size'),templates_min=('templates','min'),
        templates_max=('templates','max'),earliest_failure=('divergence','min')).to_csv(dest/'coverage.csv')
    d=d[d.match];d['forced']=d.forced.astype(int)
    a=d.groupby(all_keys+['method','person']).agg(accuracy=('accuracy','mean'),total=('total','mean'),
        quota=('quota_score','mean'),day_score=('library_score','sum'),day_bound=('library_bound','sum'),
        forced=('forced','sum'),opportunities=('forced',lambda v:(1-v).sum()),rows=('position','size'))
    q=a.groupby(all_keys+['method']).mean()
    q.to_csv(dest/'scores.csv')
    p=d.groupby(all_keys+['method','position'])[['accuracy','total','quota_score','library_score','forced']].mean()
    p.to_csv(dest/'position.csv')
    print(g.groupby(all_keys).match.sum())
    print(q.loc['first'].round(5).to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
