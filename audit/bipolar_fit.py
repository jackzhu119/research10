"""Construct S611 from original folds. Verify by slicing physical covariances first."""
import hashlib
import io,json,sys
from itertools import combinations
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from rest_heads import train_cache,legacy,digest,tab,BASE
from rest_mdm import MOTOR,FULL,subset,measured,fit
from rest_blind import heads
from first_order import ROOT
from rotation_decomposition import save
import bipolar_centroid as bp

DST=BASE/'s611model'
ALL=tuple(range(7))


def full_input():
    plan,boxes=train_cache()
    people=sorted(boxes)
    v=[];all_y=[];persons=[]
    mask=[FULL.index(n)for n in MOTOR]
    proj=subset(FULL,MOTOR)
    for p in people:
        with ZipFile(legacy(1865+p))as f:
            who=next(t['person'] for t in plan['inputs']if int(t['person'][1:])==p)
            with np.load(io.BytesIO(f.read('mi_cache/Forenzo/'+who+'.npz')))as r:
                take=r['valid_windows'][:,0].astype(bool)
                raw=r['cov'][take,0].astype(float)[:,mask][:,:,mask]
                y=r['hand'][take].astype(int)
        np.testing.assert_array_equal(y,boxes[p][1])
        np.testing.assert_allclose(measured(raw,helmert(7)),measured(boxes[p][0],proj),atol=1.e-12)
        v.append(raw);all_y.extend(y);persons.extend([p]*len(y))
    return plan,np.concatenate(v),np.array(all_y),np.array(persons)


def params(plan):
    return [plan['folds'][str(i)]for i in range(1,6)]


def pick(a,mask):
    return a[:,mask,:][:,:,mask]


def names(mask):
    return [MOTOR[i]for i in mask]


def maskset(minsize=3):
    for k in range(7,minsize-1,-1):
        yield from combinations(range(7),k)


def fit_proto(plan,z,y,g,channels=MOTOR):
    r=[]
    for f in params(plan):
        ix=np.isin(g,f['train'])
        assert not np.isin(g[ix],f['test']+f['calibration']).any()
        r.append(bp.train(z[ix],y[ix],g[ix]))
    return bp.Centroids(channels,np.stack(r))


def verify():
    DST.mkdir(exist_ok=True)
    plan,x,y,g=full_input()
    u=measured(x,helmert(7))
    z=bp.covariances(u)
    model=fit_proto(plan,z,y,g)
    rows=[];folds=params(plan)
    for mask in maskset():
        n=len(mask);chs=names(mask)
        cut=pick(x,mask)
        k=helmert(n)
        fresh=measured(cut,k)
        a=bp.covariances(fresh)
        a1=bp.restrict(z,MOTOR,chs)
        feat_err=np.max(abs(a1-a))
        invert_err=np.max(abs(k@bp.invert(a,n)@k.T-fresh))
        local=fit_proto(plan,a,y,g,chs)
        compact=model.retain(chs)
        fit_err=np.max(abs(local.prototypes-compact.prototypes))
        raw=compact.raw(a)
        # Independent implementation with actual squared distances.
        reference=np.stack([((a-p[0])**2-(a-p[1])**2).mean(1)for p in local.prototypes])
        error=np.max(abs(raw-reference))
        assert max(feat_err,invert_err,fit_err,error)<2.e-10
        mismatched=((raw>0)!=(reference>0))
        row=dict(sites=n,subset='-'.join(chs),raw_trials=len(y),folds=5,
                  hold=sum(np.isin(g,f['test']).sum()for f in folds),
                  feature_error=feat_err,inverse_error=invert_err,fit_error=fit_err,score_error=error,
                  altered=int(mismatched.sum()),
                  hold_altered=sum(int(mismatched[i,np.isin(g,f['test'])].sum())for i,f in enumerate(folds)))
        rows.append(row)
    assert len(rows)==99
    f=DST/'bipolar.npz'
    if not f.exists():model.save(f)
    np.testing.assert_allclose(bp.Centroids.load(f).prototypes,model.prototypes,atol=1.e-14)
    tab(611,'restrictions',rows)
    tab(611,'head',[dict(sha256=digest(f),bytes=f.stat().st_size,floats=model.prototypes.size,
                      numeric_bytes=model.prototypes.nbytes,users=len(np.unique(g)),records=len(y),checks=len(rows))])
    print(pd.DataFrame(rows).groupby('sites').agg(checks=('subset','size'),worst=('score_error','max'),
         changes=('altered','sum'),held=('hold','sum'),held_changes=('hold_altered','sum')).to_string(),flush=True)


def source_model(fold):
    plan,x,y,g=full_input()
    take=np.isin(g,params(plan)[fold]['train'])
    ans={};legacy=heads();err=0.
    for mask in maskset(5):
        a=measured(pick(x[take],mask),helmert(len(mask)))
        h,s=fit(a,y[take],g[take])
        label=''.join(map(str,mask))
        ans[label+'_inverse']=h;ans[label+'_scale']=s
        if len(mask)>=6:
            key='intact'if len(mask)==7 else MOTOR[next(iter(set(ALL)-set(mask)))]
            err=max(err,abs(h-legacy[key+'_inverse'][fold]).max(),abs(s-legacy[key+'_scale'][fold]))
    assert err<1.e-8
    print('fold',fold+1,'reference err',err,flush=True)
    return ans,err


def mdm():
    DST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3)as ex:r=list(ex.map(source_model,range(5)))
    out={k:np.stack([q[0][k]for q in r])for k in r[0][0]}
    f=DST/'mdm.npz';save(f,**out)
    tab(611,'mdm',[dict(sha256=digest(f),folds=5,subsets=len(out)//2,
            bytes=f.stat().st_size,legacy_error=max(j[1]for j in r))])
    print('complete',len(out)//2,flush=True)


if __name__=='__main__':
    for a in sys.argv[1:]:{'verify':verify,'mdm':mdm}[a]()
