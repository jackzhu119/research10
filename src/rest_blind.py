"""S574-5. Scores are committed using a view without the held hand labels."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from rest_sources import BASE,ROOT,VIEWS,CHECK,digest,tab
from rest_mdm import (MOTOR,FULL,Conditional,interpolate,measured,normalize,projected_head,
                      score,shift,subset,template)

OUT=BASE/'s574blind'
MODELS=BASE/'s575model'/'heads.npz'
METHODS=['conditional','prior','taskcov','predict','spline','average','project','refit',
         'spline_matched','average_matched']


@lru_cache(None)
def heads():
    assert digest(MODELS)==pd.read_csv(ROOT/'results/S575/head_seal.csv').iloc[0].file
    with np.load(MODELS)as z:return {name:z[name]for name in z.files}


def apply(x,cal,inv,scale):
    return score(x,inv,scale)-shift(score(cal,inv,scale))[:,None]


def contrasts(k):
    f=VIEWS/'inputs'/(k+'.npz')
    manifest=json.loads((CHECK/(k+'.json')).read_text())
    assert digest(f)==manifest['inputs']
    with np.load(f)as z:d={key:z[key]for key in z.files}
    assert set(d).issubset({'pre','task','rest','closed','ordinal','run'})
    prefix=d['ordinal']<=20
    raw=d['task']
    ref={'pre':d['pre'][prefix],'task':raw[prefix]}
    ref.update({name:d[name]for name in ('rest','closed')if name in d})
    primary='rest' if 'rest'in d else 'pre'
    h=heads()
    out={'prefix':prefix}
    for name in ('full','intact'):
        inv,s=h[name+'_inverse'],h[name+'_scale']
        x,c=raw,ref
        if name=='intact':
            R=subset(FULL,MOTOR)
            x=measured(raw,R)
            c={key:measured(z,R)for key,z in ref.items()}
        out[name]=score(x,inv,s)
        for key,cal in c.items():
            out[name+'_'+key]=shift(score(cal,inv,s))
    # All further computations are after the 20th opportunity. No hand label used.
    z=x[~prefix]
    ref7=c[primary]
    fitref=ref7.mean(axis=0)
    taskref=c['task'].mean(axis=0)
    prior=normalize(template(inv)).mean(axis=(0,1))
    own_bias=out['intact_'+primary][:,None]
    aspects=[]
    for missing,ch in enumerate(MOTOR):
        P=subset(MOTOR,[n for n in MOTOR if n!=ch])
        A=measured(z,P)
        small=measured(ref7,P)
        def margin(u):
            return score(normalize(u),inv,s)-own_bias
        r={}
        detail=[]
        for key,r0 in [('prior',prior),('conditional',fitref),('taskcov',taskref)]:
            fallback=0
            try:op=Conditional.from_reference(P,r0)
            except ValueError:
                if key=='prior':raise
                op=Conditional.from_reference(P,prior);fallback=1
            y=op.lift(A)
            err=np.max(abs(P@y@P.T-A))
            if err>1.e-7:raise ValueError('Loss of observed data')
            r[key]=margin(y)
            detail.append([fallback,np.linalg.norm(op.B,ord=2),err,np.trace(op.D)])
            if key=='conditional':r['predict']=margin(op.lift(A,False))
        for m in ('spline','average'):
            a=interpolate(missing,m)
            r[m]=margin(a@A@a.T)
            r[m+'_matched']=apply(measured(A,a),measured(small,a),inv,s)
        r['project']=apply(A,small,projected_head(inv,P),s)
        r['refit']=apply(A,small,h[ch+'_inverse'],h[ch+'_scale'])
        assert set(r)==set(METHODS)
        for mode in METHODS:out[ch+'_'+mode]=r[mode]
        aspects.append(detail)
    out['diagnostic']=np.asarray(aspects)
    assert all(np.isfinite(a).all() for a in out.values())
    OUT.mkdir(exist_ok=True)
    target=OUT/(k+'.npz')
    with target.with_suffix('.part').open('wb')as file:np.savez_compressed(file,**out)
    target.with_suffix('.part').replace(target)
    return dict(dataset=manifest['dataset'],visit=manifest['visit'],phase=manifest['phase'],
                n=len(z),reference=len(ref7),sha=digest(target),fall=int(out['diagnostic'][:,:,0].sum()),
                max_err=out['diagnostic'][:,:,2].max(),max_gain=out['diagnostic'][:,:,1].max())


def batch(tag):
    if tag=='base':
        keys=sorted([f.stem for f in (VIEWS/'inputs').glob('*.npz')if f.stem.startswith(('phy-','stg-'))])
        assert len(keys)==233
    elif tag in ('1','2'):
        keys=sorted([f.stem for f in (VIEWS/'inputs').glob('lee-??-'+tag+'-*.npz')])
        assert len(keys)==108
    elif tag=='graz':
        keys=sorted([f.stem for f in (VIEWS/'inputs').glob('graz-??-?.npz')])
        assert len(keys)==17
    elif tag in ('cho','dreyer'):
        keys=sorted([f.stem for f in (VIEWS/'inputs').glob(tag+'-??.npz')])
        assert len(keys)==dict(cho=52,dreyer=87)[tag]
    else:raise ValueError(tag)
    with ProcessPoolExecutor(3)as pool:df=pd.DataFrame(list(pool.map(contrasts,keys)))
    from hashlib import sha256
    output=[]
    for (ds,v,stage),g in df.groupby(['dataset','visit','phase']):
        output.append(dict(dataset=ds,visit=v,phase=stage,n=len(g),query=g.n.sum(),reference=g.reference.sum(),
                        digest=sha256(''.join(g.sha).encode()).hexdigest(),fallback=g.fall.sum(),
                        observed_error=g.max_err.max(),max_lift_norm=g.max_gain.max()))
    tab(574,'seal_'+tag,output)
    print(pd.DataFrame(output).drop(columns='digest').to_string(index=False))


if __name__=='__main__':batch(sys.argv[1])
