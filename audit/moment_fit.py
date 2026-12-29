"""S628. Compare retained moments to reloading and refitting on sensor submatrices."""
import numpy as np,pandas as pd
from scipy.linalg import helmert
from bipolar_fit import full_input,pick,params,names,maskset,MOTOR,measured,digest,BASE,ROOT,tab,bp
from rest_mdm import weights
from pair_discriminant import Moments

SAVE=BASE/'s628model'/'moments.npz'


def reference(z,y,persons):
    d=z.shape[1]-1
    # Independent orthonormal coordinates obtained from differences against first pair.
    A=np.eye(d+1)[:,1:];A[0]=-1
    Q=np.linalg.qr(A,mode='reduced')[0]
    x=z@Q
    wt=weights(y,persons)
    u=np.stack([np.average(x[y==i],weights=wt[y==i],axis=0)for i in range(2)])
    centered=x-u[y]
    s=np.cov(centered,rowvar=False,aweights=wt,bias=True)
    tr=s.trace()
    sq=(s@s).trace()
    count=1./np.sum(wt**2)
    den=(count+1)*(sq-tr**2/d)
    rho=min(1,(sq+tr**2)/den)if den>0 else 1.
    mat=s*(1-rho)+np.eye(d)*rho*tr/d
    v=np.linalg.solve(mat,u[1]-u[0])
    return Q@v,float(-u.mean(0)@v),rho


def model():
    assert digest(SAVE)==pd.read_csv(ROOT/'results/S628/head.csv').sha256.item()
    return Moments.load(SAVE)


def check():
    plan,raw,y,p=full_input()
    x=bp.covariances(measured(raw,helmert(7)))
    fit=[np.isin(p,f['train'])for f in params(plan)]
    hold=[np.isin(p,f['test'])for f in params(plan)]
    # The archived five splits have 21 distinct held-out people, not 25.
    test=np.sum(hold,axis=0)
    assert test.max()==1 and test.sum()==2640 and len(np.unique(p[test==1]))==21
    assert not (np.array(fit)&np.array(hold)).any()
    new=Moments.fit(MOTOR,x,y,p,fit)
    SAVE.parent.mkdir(exist_ok=True,parents=True)
    if not SAVE.exists():new.save(SAVE)
    loaded=Moments.load(SAVE)
    for k in ('means','cov','count'):np.testing.assert_allclose(getattr(loaded,k),getattr(new,k),rtol=1e-12)
    rows=[];bank=0;active=0
    for subset in maskset():
        ch=names(subset);n=len(ch)
        physical=measured(pick(raw,subset),helmert(n))
        # Fresh measurement and train projected after selection, never read original edge features.
        z=bp.covariances(physical)
        result=loaded.retain(ch)
        out=result.raw(bp.restrict(x,MOTOR,ch))
        ref=np.stack([np.r_[w,b,r]for w,b,r in [reference(z[ix],y[ix],p[ix])for ix in fit]])
        bank+=ref.size-len(ref)
        if n>=5:active+=ref.size-len(ref)
        w,b,rho=ref[:,:-2],ref[:,-2],ref[:,-1]
        truth=w@z.T+b[:,None]
        error=np.abs(out-truth)
        changed=(out>0)!=(truth>0)
        assert error.max()<2.e-8 and np.allclose(w,result.weight,atol=1.e-8,rtol=1.e-10)
        rows.append(dict(sites=n,subset='-'.join(ch),trials=len(y),folds=len(fit),
                hold=np.sum(hold),fit_rows=int(np.sum(fit)),comparisons=truth.size,
                weight_error=abs(w-result.weight).max(),offset_error=abs(b-result.offset).max(),
                shrinkage_error=abs(rho-result.shrinkage).max(),score_error=error.max(),
                altered=changed.sum(),held_altered=(changed&np.array(hold)).sum()))
    d=loaded.cov.shape[-1]
    storage=(loaded.means.size+loaded.count.size+
                    len(loaded.count)*d*(d+1)//2)*8
    tab(628,'restrictions',rows)
    tab(628,'head',[dict(sha256=digest(SAVE),bytes=SAVE.stat().st_size,packed_bytes=storage,
        bank_bytes=bank*8,bank_5_to_7=active*8,people=len(np.unique(p)),examples=len(x),held_people=len(np.unique(p[test==1])),held_trials=test.sum(),
        masks=len(rows),lower_count=loaded.count.min(),upper_count=loaded.count.max())])
    print(pd.DataFrame(rows).groupby('sites').agg(masks=('sites','size'),worst=('score_error','max'),
                       checks=('comparisons','sum'),hold=('hold','sum'),altered=('altered','sum')).to_string())
    print('packed, all masks, 5-7 sites',storage,bank*8,active*8)


if __name__=='__main__':check()
