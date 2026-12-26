"""S421. Cross the labeling of the nuisance normalizer with fixed candidate signals."""
import sys,time
import numpy as np
from first_order import BASE,LCD,tab
from held_appliance import pool
from schedule_transport import inputs,covariance,transform,inverse,OUT as NATIVE
from rotation_decomposition import save
from noise_pretraining import features

HOME=BASE/'s421features'
OUT=BASE/'s421out'
MODES=('real','clock','disjoint','colored')


def trial(j,f):
    path=HOME/f.g/(f.stream+'.npz')
    if path.is_file():return
    ids,t,data=inputs(f,j)
    k=f.k
    with np.load(NATIVE/f.g/(f.stream+'.npz'))as a:
        valid=bool(a['valid'])
        if not valid:
            save(path,valid=False,index=j)
            return
        keys=[key+'__X'for key in ('real_after','clock_after','wrong_after','colored_after')]
        check={c:a[c]for c in keys}
    W,q=inverse(covariance(t,ids,400))
    assert W is not None
    # Each counterfactual operator is the cyclic conjugate P W P^T.
    X=np.concatenate([data[m]for m in MODES],-1)
    values=[]
    for group in range(0,k,2):
        i,jj=group,group+1
        pair=np.concatenate([np.roll(X,-a,axis=0)for a in [i,jj]],axis=-1)
        Y=transform(pair,W)
        for a,y in zip([i,jj],np.split(Y,2,axis=-1)):
            u=np.roll(y,a,axis=0)
            values.append(np.stack([features(z)[0]for z in np.split(u,len(MODES),axis=-1)]))
    F=np.stack(values)
    errs=[]
    for a,b in [(F[0,0],'real_after'),(F[0,1],'clock_after'),(F[-1,1],'wrong_after'),(F[0,3],'colored_after')]:
        errs.append(np.max(abs(a-check[b+'__X'])))
    assert max(errs)<1.e-7,errs
    error=np.max(abs(F-F.astype(np.float32)))
    save(path,X=F.astype(np.float32),valid=True,index=j,check=max(errs),storage=error)
    return q


def run(name,start=0,end=None):
    frames=pool(name)[0];tic=time.monotonic()
    if end is None:end=len(frames)
    for j in range(start,end):
        q=trial(j,frames[j])
        if q and ((j-start)%100==0 or j==end-1):
            print(name,j,'elapsed',round(time.monotonic()-tic,1),flush=True)


if __name__=='__main__':
    run(sys.argv[1],*map(int,sys.argv[2:]))
