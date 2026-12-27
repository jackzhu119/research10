"""S438/439. Data-integrity audit and impulse estimates from unlabeled calibration."""
import hashlib,re,sys,io,zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE,tab
from rotation_decomposition import save
from common_response import (SOURCE,names,signals,basis,design,overlap,FS,EDGES,
                             schedule,learn,DEST as OLD)
from marker_views import HOME
DEST=BASE/'s438features'
OUT=BASE/'s438out'


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()


def within(b):
    return b-b.mean(axis=-1,keepdims=True)


def fit_events(D,Y):
    # Event-local observations. The design must keep, not subtract, its own
    # column mean since CAR is applied to observed sensors and impulse weights.
    assert D.shape[:2]==Y.shape[:2]
    weights=np.ones(len(D))
    norms=np.linalg.norm(Y,axis=(1,2))
    tiny=np.finfo(float).eps*max(np.median(norms),1.)
    last=np.inf
    for k in range(500):
        w=np.sqrt(weights[:,None,None])
        B,_,rank,s=np.linalg.lstsq((D*w).reshape(-1,D.shape[-1]),(Y*w).reshape(-1,Y.shape[-1]),rcond=None)
        assert rank==D.shape[-1]
        error=np.linalg.norm(D@B-Y,axis=(1,2))
        val=error.sum()
        if k==0:
            ls=B.copy()
            cond=s[0]/s[-1]
            value=val
            # An exactly representable dictionary already minimizes both
            # objectives. Reweighting roundoff is not a descent problem.
            if np.max(error)<=128*np.finfo(float).eps*max(1,norms.max())*cond:
                return ls,ls.copy(),dict(ls_condition=cond,iterations=0,relative_l21=1.,
                        fit=1-val/max(norms.sum(),tiny))
        else:
            assert val<=last*(1+1e-12)
            if np.linalg.norm(B-prev)<1e-10*max(np.linalg.norm(B),tiny):break
        last=val;prev=B
        weights=1/np.maximum(error,tiny)
    else:raise ArithmeticError('L2,1 convergence')
    return ls,B,dict(ls_condition=cond,iterations=k,relative_l21=val/value,
                    fit=1-val/max(norms.sum(),tiny))


def response(X,t):
    """Use identical epoch projection on design and EEG. No annotation input."""
    left=t[0]+EDGES[0];right=t[-1]+EDGES[-1]
    assert left>=0 and right<=len(X)
    h,v=learn(X[left:right],t-left)
    D=design(len(X),t)[:,1:]
    A=np.stack([D[t[:,None]+np.arange(a,b)].mean(1)for a,b in zip(EDGES,EDGES[1:])],axis=1)
    A=A[:,4:]-A[:,:4].mean(1,keepdims=True)
    Y=signals(X,t)
    self_h=np.stack([h[a]for a in EDGES[4:-1]])
    err=np.max(abs(A@self_h-signals(D@self_h,t)))
    assert err<1.e-10*max(1,np.max(abs(h)))
    ls,robust,q=fit_events(A,Y)
    scale=np.median(np.sqrt(np.mean(Y**2,axis=(1,2))))
    check=np.sqrt(np.mean(within(X)**2,axis=1))
    stats=dict(**v,**q,operator_error=err,median_epoch_rms=scale,first=t[0],last=t[-1],
               max_before=check[:left].max(initial=0),max_during=check[left:right].max(),
               median_during=np.median(check[left:right]),max_index=check.argmax())
    for key,b in [('active',self_h),('local',ls),('robust',robust)]:
        stats[key+'_relative']=np.sqrt((b*b).mean())/scale
    return dict(active=self_h,local=ls,robust=robust),stats


def extract():
    DEST.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    checks=[];scores=[]
    for f in sorted((SOURCE/'bi2012').glob('??/*.zip')):
        who=int(re.search(r'subject_(\d+)',f.name)[1])
        q=who
        with zipfile.ZipFile(f) as z:
            entries={a:loadmat(io.BytesIO(z.read(k)))[a]for k,a in names('bi2012',z)}
        obj={}
        for phase,arr in entries.items():
            t=np.flatnonzero(arr[:,18]==1)
            X=arr[:,1:18].astype(float)
            y=arr[t,19].astype(int)
            fields=dict(eeg=X,onsets=t,stamps=arr[:,0],flags=y,matrix=arr)
            checks.append(dict(person=q,phase=phase,n=len(X),events=len(t),
                    **{k:fingerprint(a)for k,a in fields.items()}))
            obj[phase+'_status']=y
            obj[phase+'_t']=t
            if phase=='training':
                kernels,c=response(X,t)
                p=OLD/f.parent.name
                meta=pd.read_csv(p/'verified.csv')
                key=meta.loc[meta.person==who,'source'].iloc[0]
                with np.load(p/(key+'.npz'))as a:
                    c['initial_relative']=np.sqrt((a['template']**2).mean())/c['median_epoch_rms']
                scores.append(dict(person=q,key=key,**c))
                obj.update(scale=c['median_epoch_rms'],**kernels)
            if phase=='online':
                a,b,_,_=schedule('bi2012',arr[:,18].astype(int),FS)
                np.testing.assert_array_equal(a,t)
                obj.update(selected=t[b],samples=len(arr))
                # Matrix of contributions from neighboring events to every
                # retained 50 ms bin. Add zero dummy and undo the CAR exactly.
                H=basis()
                U=np.column_stack([H,-H.sum(1)])
                G,own,err=overlap(len(arr),t,t[b].ravel(),U)
                np.testing.assert_allclose(own[:,:12],np.eye(12),atol=1e-12)
                obj['earlier']=G[0,:,:,:12].reshape(len(b),12,12,12)
                obj['later']=G[1,:,:,:12].reshape(len(b),12,12,12)
        with np.load(p/(key+'.npz'))as a:
            for label in ('earlier','later'):
                np.testing.assert_allclose(obj[label]@a['template'],a[label],atol=1e-8,rtol=1.e-9)
        save(DEST/('%02d.npz'%q),**obj)
    A=pd.DataFrame(checks);B=pd.DataFrame(scores)
    assert len(B)==B.person.nunique()==25
    A.to_csv(OUT/'fingerprints.csv',index=False);B.to_csv(OUT/'quality.csv',index=False)
    verified=[]
    for phase,v in A.groupby('phase'):
        for field in ('eeg','matrix','onsets','stamps','flags'):
            n=v.groupby(field).person.size()
            verified.append(dict(phase=phase,field=field,records=len(v),unique=len(n),clusters=(n>1).sum(),
                    repeated=(n[n>1]).sum(),maximum=n.max(),matching_pairs=((n*(n-1))//2).sum()))
    tab(438,'integrity',verified)
    qc=[]
    for cohort,v in [('all',B),('unique_nonpilot',B[~B.person.isin([1,6,8])])]:
        for k in v:
            if k in ['person','key']:continue
            a=v[k]
            qc.append(dict(subset=cohort,key=k,people=len(a),mean=a.mean(),minimum=a.min(),maximum=a.max(),
                           p25=a.quantile(.25),median=a.median(),p75=a.quantile(.75)))
    tab(438,'training',qc)
    print(pd.DataFrame(verified).to_string(index=False))
    print(B.drop(columns=['person','key']).agg(['min','median','max']).T.round(6).to_string())


if __name__=='__main__':extract()
