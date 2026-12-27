"""S458 held clock recovered from shuffled arrays. Original time is never an input."""
import sys
import numpy as np
import pandas as pd
from relative_times import HOME,MODES
from five_codes import pool,votes,data
from frozen_schedule import nested_erp,erp_cache
from marker_inference import read,folds_by_subject,event_fit,direction,adjust
from terminal_observers import density,OUT as PREVIOUS
from independent_clock import OUT as CHECK
from rotation_decomposition import save
from appliance_eeg import idx,interval
from first_order import BASE,tab
from composition_scores import sign_test

OUT=BASE/'s458out'

def observe(times,Y,tr,te):
    """Last event has neutral evidence. Connected-component failure gets all ties."""
    use=tr[(times[tr]>=0).all(1)]
    good=(times[te]>=0).all(1)
    answer=np.zeros((len(te),times.shape[1]))
    if not len(use)or not good.any():return answer
    p=np.argsort(times[use],axis=1)
    T=np.diff(np.sort(times[use],axis=1))
    target=np.take_along_axis(Y[use],p,axis=1)[:,:-1]
    z=times[te[good]];q=z.argsort(axis=1)
    J=np.diff(np.sort(z,axis=1))
    assert np.all(T>0)and np.all(J>0)
    v=density(T,target,J)
    answer[good]=np.take_along_axis(np.column_stack([v,np.zeros(len(v))]),np.argsort(q,axis=1),axis=1)
    return answer

def fit(P,Y,X,who):
    h=folds_by_subject(who)
    cache=erp_cache(P,Y,h)
    n=len(Y)
    E=np.full(Y.shape,np.nan);T=np.full((len(MODES),n,12),np.nan);J=T.copy()
    mixing=np.zeros((5,len(MODES),2))
    for k in range(5):
        tr=np.flatnonzero(h!=k);te=np.flatnonzero(h==k)
        x=nested_erp(P,h,cache,k)
        E[te]=x[te]
        assert not set(who[tr])&set(who[te])
        for j,mode in enumerate(MODES):
            t=X[:,j]
            u=np.full(Y.shape,np.nan)
            for f in range(5):
                if f==k:continue
                train=np.flatnonzero((h!=k)&(h!=f))
                val=np.flatnonzero(h==f)
                u[val]=observe(t,Y,train,val)
            assert np.isfinite(u[tr]).all()
            coef=event_fit(np.stack([x[tr],u[tr]],axis=2),Y[tr])
            mixing[k,j]=coef
            T[j,te]=observe(t,Y,tr,te)
            J[j,te]=T[j,te]*coef[1]+E[te]*coef[0]
    assert all(np.isfinite(v).all()for v in (E,T,J))
    return E,T,J,mixing

def run():
    r,m,z=read('vr')
    allrows=[];effects=[];parity=[]
    for dev in ('PC','VR'):
        ix=np.flatnonzero((m.phase==dev)&(m.person!=1))
        p=m.person.to_numpy()[ix]
        assert np.array_equal(p,np.repeat(np.arange(2,22),60))
        people=np.unique(p)
        true,C,key,valid=data(dev,people)
        np.testing.assert_array_equal(true,z['labels'][ix])
        np.testing.assert_array_equal(C,z['clean'][ix])
        times=[]
        for i in people:
            with np.load(HOME/dev/('%02d.npz'%i))as f:times.append(f['predicted'])
        times=np.concatenate(times,axis=0)
        assert times.shape==(len(ix),len(MODES),12)
        # Permutation before scoring check. Identities and labels only route
        # already shuffled outputs or identify outcomes in training/evaluation.
        seed=np.random.default_rng(458)
        perm=seed.random(true.shape).argsort(axis=1)
        reverse=perm.argsort(axis=1)
        X=np.take_along_axis(times,perm[:,None,:],axis=2)
        Y=np.take_along_axis(true,perm,axis=1)
        P=np.take_along_axis(z['post'][ix],perm[:,:,None],axis=1)
        E,T,J,mix=fit(P,Y,X,p)
        E=np.take_along_axis(E,reverse,axis=1)
        T=np.take_along_axis(T,reverse[None,:,:],axis=2)
        J=np.take_along_axis(J,reverse[None,:,:],axis=2)
        save(OUT/(dev+'.npz'),E=E,T=T,J=J,mix=mix,people=p,permutation=perm)
        with np.load(PREVIOUS/('vr_'+dev+'_'+dev+'_primary.npz'))as f:
            assert np.array_equal(f['Y'],true)
            gap=np.max(abs(E-f['eeg']))
            assert gap<1e-8
            for j,mode in enumerate(MODES):
                s=(times[:,j]>=0).all(1)
                q=dict(device=dev,mode=mode,n=len(p),solved=int(s.sum()),eeg_error=gap,
                   timing_error=np.max(abs(T[j]-f['density11'])),joint_error=np.max(abs(J[j]-f['joint11'])))
                parity.append(q)
                if mode in ['raw','sign','noise']and s.all() and np.array_equal(
                        np.diff(times[:,j],axis=1),np.rint(z['gaps'][ix]*512).astype(int)):
                    assert q['timing_error']<1e-10 and q['joint_error']<1e-5
        for n in (1,5):
            if n==1:
                who=p
                lab=np.sort(C[true].reshape(len(p),2),axis=1)
                y=6*lab[:,0]+lab[:,1]-6
                def evaluate(S):
                    a=np.take_along_axis(S,np.argsort(C,axis=1),axis=1)
                    return votes(a)[np.arange(len(y)),y]
            else:
                who=p[::5][valid]
                y=key[valid]
                def evaluate(S):return votes(pool(S,C,5)[valid])[np.arange(len(y)),y]
            def outcome(v):return pd.Series(evaluate(v)).groupby(who).mean().to_numpy()
            eeg=outcome(E)
            baseline=outcome(np.zeros_like(E))
            assert np.allclose(baseline,1/36)
            ii=idx(dev,[0]*len(eeg),seed=458)
            for j,mode in enumerate(MODES):
                info=dict(device=dev,mode=mode,m=n,people=len(eeg),commands=len(y))
                clock=outcome(T[j]);both=outcome(J[j])
                for name,v in [('timing',clock),('joint',both),('eeg',eeg)]:
                    allrows.append(dict(**info,model=name,**interval(v,ii)))
                for name,v in [('over_chance',clock-baseline),('gain',both-eeg)]:
                    pos,neg,a=sign_test(v)
                    effects.append(dict(**info,contrast=name,pos=pos,neg=neg,p=a,**interval(v,ii)))
    primary=[q for q in effects if q['mode']=='sign']
    assert len(primary)==8
    for row,p in zip(primary,adjust([v['p']for v in primary])):row['holm']=p
    for key,items in [('accuracy',allrows),('effects',effects),('primary',primary),('parity',parity)]:tab(458,key,items)
    print(pd.DataFrame(allrows).query("mode in ('sign','raw','noise','disjoint')").pivot(
          index=['device','m','mode'],columns='model',values='estimate').round(4).to_string())

if __name__=='__main__':run()
