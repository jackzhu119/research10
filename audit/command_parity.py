"""S464 independent implementation and input-isolation checks for S462."""
from types import SimpleNamespace
from collections import Counter
import sys, gc
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.covariance import oas
from first_order import tab
from command_traces import load,TAGS
from common_commands import OUT,train
from frozen_schedule import erp_cache

def top(x):
    a=np.isclose(x,x.max(1,keepdims=True),rtol=0,atol=1e-10)
    return a/a.sum(1,keepdims=True)

def direction_direct(X,Y):
    x=X.reshape(-1,X.shape[-1]).astype(float)
    t=Y.ravel()
    means=np.stack([x[~t].mean(0),x[t].mean(0)])
    for i in range(0,len(x),1024):x[i:i+1024]-=means[t[i:i+1024].astype(int)]
    cov,_=oas(x,assume_centered=True)
    return solve(cov,means[1]-means[0],assume_a='pos')

def hist(G,Y,H):
    cm=Counter(G[~Y]);cp=Counter(G[Y])
    k=len(cm.keys() | cp.keys())+1
    def lr(x):
        return np.log((1+cp[x])*(cm.total()+k)/((1+cm[x])*(cp.total()+k)))
    return np.array([[lr(x)for x in s]for s in H])

def manual_average(R,x):
    k=R.shape[-1]
    vals=np.array([[xs[m].mean()for m in rr.T] for rr,xs in zip(R,x)])
    return vals-vals.sum(1,keepdims=True)/k

def verify(tag):
    a=load(tag)
    folds=np.unique(a.fold)
    assert all(len(set(a.fold[a.people==s]))==1 for s in set(a.people))
    assert len(folds)==5
    with np.load(OUT/(tag+'.npz'))as f:o=dict(f)
    np.testing.assert_array_equal(o['y'],a.y)
    np.testing.assert_array_equal(o['person'],a.people)
    n=len(a.y)
    measured=[]
    rng=np.random.default_rng(464)
    for k in folds:
        tr=a.fold!=k;te=~tr
        ix=np.flatnonzero(te)
        direct=direction_direct(a.X[tr],a.Y[tr])
        ref=manual_average(a.membership[te],a.X[te]@direct)
        G=a.C[:,0,:,1]
        est=hist(G[tr],a.Y[tr],G[te])
        T=manual_average(a.membership[te],est)*10
        R=manual_average(a.membership[te],a.C[te,0,:,0])*10
        # Scramble every held label and reroute every held membership column.
        # Also permute the event bag jointly, independently for each command.
        b=SimpleNamespace(**vars(a))
        for key in ['X','C','membership','Y','y']:
            setattr(b,key,getattr(a,key).copy())
        p=rng.random(a.Y[te].shape).argsort(1)
        r=rng.random((len(p),a.k)).argsort(1)
        b.y[te]=(a.y[te]+1)%a.k
        b.Y[te]=~a.Y[te]
        b.X[te]=np.take_along_axis(a.X[te],p[:,:,None],axis=1)
        b.C[te]=np.take_along_axis(a.C[te],p[:,None,:,None],axis=2)
        roster=np.take_along_axis(a.membership[te],p[:,:,None],axis=1)
        b.membership[te]=np.take_along_axis(roster,r[:,None,:],axis=2)
        new,parts,w,s=train(b,erp_cache(b.X,b.Y,b.fold),k)
        np.testing.assert_array_equal(new,ix)
        raw=np.stack([R,T,ref],axis=2)/s
        reconstructed=raw@np.array([w['joint_origin'],w['joint_outgoing'],w['joint_erp']])
        independent=np.max(abs(reconstructed-o['joint_real'][te]))
        combined=0
        for name,q in parts.items():
            z=np.take_along_axis(q,np.argsort(r,axis=1),axis=1)
            combined=max(combined,np.max(abs(z-o[name][te])))
            np.testing.assert_array_equal(top(z),top(o[name][te]))
        np.testing.assert_allclose(reconstructed,o['joint_real'][te],atol=1.e-7,rtol=1.e-7)
        np.testing.assert_array_equal(top(reconstructed),top(o['joint_real'][te]))
        measured.append(dict(tag=tag,fold=k,n=te.sum(),max_abs_direct=independent,
            max_abs_held_perturbation=combined,min_scale=s.min()))
        del b
    def diff(left,right):
        return np.any(top(o[left])!=top(o[right]),axis=1)
    stats=[]
    for left,right in [('joint_real','joint_clock'),('schedule_real','schedule_clock'),
            ('eeg','joint_disjoint'),('eeg','neutral'),('joint_real','eeg')]:
        q=diff(left,right)
        u=top(o[left])[np.arange(n),a.y]
        v=top(o[right])[np.arange(n),a.y]
        stats.append(dict(tag=tag,left=left,right=right,n=n,set_changes=q.sum(),
             correct_increased=(u>v).sum(),correct_decreased=(u<v).sum(),other_changes=(q & (u==v)).sum(),
             max_abs_score_diff=np.max(abs(o[left]-o[right]))))
    print(tag,'parity',max(v['max_abs_direct']for v in measured),'changes',[r['set_changes']for r in stats],flush=True)
    return measured,stats

if __name__=='__main__':
    checks=[];flips=[]
    for tag in TAGS:
        a,b=verify(tag);checks+=a;flips+=b;gc.collect()
    tab(464,'parity',checks);tab(464,'decisions',flips)
