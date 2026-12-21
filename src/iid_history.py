"""S114. Reverse one-bit/two-bit writes in the controller under a product prior."""
import numpy as np
from scipy.signal import lfilter
from native_signal import Axes,simulate,DEFAULT
from packet_source import Example
from permutation_clock import Clocks
from anchored import probabilities

def twin(seed,route):
    d=len(route);w=2*d
    k=['H','HH','HV'].index(route)
    # Separate source of randomness for raw innovations, addresses and decoys.
    stream,address,decoy=(np.random.default_rng([114,20261221,k,seed,j]) for j in range(3))
    n=w+9
    anchor=address.permutation(np.arange(1,w+1))
    cmd=np.r_[anchor,address.integers(1,w+1,size=9)]
    twin_cmd=np.r_[anchor,decoy.integers(1,w+1,size=9)]
    noise=stream.normal(size=(n,151,4))*np.sqrt(.19)
    noise[:,0]/=np.sqrt(.19)
    amp=np.exp(-1+.35*lfilter([1],[1,-.9],noise,axis=1))
    x=amp[:,:,1]-amp[:,:,0]
    y=-amp[:,:,2:4].sum(-1) if route=='HV' else -amp[:,:,:2].sum(-1)
    raw=np.stack([x,y],axis=2)[:,:,:d]
    controller=Axes(route=route)
    actual=[]
    for data,label in zip(raw,cmd,strict=True):
        _,n=simulate(data,controller.affine())
        if n<=0:raise ArithmeticError('No contact decision')
        actual.append(data[:n]);controller.consume(label,data[:n])
    return Example('Independent',seed,1,1,'LR' if route=='H' else '2D','iid',route,actual,cmd,DEFAULT),twin_cmd

def infer(clock,anchor,unknown=8):
    """The posterior around each clock, with no constraints on subsequent labels."""
    d=clock.dim*2
    if not (len(anchor)==d and len(clock.n)==d+unknown+1) or not np.isin(anchor,np.arange(1,d+1)).all():
        raise ValueError('Need one calibration packet then the specified streams and one extra clock')
    rows=np.ones((1,len(clock.n)),np.int64);rows[0,:d]=anchor
    post=np.full((unknown+1,unknown,d),1./d)
    alive=np.zeros(unknown+1,np.int64)
    # At step i, commands in [0,i) after the anchor can affect time, never label i.
    for i in range(unknown+1):
        j=d+i
        rows=rows[clock.mismatch(rows,j,j+1)>j]
        if not len(rows):break
        if i>0:post[i,:i]=probabilities(rows[:,d:j],d,False)
        alive[i]=len(rows)
        if i<unknown:
            old=len(rows)
            rows=np.repeat(rows,d,axis=0)
            rows[:,j]=np.tile(np.arange(1,d+1),old)
    if clock.route=='HH':np.testing.assert_array_equal(post[:,:,2],post[:,:,3])
    return post,alive

def count(example,alternative=None):
    w=2*len(example.route);n=8
    clock=Clocks(example.packets[:w+n+1],example.route,example.initial)
    p,left=infer(clock,example.prompt[:w],n)
    a=np.arange(n)
    if alternative is not None:
        assert (left>0).all()
        assert (p[n,a,example.prompt[w:w+n]-1]>0).all()
    out=[]
    for lag,when in [('now',a),('next',a+1),('end',np.full(n,n))]:
        q=p[when,a]
        by=q==q.max(axis=1,keepdims=True)
        mode=by/by.sum(1,keepdims=True)
        entropy=-np.sum(q*np.log2(np.where(q>0,q,1.)),axis=1)
        if lag=='now':assert np.all(q==1./w)
        for name,y in [('address',example.prompt),('decoy',alternative)]:
            if y is None:continue
            target=y[w:w+n]-1
            hit=mode[a,target]
            out.append(dict(**example.fields(),target=name,lag=lag,events=n,correct=hit.sum(),
                  axis_hit=(hit+mode[a,target^1]).sum(),mass=q[a,target].sum(),supported=(left[when]>0).sum(),
                  singleton=(q.max(1)==1).sum(),singleton_hit=(q[a,target]==1).sum(),
                  posterior_reduction=np.log2(w)-entropy.mean(),feasible=left[-1],
                  full_reduction=n*np.log2(w)-np.log2(left[-1]) if left[-1] else np.nan))
    return out
