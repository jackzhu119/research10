"""Identify a normalization reference from unlabelled terminal times.

Array convention: observations x candidates, in mapping-major order. Each path
uses only EEG and completed prompts. No edge, cursor or fitted bound enters
the functions below. Absolute signs of a normalized component are unidentifiable.
"""
import numpy as np

MODELS=('H','V','own','F','P','frozen_H','frozen_P')

def reference_moments(length,command,features,start):
    """Vectorized past-only clocks, all channels in parallel."""
    length=np.asarray(length)
    assert len(length)==len(command) and length.sum()==len(features)
    assert features.ndim==3 and features.shape[-1]==2
    assert np.isfinite(features).all() and (length>0).all()
    assert start>0 and start<len(length)
    prior=np.repeat(command,length)
    ends=np.r_[0,np.cumsum(length)][start:-1]
    def history(mask,span):
        use=features[mask]
        counts=np.r_[0,mask.cumsum()][ends]
        size=np.minimum(counts,span)
        assert size.min()>0
        z=np.stack([use,use**2],axis=-1)
        cs=np.concatenate([np.zeros_like(z[:1]),np.cumsum(z,axis=0)],axis=0)
        return (cs[counts]-cs[counts-size])/size[:,None,None,None]
    raw=np.stack([history(prior==i,750) for i in (1,2,3,4)])
    h=(raw[0]+raw[1])/2
    v=(raw[2]+raw[3])/2
    p=history(np.ones(len(prior),bool),1500)
    own=h.copy()
    own[:,:,1]=v[:,:,1]
    ref=np.stack([h,v,own,(h+v)/2,p,np.broadcast_to(h[0],h.shape),np.broadcast_to(p[0],p.shape)],axis=2)
    ref=ref.reshape(len(h),-1,2,2)
    mu=ref[...,0];var=ref[...,1]-mu*mu
    assert np.isfinite(var).all() and (var>0).all()
    return mu,np.sqrt(var)

def trajectories(xs,commands,start):
    # The only operation on command IDs is generation of pre-trial reference moments.
    length=np.array(list(map(len,xs)))
    matrix=np.concatenate(xs)
    mu,sd=reference_moments(length,commands,matrix,start)
    for x,m,s in zip(xs[start:],mu,sd,strict=True):
        yield (x[:, :, None, :]-m.reshape(1,x.shape[1],len(MODELS),2)).reshape(len(x),-1,2)/s

def choices(x):
    basis=np.stack([x[:,0],-x[:,0],x[:,1],-x[:,1]],axis=1)
    v=(basis==basis.max(1,keepdims=True))
    return v/v.sum(axis=1,keepdims=True)

def radial(steps):
    assert steps.ndim==3 and steps.shape[2]==2 and len(steps)>0
    pos=steps.cumsum(axis=0)
    # Reversing increments leaves the final displacement unchanged.
    terminal=pos[-1]
    peak=np.abs(pos[:-1]).max(axis=(0,2),initial=0.)
    back=np.abs(terminal-pos[:-1]).max(axis=(0,2),initial=0.)
    end=np.max(np.abs(terminal),axis=1)
    return peak,end,back

def measurements(velocities):
    outputs=[];length=[];decisions=[];early=[]
    for steps in velocities:
        length.append(len(steps))
        outputs.append(radial(steps))
        decisions.append(choices(steps.sum(axis=0)))
        early.append(choices(steps[:25].sum(axis=0)) if len(steps)>25 else np.full_like(decisions[-1],np.nan))
    a,b,r=np.stack(outputs).transpose(1,0,2)
    return dict(peak=a,end=b,reversed=r,length=np.array(length),answer=np.stack(decisions),early=np.stack(early))

def gap(before,end,absolute=False):
    """Unit-free incompatibility. No arbitrary epsilon for a zero pair."""
    delta=abs(before-end) if absolute else np.maximum(before-end,0.)
    denom=before+end
    return np.divide(delta,denom,out=np.zeros_like(delta,dtype=float),where=denom>0)

def costs(peak,end,reversed,length,cap=151):
    """Each early stop upper-bounds every other preterminal maximum."""
    n,k=end.shape
    assert peak.shape==reversed.shape==end.shape and length.shape==(n,)
    assert np.all((length>0)&(length<=cap))
    done=length<cap
    i,j=np.where((~np.eye(n,dtype=bool))&done[None,:])
    def mean(x):return x.mean(0) if len(x) else np.zeros(k)
    li=done[i]
    return {'order':mean(gap(peak[i],end[j])),
            'reverse':mean(gap(reversed[i],end[j])),
            'terminal':mean(gap(end[i[li]],end[j[li]],absolute=True)),
            'within':mean(gap(peak[done],end[done]))}

def weights(loss):
    assert len(loss)>0 and np.isfinite(loss).all()
    best=loss==loss.min()
    return best/best.sum()

def calibrate(record,calibration,indices):
    data={k:record[k][calibration][:,indices] for k in ('peak','end','reversed')}
    losses=costs(**data,length=record['length'][calibration])
    return {k:weights(v) for k,v in losses.items()},losses
