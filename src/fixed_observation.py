"""S130. Fixed write schedule on recorded EEG. Real human labels never enter this module.

The data-generating controller writes every drive tick. A target contact
only limits what the observer can see in one control. The displayed coordinates
are discrete. No inference from the event data that generated the EEG.
"""
from itertools import product
from pathlib import Path
import numpy as np
from pair_graph import graph,arena
from equal_packets import PairClock
from native_signal import History,DEFAULT
from fixed_drive import rightward

OBS=('one','prefix','all','contact')
def tracks(x,theta,step=54.6):
    """Signed horizontal display motion from center, and first-contact outcome."""
    mu=theta[...,0];sd=theta[...,1]
    if not (np.isfinite(theta).all() and (sd>0).all()):raise ArithmeticError('Non-positive scale')
    delta=step*(x-mu[...,None])/sd[...,None]
    value=np.zeros(delta.shape[:-1]);real=np.empty_like(delta)
    for j in range(delta.shape[-1]):
        value=np.clip(value+delta[...,j],-1842.75,1842.75);real[...,j]=value
    touched=abs(real)>=1515.15
    index=touched.argmax(-1)
    hit=touched.any(-1)
    side=np.where(hit,np.where(np.take_along_axis(real,index[...,None],axis=-1)[...,0]>0,1,2),0)
    ticks=np.where(hit,index+1,delta.shape[-1])
    return np.floor(2047.5+real).astype(np.int16),side,ticks

def direct(x,signs,L):
    """Independent literal queues for generation, binary signs indexed from zero."""
    v=History(length=L);out=[]
    for packet,k in zip(x,signs,strict=True):
        out.append(v.affine());v.observe(int(k),packet)
    return np.array(out)

def free(x,L):
    m=PairClock(L,DEFAULT[:1]);out=[]
    for p in x:
        out.append(m.affine()[0]);m.consume(p[:,None])
    return np.stack(out)

def option_states(x,j,older,L):
    """Every distinct state at half-pair j; caller never passes any sign data."""
    if not (len(x[j][0])>0 and sum(len(q[0]) for q in x[:j])>=L):raise ValueError('Full histories required')
    states=[];words=[]
    for r in product((0,1),repeat=len(older)):
        order=dict(zip(older,r,strict=True))
        left=np.concatenate([p[order.get(i,0)] for i,p in enumerate(x[:j])]+[x[j][0]])[-L:]
        right=np.concatenate([p[1-order.get(i,0)] for i,p in enumerate(x[:j])])[-L:]
        mu=(left.mean()+right.mean())/2
        var=(left@left+right@right)/(2*L)-mu**2
        if var<=0:raise ArithmeticError('Singular state')
        states.append((mu,np.sqrt(var)));words.append(r)
    return words,np.array(states)

def accept(display,edge,tick,observed,side,length):
    """Allow all candidates consistent with the published channel, including ties."""
    same=(display==observed)
    return np.stack([same[:,0],same[:,:length].all(1),same.all(1),(edge==side)&(tick==length)])

def level_sets(M,x,L,rows):
    full,flags=arena(M);out={}
    for j,older in rows.items():
        words,theta=option_states(x,j,older,L)
        q,u,n=tracks(x[j][1],theta)
        sets=[]
        for r in words:
            s=full
            for i,k in zip(older,r,strict=True):
                mask=flags[i]^flags[j]
                s&=mask if k else full^mask
            sets.append(s)
        assert sum(s.bit_count() for s in sets)==full.bit_count()
        out[j]=(q,u,n,sets)
    return out

def constrain(M,images,display,side,ticks):
    full,flags=arena(M);results=[full]*len(OBS)
    for j,(q,u,n,sets) in images.items():
        i=2*j+1
        compatible=accept(q,u,n,display[i],side[i],ticks[i])
        for k,allowed in enumerate(compatible):
            accept_set=0
            for a,s in zip(allowed,sets,strict=True):
                if a:accept_set|=s
            results[k]&=accept_set
    vals=[]
    for s in results:
        known=sum(not bool(s&v) or not bool(s&(full^v)) for v in flags) if s else 0
        vals.append((s.bit_count(),known))
    return results,np.array(vals)

def exercise(x,L,rep,rng):
    """Generate two independent histograms of sign assignments; assess the first one."""
    if len(x)%2 or x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Need complete pairs')
    M=len(x)//2
    pairs=x.reshape(M,2,-1)
    links=graph([x.shape[1]]*M,L)
    if not links:raise ValueError('No mature probe')
    images=level_sets(M,pairs,L,links)
    signs=rng.integers(2,size=(2,rep,M))
    both=np.stack([signs,1-signs],axis=-1).reshape(2,rep,2*M)
    theta=np.stack([np.stack([direct(x,s,L) for s in block]) for block in both])
    w=free(x,L)
    error=np.max(abs(theta[:,:,::2]-w[::2])/(1+abs(w[::2])))
    if error>1.e-9:raise AssertionError(error)
    display,side,ticks=tracks(x,theta)
    u,v,k=tracks(x,w)
    # Regenerate from an independent copy, making no sign choices in either pass.
    u2,v2,k2=tracks(x,free(x.copy(),L))
    changed=((side[0]!=side[1])|(ticks[0]!=ticks[1]))
    free_diff=(v!=v2)|(k!=k2)
    pair_match=(side==v)&(ticks==k)
    meta=dict(trials=rep*M,closed=int(changed[:,::2].sum()),open=int(changed[:,1::2].sum()),
       free_changed=int(free_diff.sum())*rep,free_trace_diff=int((u!=u2).any(1).sum())*rep,
       native_free_closed=int((~pair_match[0,:,::2]).sum()),native_free_open=int((~pair_match[0,:,1::2]).sum()),
       relative_error=error,probes=rep*len(links))
    assert not (meta['closed'] or meta['free_changed'] or meta['free_trace_diff'])
    stats=[]
    for h in range(rep):
        retained,info=constrain(M,images,display[0,h],side[0,h],ticks[0,h])
        ref=sum(int(g^signs[0,h,0])<<i for i,g in enumerate(signs[0,h,1:]))
        missing=[int(not ((v>>ref)&1)) for v in retained]
        if not info[:,0].min():raise ArithmeticError('Empty digital set')
        assert (retained[2]&retained[1])==retained[2] and (retained[1]&retained[0])==retained[1]
        for method,(n,k),miss in zip(OBS,info,missing,strict=True):
            stats.append(dict(method=method,assignments=n,forced=k,unique=int(n==1),excluded=miss,
                              uncertainty=np.log2(n),recovered=M-1-np.log2(n)))
    return meta,stats

def physio(source,p,task):
    data=[]
    for run in {'MI':(4,8,12),'ME':(3,7,11)}[task]:
        path=source/f'S{p:03}R{run:02}.npz'
        with np.load(path) as v:
            data.append(rightward(v['amp']))
    return np.concatenate(data)
