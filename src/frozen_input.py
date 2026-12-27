"""S476–477. Locked EEGNet and additive readouts, no training or tuning.
The neural input is a tensor of code means. The overlap observer consumes
shuffled segments from the very same multichannel input. The explicit
comparator is the only scoring branch given schedule fields.
"""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd

from first_order import ROOT
from independent_net import (SEEDS, network, state_path,
                             OUT as NET, DEVS)
from neural_augmentation import OUT as STACK, exposures, nested
from terminal_observers import density
from bci_audit import top


def candidates(z, dev):
    v=(z[:,:6,None]+z[:,None,6:]).reshape(-1,36) if dev else z
    return v-v.mean(axis=1,keepdims=True)


def roster(ids, k):
    ids=np.asarray(ids)
    limit=12 if k==36 else k
    if (ids.ndim!=2 or ids.dtype.kind not in 'iu' or not np.all((0<=ids)&(ids<limit))
            or k not in (4,6,36)):
        raise ValueError('unclean routing codes')
    if k==36:
        m=(ids[:,:,None]==np.arange(k)//6)|(ids[:,:,None]==6+np.arange(k)%6)
    else:
        m=ids[:,:,None]==np.arange(k)
    if np.any(m.sum(axis=1)!=10):
        raise ValueError('unbalanced membership')
    return m


def hidden_input(nodes, membership, lookup):
    """One held fold. No time fields, labels or waveform values enter here."""
    if nodes.shape!=(*membership.shape[:2],2) or nodes.dtype.kind not in 'iu':
        raise ValueError('expected integer node features')
    root, lag=nodes[:,:,0],nodes[:,:,1]
    if (root<0).any() or (root>1).any() or (lag<0).any() or (lag>=len(lookup)).any():
        raise ValueError('invalid nodes')
    event=np.stack((root,lookup[lag]),axis=-1)
    v=np.swapaxes(membership,1,2) @ event
    return v-v.mean(axis=1,keepdims=True)


def hidden_head(net,nodes,ids,fold,locked):
    """The detector output and clean membership join only at pooling."""
    m=roster(ids,net.shape[1])
    z=np.empty_like(net,dtype=float)
    if set(fold)!=set(range(len(locked))):raise ValueError("incomplete hidden fold roster")
    for j,head in enumerate(locked):
        pick=fold==j
        v=hidden_input(nodes[pick],m[pick],head.lookup)
        z[pick]=v@head.w[:2]+net[pick]*head.w[-1]
    if not np.isfinite(z).all():raise ValueError('nonfinite frozen combination')
    return z


def explicit_head(net,fold,explicit):
    out=np.empty_like(net,dtype=float)
    if set(fold)!=set(range(len(explicit))):raise ValueError("incomplete explicit fold roster")
    for j,(fixed,weight) in enumerate(explicit):
        b=fold==j
        out[b]=fixed+weight*net[b]
    return out


def coefficients(tag):
    """Read archived S475 weights, undo training-only scales. No optimizer.

    The nested training-fold and held data undergo separate indexing.
    Returning the explicit inputs separately keeps these fields out of the
    hidden readout. The test labels are used solely in integrity checks.
    """
    a=exposures(tag)
    with np.load(STACK/(tag+'_nested.npz'),allow_pickle=False) as z:
        E=z['evidence']
        for name,v in [('person',a.people),('fold',a.fold),('y',a.y)]:
            np.testing.assert_array_equal(z[name],v)
    with np.load(STACK/(tag+'_stack.npz'),allow_pickle=False) as z:
        ref=dict(z)
    w=pd.read_csv(ROOT/'results/S475/weights.csv')
    dev=tag in DEVS
    cols=['interior','terminal'] if dev else ['first']
    pars=[];ex=[];audit=[]
    for j in range(5):
        held=a.fold==j
        tr=~held
        if set(a.people[tr])&set(a.people[held]):raise ValueError('split')
        t,other=nested(a,j)
        real=candidates(E[j],dev)
        u=np.concatenate([t[tr],real[tr,:,None]],axis=2)
        scale=np.sqrt(np.mean(u**2,axis=(0,1)))
        scale[scale==0]=1.
        def load(name):
            s=w[(w.tag==tag)&(w.outer==j)&(w.model=='joint_'+name)]
            if len(s)!=1:raise ValueError('coefficient row')
            return s[cols+['origin','lag','neural']].to_numpy()[0]/scale
        wh=load('hidden')
        we=load('explicit')
        assert (wh[:-3]==0).all() and (we[-3:-1]==0).all() and min(wh[-1],we[-1])>0
        # Only real training-fold gap counts are used for this table.
        look=density(a.C[tr,0,:,1],a.Y[tr],np.arange(411))
        pars.append(SimpleNamespace(w=wh[-3:],lookup=look))
        term=t[held,:,:-2]@we[:-3]
        ex.append((term,we[-1]))
        errors=[]
        for name,out in [('eeg',real[held]),('joint_explicit',term+real[held]*we[-1])]:
            r=ref[name][held]
            np.testing.assert_allclose(out,r,atol=1.e-8,rtol=1.e-10)
            np.testing.assert_array_equal(top(out),top(r))
            errors.append(np.max(np.abs(out-r)))
        for m,key in enumerate(['joint_hidden','same_clock','disjoint']):
            hidden=hidden_input(a.C[held,m],a.membership[held],look)
            np.testing.assert_allclose(hidden,t[held,:,-2:] if m==0 else other[m-1],atol=1.e-10)
            z=hidden@wh[-3:-1]+real[held]*wh[-1]
            np.testing.assert_allclose(z,ref[key][held],atol=1.e-8,rtol=1.e-10)
            np.testing.assert_array_equal(top(z),top(ref[key][held]))
            errors.append(np.max(abs(z-ref[key][held])))
        audit.append(dict(tag=tag,fold=j,train_people=len(set(a.people[tr])),
                    held_people=len(set(a.people[held])),decisions=int(held.sum()),matched_heads=len(errors),
                    max_abs_error=max(errors),top_changes=0))
    return a,pars,ex,audit


@lru_cache(maxsize=60)
def frozen_model(tag,seed,j):
    import torch
    dest=state_path(tag,seed,j,'real')
    channels=16 if tag in DEVS else 31
    model=network(channels)
    with np.load(NET/'models'/tag/dest.name,allow_pickle=False) as z:
        model.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files},strict=True)
    return model.requires_grad_(False).eval()


def neural(tag,tensor,fold):
    """Classify in unmodified S472 outer folds with all three saved networks."""
    import torch
    n,k,c,t=tensor.shape
    if len(fold)!=n or set(fold)!=set(range(5)) or t!=103 or tensor.dtype!=np.float32:
        raise ValueError('invalid held tensor')
    out=np.full((len(SEEDS),n,k),np.nan)
    with torch.inference_mode():
        for j in range(5):
            idx=np.flatnonzero(fold==j)
            q=torch.from_numpy(np.ascontiguousarray(tensor[idx].reshape(-1,c,t)))
            for si,seed in enumerate(SEEDS):
                model=frozen_model(tag,seed,j)
                p=torch.cat([model(v) for v in q.split(128)]).numpy()
                out[si,idx]=(p[:,1]-p[:,0]).reshape(-1,k)
    if not np.isfinite(out).all():raise ValueError('nonfinite network outputs')
    return candidates(out.mean(0),tag in DEVS)
