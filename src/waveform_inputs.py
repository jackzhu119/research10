"""S476/S477. Separate source verification and simulation from model inputs."""
from functools import lru_cache
import io
import hashlib
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat

from first_order import BASE, load_records, streams
from terminal_views import STORE
from relative_times import OFFSETS, relations
from epoch_reassembly import overlaps
from command_traces import node
from independent_net import DEVS, TAGS, down
from bag_boundary import preprocess
from display_conventional import bag
from appliance_native import catalog, describe, checked, digest, sparse
from appliance_epoch_bag import cz
from paired_waveform import reflect, paired_white, audit_reflection


def plans(tag):
    """Clean physical IDs and sample locations only. No target flags or stop markers."""
    if tag in DEVS:
        out=[]
        for p in range(2,22):
            folder='%02d'%((p-1)//3+1)
            key='%02d-01-%02d'%(p,1+DEVS.index(tag))
            with np.load(STORE/'vr'/folder/(key+'.npz')) as z:
                t=z['ticks'].reshape(12,60)
                c=z['clean'].reshape(12,60)
            assert np.all(np.diff(t.ravel())[11::12]>len(OFFSETS))
            assert (np.sort(c.reshape(-1,12),axis=1)==np.arange(12)).all()
            for j in range(12):
                out.append((t[j],c[j],p))
        return out
    from held_appliance import pool
    frames,_,_,_=pool(tag)
    return [(np.asarray(x.ticks),np.asarray(x.digits)-1,x.stream) for x in frames]


@lru_cache(maxsize=1)
def lee_catalog():
    records=load_records(BASE/'s281')
    files={x.key:x.meta for r in catalog() if (x:=describe(r)) and x.phase=='Q'}
    observed={u['source'][0]:u for g in records for u in streams(records[g]) if u['source'][0][4]=='Q'}
    return files,observed


def appliance_record(key):
    files,observed=lee_catalog()
    raw=checked(BASE/'ms',files[key])
    z=loadmat(io.BytesIO(raw),variable_names=['sig_vec','trigger'])
    x=np.ascontiguousarray(z['sig_vec'].T)
    events=z['trigger'].ravel()
    rec=observed[key]
    assert rec['hashes']==[digest(x),digest(events)] and sparse(key,events)==rec['clock']
    assert x.shape[1]==31
    return x


@lru_cache(maxsize=1)
def display_record(tag,p):
    from additional_marker_sources import record
    name='subject_%02d_%s.mat'%(p,tag)
    path=BASE/'s444source'/'vr'/('%02d'%((p-1)//3+1))/name
    raw=path.read_bytes()
    assert 'md5:'+hashlib.md5(raw).hexdigest()==record('vr')[name]['checksum']
    x=loadmat(io.BytesIO(raw),variable_names=['data'])['data']
    if x.shape[1]!=22:x=x.T
    if x.shape[1]!=22:raise ValueError('display matrix')
    return np.ascontiguousarray(x[:,1:17])


def held_sample(tag,i,plan):
    t,ids,key=plan
    dev=tag in DEVS
    x=display_record(tag,key) if dev else appliance_record(key)
    off=OFFSETS if dev else np.arange(-100,300)
    if t[0]+off[0]<0 or t[-1]+off[-1]>=len(x):raise ValueError('epoch outside input')
    seed=[463,DEVS.index(tag),key,i%12,8] if dev else [477,TAGS.index(tag),i]
    order=np.random.default_rng(seed).permutation(len(ids))
    w=np.asarray(x[t[order,None]+off],dtype=np.float64)
    return w,ids[order],order


def average(x,code,dev):
    """Recreate the respective S463 and S383/S400 real-data transformations."""
    if dev:return bag(x,code)
    k=len(code)//10
    if np.any(np.bincount(code,minlength=k)!=10):raise ValueError('code counts')
    v=x-x[:,0:1,:]
    s=np.stack([v[code==j].sum(axis=0) for j in range(k)])
    z=(s-s.mean(axis=1,keepdims=True)).astype('float32')
    a=preprocess(z)/10
    rms=(a*a).mean()**.5
    if not np.isfinite(rms) or rms==0:raise ValueError('unusable input')
    return (a/rms).transpose(0,2,1)


def graph(x,dev,groups=None):
    if dev:
        if groups is None:
            g=relations(x)
            return node(g),np.count_nonzero(g)
        # Reproduce S475's within-repetition measurement. No order or
        # identifiers inside a set. The downstream head never sees groups.
        g=np.zeros((len(x),len(x)),int)
        for j in np.unique(groups):
            u=np.flatnonzero(groups==j)
            if len(u)!=12:raise ValueError('bad repetition')
            g[np.ix_(u,u)]=relations(x[u])
    else:
        w=x[:,:,16]
        g=overlaps((w-w[:,:100].mean(1,keepdims=True)).astype('float32'))
    return node(g),np.count_nonzero(g)


def clock_nodes(t,dev):
    """For diagnostics only, never feeds the waveform scorer."""
    maxlag=len(OFFSETS)-4 if dev else 200
    d=t[None,:]-t[:,None]
    g=np.where((d>0)&(d<=maxlag),d,0)
    return node(g),np.count_nonzero(g)


def empty_view(tag,n):
    dev=tag in DEVS
    k=12 if dev else 4 if tag=='LCD' else 6
    channels=16 if dev else 31
    events=60 if dev else k*10
    s=np.empty((n,events,2),np.int32)
    return SimpleNamespace(tensor=np.empty((n,k,channels,103),'f'),code=np.empty((n,events),np.uint8),
       nodes=s,whole=np.empty_like(s) if dev else s,
       edges=np.empty(n,int),whole_edges=np.empty(n,int),clock_errors=np.empty(n,int))


def batches(tag,plans,draw=None):
    """Stream one command at a time. The NN and graph share the exact event rows."""
    dev=tag in DEVS
    n=len(plans)
    real=draw is None
    labels=['real','reflected','restored'] if real else ['clock','disjoint']
    acc={m:empty_view(tag,n) for m in labels}
    stats=[]
    if not dev and real:
        assert all(cz(g)==16 for g in set(key[:2] for _,_,key in plans))
    width,channels,fs=(len(OFFSETS),16,512) if dev else (400,31,500)
    for begin in range(0,n,24):
        wave={key:[]for key in labels}
        for i in range(begin,min(n,begin+24)):
            t,id0,key=plans[i]
            if real:
                a,ids,p=held_sample(tag,i,plans[i])
                b=reflect(a,ids)
                c=reflect(b,ids)
                row=audit_reflection(a,b,ids)
                row['restore_error']=np.linalg.norm((c-a).ravel())/np.linalg.norm(a.ravel())
                stats.append(row)
                v=(a,b,c)
            else:
                a,b,p=paired_white(t,width,channels,[476,TAGS.index(tag),draw,i])
                ids=id0[p]
                v=(a,b)
            expected,edges=clock_nodes(t[p],dev)
            for name,values in zip(labels,v):
                w=acc[name]
                wave[name].append(average(values,ids,dev))
                w.code[i]=ids
                w.whole[i],w.whole_edges[i]=graph(values,dev)
                if dev and real:
                    w.nodes[i],w.edges[i]=graph(values,dev,p//12)
                else:
                    if dev:w.nodes[i]=w.whole[i]
                    w.edges[i]=w.whole_edges[i]
                target=expected
                if name in ('disjoint','reflected'):
                    target=np.zeros_like(expected)
                    target[:,0]=1
                w.clock_errors[i]=np.any(w.nodes[i]!=target,axis=1).sum()
                if not real:
                    if w.clock_errors[i] or w.edges[i]!=(edges if name=='clock' else 0):
                        raise ValueError('noise graph identity failed')
        for name,values in wave.items():
            x=np.stack(values)
            q=down(x.reshape(-1,*x.shape[2:]),fs)
            v=acc[name].tensor
            v[begin:begin+len(x)]=q.reshape(len(x),*v.shape[1:])
    cert={k:max(z[k] for z in stats) for k in stats[0]} if stats else {}
    return acc,cert
