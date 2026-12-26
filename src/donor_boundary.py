"""S387. Same person, different block. Use the *recipient* schedule on donor EEG.
Score the endpoints and output hypothesis on blinded means and with an
independent flash classifier. Keep no raw waveform in the public tree.
"""
from collections import defaultdict
from pathlib import Path
import os
import io
import sys
import zipfile
import json
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE,ROOT,LCD,tab
from appliance_eeg import collect,bins,flat,regularized_direction,route,center,idx,interval
from lag_remainder import smooth,filter_mean
from bag_boundary import LAG,preprocess,origin,argprob
from appliance_native import digest
from appliance import parse,streams


CACHE=BASE/'s387cache'
OUT=BASE/'s387out'


def permutation(records):
    """Key by donor hash. All complete test records used exactly once."""
    by=defaultdict(list)
    for rec in records:
        for f in parse(rec)[0]:
            if f.phase=='Q' and f.eligible:
                by[f.person].append((f,rec))
    match={}
    for who,r in by.items():
        r=sorted(r,key=lambda t:t[0].trial)
        assert len(r)>=2
        for (recipient,_),(donor,src) in zip(r,r[1:]+r[:1]):
            assert recipient!=donor and src['source'][13] not in match
            match[src['source'][13]]=(recipient,donor,src)
    return match


def block_weights(g):
    """Same model as primary. No native BS calibration; leave BS without this readout."""
    p=OUT/g
    p.mkdir(parents=True,exist_ok=True)
    if g=='BS':return
    b=collect(g,['person','phase','digits','cue','flash','key'])
    train=b.phase!='Q'
    x=flat(bins(b.flash,'post'))
    y=b.digits==b.cue[:,None]
    result={}
    for u in np.unique(b.person[~train]):
        sub=(b.person==u)&train
        if not sub.any():sub=train
        w=regularized_direction(x[sub],y[sub])
        result[str(u)]=w
        ix=np.flatnonzero((b.person==u)&~train)
        with np.load(BASE/'s378out'/g/('%02d.npz'%u)) as a:
            assert np.array_equal(a['key'],b.key[ix])
            np.testing.assert_allclose(x[ix]@w,a['flash'],rtol=1.e-8,atol=1.e-7)
    np.savez(p/'weights.npz',**result)
    print(g,len(result),'calibration fits crosschecked')


def whiten(z):
    m=z.reshape(-1,z.shape[-1])
    C=m.T@m/len(m)
    l,Q=np.linalg.eigh(C)
    good=l>np.finfo(float).eps*len(C)*l.max()
    if not good.any():raise ValueError('degenerate bag')
    a=Q[:,good]/np.sqrt(l[good])
    return z@a,l.sum()**2/(l@l)


def evaluate_mean(x,d):
    z=preprocess(x)
    w,r=whiten(z)
    s=smooth(d)
    for key,a in [('plain',z),('spatial',w)]:
        b=filter_mean(a,s)
        yield key,argprob(origin(b,d)),argprob(origin(b[:,::-1],d)),r


def issued_means(windows,ids):
    assert windows.shape[1:]==(400,31)
    w=windows.astype(float)
    w-=w.mean(1,keepdims=True)
    return np.stack([w[ids==j].sum(0)for j in range(int(ids.max())+1)])


def waveform_score(win,w,ids,k):
    v=win.astype(float).reshape(len(win),16,25,31).mean(2)
    b=center(v[:,4:]-v[:,:4].mean(axis=1,keepdims=True))
    scale=np.median(np.abs(np.diff(b,axis=1)))
    if not scale>0:raise ValueError('no scale')
    z=b.reshape(len(b),-1)@w/scale
    a,_=route(z[None,:],ids[None,:],k)
    return argprob(a[0].mean(0))


def observe(x,pair,weights):
    f,own,src=pair
    g=f.g
    d=LAG[g]
    assert x.shape[1]==31 and digest(x)==src['hashes'][0]
    seed=3870000+int.from_bytes(bytes.fromhex(src['source'][13][:8]),'big')
    rng=np.random.default_rng(seed)
    output=[]
    for design,frame in [('same',own),('replacement',f)]:
        ids=np.asarray(frame.digits)-1
        pos=np.asarray(frame.ticks)
        K=frame.k
        if design=='same':
            positions={'same':pos}
        else:
            rel=pos-pos[0]
            assert rel[-1]+400<len(x)
            positions={'circular':rel+rng.integers(len(x)),
                       'independent':rng.integers(len(x),size=len(pos)),
                       'contiguous':rel+rng.integers(100,len(x)-rel[-1]-300+1)}
        def put(tag,model,q,end,r):
            output.append(dict(g=g,person=frame.person,key=frame.stream,donor=own.stream,view=tag,model=model,
                       first=q[ids[0]],command=q[frame.cue-1],
                       last=end[ids[-1]] if end is not None else np.nan,rank=r,donor_target_equal=own.cue==frame.cue))
        for tag,t in positions.items():
            win=x[(t[:,None]+np.arange(-100,300))%len(x)]
            a=issued_means(win,ids)
            if weights is not None:
                q=waveform_score(win,weights[str(frame.person)],ids,K)
                put(tag,'flash',q,None,np.nan)
            for model,q,e,r in evaluate_mean(a,d):
                put(tag,model,q,e,r)
            if tag=='circular':
                y=np.stack([np.roll(v,rng.integers(len(v)),axis=0) for v in a])
                for model,q,e,r in evaluate_mean(y,d):put('independent_mean_origin',model,q,e,r)
    return output


def main(g,seq):
    bag=OUT/g
    rec=permutation(streams(json.loads((BASE/'s281'/(g+'.json')).read_bytes())))
    if seq==['fit']:
        block_weights(g);return
    if seq==['list']:
        a=json.loads((ROOT.parent/'scratch/drive/jobs'/('Appliance-'+g+'.json')).read_bytes())
        ii=[j for j,b in enumerate(a['groups'],1) if any(x['sha256']in rec for x in b)
              and not (bag/('%04d.csv'%j)).exists()]
        print(json.dumps(ii))
        return
    if seq==['check']:
        a=pd.concat([pd.read_csv(p)for p in bag.glob('*.csv')],ignore_index=True)
        rows=a.groupby(['view','model'])
        for (view,m),u in rows:
            assert len(u)==u.key.nunique()==u.donor.nunique()==len(rec)
            if view!='same':assert (u.key!=u.donor).all()
        print(g,len(rec),len(a))
        return
    weights=None
    if g!='BS':
        with np.load(bag/'weights.npz')as a:weights=dict(a)
    for j in seq:
        p=CACHE/('Appliance-%s-%04d.zip'%(g,int(j)))
        rows=[]
        with zipfile.ZipFile(p)as z:
            for item in json.loads(z.read('manifest.json'))['items']:
                if item['sha256'] not in rec:continue
                b=z.read(item['member'])
                assert digest(b)==item['sha256']
                x=loadmat(io.BytesIO(b),variable_names=['sig_vec'])['sig_vec'].T
                rows.extend(observe(np.ascontiguousarray(x),rec[item['sha256']],weights))
        dest=bag/('%04d.csv'%int(j))
        assert rows
        tmp=dest.with_suffix('.part')
        pd.DataFrame(rows).to_csv(tmp,index=False)
        tmp.replace(dest)
        assert not p.is_symlink() and p.parent==CACHE
        p.unlink()
    print(g,len(seq))


def summary():
    f=pd.concat([pd.read_csv(p)for p in OUT.glob('*/*.csv')],ignore_index=True)
    out=[];paired=[]
    for g in list(LAG)+['LCD']:
        a=f[f.g.isin(LCD) if g=='LCD' else f.g==g]
        for model,w in a.groupby('model'):
            for view,u in w.groupby('view'):
                h=u.groupby(['g','person'])
                for stat in ['first','last','command','rank']:
                    z=h[stat].mean().dropna()
                    if not len(z):continue
                    out.append(dict(g=g,view=view,model=model,stat=stat,n=len(u),persons=len(z),
                             **interval(z.to_numpy(),idx(g,z.index.get_level_values('g'),seed=387))))
            for stat in ['first','command']:
                p=w.pivot_table(index=['g','person'],columns='view',values=stat)
                for x,y in [('circular','independent'),('contiguous','independent'),('circular','independent_mean_origin'),('same','circular')]:
                    if x in p and y in p:
                        paired.append(dict(g=g,model=model,stat=stat,contrast=x+'_minus_'+y,
                            **interval((p[x]-p[y]).to_numpy(),idx(g,p.index.get_level_values('g'),seed=387))))
    tab(387,'observed',out);tab(387,'paired',paired)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:main(sys.argv[1],sys.argv[2:])
