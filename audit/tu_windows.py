"""S295 TU Berlin. Derive physical tables and keep answers entirely separate."""
import hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as io
from tu_material import inventory,sha,ROOT
from oddball_windows import bins
from panel_windows import SITES
SITES16=SITES+'F3 F4 C3 C4 CP1 CP2 FC1 FC2'.split()
ITEMS={'AMUSE':6,'PASS':9,'Center':6,'RSVP':30}
def identity(x):
    return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()
def markers(r,m,tag):
    v=m['event']
    trial=m.get('trial_idx',v.get('trial_idx')).astype(int)
    s=m.get('stimulus',v.get('stimulus')).astype(int)
    np.testing.assert_array_equal(r['y_stim'],s)
    idx=r['y_trialIdx'].astype(int)
    np.testing.assert_array_equal(idx,trial)
    rate=int(r['fs'])
    assert rate in (200,250)
    ticks=r['trial'].astype(int)-1
    delta=ticks+1-m['time'].astype(float)*rate/1000
    if abs(delta).max()>.50001:raise ValueError(('clock',tag,np.min(delta),np.max(delta)))
    assert len(ticks)==len(s)==len(idx)
    assert np.min(ticks)>=0 and np.max(ticks)<len(r['X']) and np.all(np.diff(ticks)>=0)
    assert set(np.unique(s))==set(range(1,ITEMS[tag]+1))
    return idx,s-1,ticks,abs(delta).max()
def overlap(x,y,t,u,hz):
    # Duplicate whole raw buffers and shared clock origin are checked
    # separately from row-level equality of actually used measurements.
    same=x.shape==y.shape and identity(x)==identity(y)
    h=[identity(z) for z in (x,y)]
    left=lambda v:np.stack([v[:,j]for j in (0,1,2,3)],axis=1).copy()
    def token(z):
        a=left(z)
        return a.view(np.dtype((np.void,a.dtype.itemsize*4))).ravel()
    def used(z,v):
        a=np.zeros(len(z)+1,dtype=int)
        np.add.at(a,np.maximum(0,v-hz),1)
        np.add.at(a,np.minimum(len(z),v+int(np.ceil(.75*hz))),-1)
        return np.flatnonzero(a.cumsum()[:-1]>0)
    a=used(x,t);b=used(y,u)
    p=token(x[a]);q=token(y[b])
    common,i,j=np.intersect1d(p,q,return_indices=True)
    # Exact all-channel matches among representatives of common keys.
    # Separately count duplicate keys so a collision cannot imply absence.
    unique=len(np.unique(p))==len(p)and len(np.unique(q))==len(q)
    eq=np.all(x[a[i]]==y[b[j]],axis=1)
    return dict(same_buffer=same,first_sha=h[0],second_sha=h[1],
        used0=len(a),used1=len(b),key_unambiguous=unique,common_keys=len(i),common_rows=int(eq.sum()),
        exact_used_clock=len(np.intersect1d(a,b))if same else 0,common_onset=len(np.intersect1d(t,u))if same else 0)
def check_labels(r,m,ids,x):
    assert str(r['classes'][0]).strip().lower()=='target'
    assert len(r['classes'])==2
    y=r['y'].astype(int)
    np.testing.assert_array_equal(m['y'].argmax(0)+1,y)
    np.testing.assert_array_equal(m['y'].sum(0),np.ones(len(y)))
    out=[]
    for h in np.unique(ids):
        j=np.flatnonzero(ids==h);positive=y[j]==1
        a,b=np.unique(x[j][positive],return_counts=True)
        choice=int(a[0])if len(a)==1 else -1
        consistent=choice>=0 and np.array_equal(x[j]==choice,positive)
        K=x.max()+1
        n=np.bincount(x[j],minlength=K)
        block=(len(j)%K==0 and (np.sort(x[j].reshape(-1,K),axis=1)==np.arange(K)).all())
        out.append(dict(trial=int(h),entries=len(j),letters=len(a),positives=int(positive.sum()),
            choice=choice,perfect=bool(consistent),max_support=int(b.max())if len(b)else 0,
            nmin=n.min(),nmax=n.max(),permutation=bool(block),script=identity(x[j].astype('<i4')),
            first=int(j[0]),last=int(j[-1]),contiguous=len(j)==j[-1]-j[0]+1))
    return y,out
def extract(base,tag,i):
    code=tag+f'-{i:02}'
    raw=base/('tu-'+code);f=raw/'record.mat';d=base/'s295features'/code;d.mkdir(exist_ok=True,parents=True)
    receipt=pd.read_csv(raw/'receipt.csv').iloc[0]
    assert f.stat().st_size==receipt.bytes and sha(f)==receipt.sha256
    v=io.loadmat(f,simplify_cells=True)
    assert len(v['data'])==len(v['bbci_mrk'])==2
    rec=[];events=[];sensors=[]
    for stage,(r,m)in enumerate(zip(v['data'],v['bbci_mrk'],strict=True)):
        idx,x,tick,error=markers(r,m,tag)
        names=list(r['channels']);rate=int(r['fs'])
        assert len(names)==len(set(names))==r['X'].shape[1]
        selected=SITES16+[c for c in ['EOGv','EOGh']if c in names]
        vals=r['X'][:,[names.index(t)for t in selected]]
        post,ok=bins(vals,tick,rate)
        pre,early=bins(vals,tick,rate,False)
        assert np.isfinite(post[ok]).all()and np.isfinite(pre[early]).all()
        u=dict(post=post,pre=pre,channels=np.array(selected),trial=idx,physical=x,
            ticks=tick,rate=rate,complete_post=ok,complete_pre=early)
        w=d/f'view{stage}.npz'
        np.savez_compressed(w,**u)
        with np.load(w,allow_pickle=False)as data:
            for name,q in u.items():np.testing.assert_array_equal(data[name],q)
        sensors.append((r['X'],tick,rate))
        # No y, phrase or answer in the physical feature file.
        y,stats=check_labels(r,m,idx,x)
        np.savez_compressed(d/f'labels{stage}.npz',annotations=y)
        events.extend(dict(stage=stage,duplicate_samples=int(np.sum(np.diff(tick[idx==q['trial']])==0)),**q)for q in stats)
        rec.append(dict(tag=tag,index=i,stage=stage,events=len(idx),duplicate_samples=int(np.sum(np.diff(tick)==0)),trials=len(stats),values=len(vals),sites=len(selected),
           leads=len(names),hz=rate,channels=' '.join(selected),raw_sha=receipt.sha256,feature_sha=sha(w),bytes=receipt.bytes,
           stim_sha=identity(x),clock_sha=identity(tick),clock_err=error,tick_min=tick.min(),tail=len(vals)-tick.max(),
           valid_post=ok.sum(),valid_pre=early.sum(),n_invalid=sum(not q['perfect']for q in stats),
           balanced=sum(q['permutation']for q in stats),min_repeats=min(q['nmin']for q in stats)))
    (q,t,h),(z,u,l)=sensors
    assert h==l
    check=overlap(q,z,t,u,h)
    pd.DataFrame([check]).to_csv(d/'overlap.csv',index=False)
    pd.DataFrame(events).to_csv(d/'trials.csv',index=False)
    table=pd.DataFrame(rec)
    table.to_csv(d/'summary.csv',index=False)
    print(code,table.events.sum(),table.trials.sum(),table.n_invalid.sum(),table.min_repeats.min(),
          check['same_buffer'],check['common_rows'],check['exact_used_clock'],flush=True)
if __name__=='__main__':extract(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
