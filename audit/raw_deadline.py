"""Native ds005028 test of prefix invariance of three processing choices.

Offline MOABB raw steps are tested only for the extra use case of claiming
an early deadline. No benchmark or device is presumed to make this claim.
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256,file_digest
from pathlib import Path
from functools import lru_cache
from importlib.metadata import version
import numpy as np,pandas as pd
from scipy.signal import sosfiltfilt,sosfilt
import json,sys
from language_inputs import (native,CH,HOME,ID,DATA,eeg_view,read_dat)
from free_transfer import (ROOT,BASE,tab,save,verify,features,train,margin,tasks,OUT as FROZEN,
                           stamp,digest,split_max)
from free_clock import SAVE as QUALITY
from threadpoolctl import threadpool_limits

OUT=BASE/'s790pred'
EVAL=BASE/'s790scores'
FILTERS=['none','offline','forward']
MODES=['whole','cut','suffix']


def verify_inputs():
    verify()
    assert stamp()==pd.read_csv(ROOT/'results/S773/seal.csv').iloc[0].to_dict()
    assert digest([QUALITY/'audit.csv'])==pd.read_csv(ROOT/'results/S771/readout.csv').iloc[0].to_dict()


def records(k):
    meta=[json.loads(x)for x in (HOME/'manifest.ndjson').read_text().splitlines()]
    persons='sub-%02d_'%k
    t=[v for v in meta if persons in Path(v['file']).name and 'ses-train'in v['file']]
    h=[(i,v)for i,v in enumerate(tasks()) if persons in Path(v['file']).name]
    assert len(t)==6 and h
    return sorted(t,key=lambda q:q['file']),h


def sealed():
    return digest([OUT/f'{i:02}.npz'for i in range(1,12)])


def raw(v):
    f=HOME/ID/v['file']
    with f.open('rb')as q:assert file_digest(q,'sha256').hexdigest()==v['sha256']
    r=native(f)
    assert np.isfinite(r['x']).all()and r['x'].shape[1]==8
    t=r['t'];m=r['mask'];idx=r['trial']
    with np.load(DATA/'clock'/(f.stem+'.npz'))as q:
        np.testing.assert_array_equal(t,q['tick']);np.testing.assert_array_equal(idx,q['trial'])
    with np.load(DATA/'design'/(f.stem+'.npz'))as q:
        np.testing.assert_array_equal(m,q['display'])
    return r


@lru_cache(maxsize=1)
def system():
    import mne
    from moabb.paradigms import P300
    assert version('moabb')=='1.7.2'and version('mne')=='1.11.0'
    mne.set_log_level('ERROR')
    p=P300()
    assert p.filters==[[1,24]]
    step,=p._get_raw_pipelines()
    sos=mne.filter.create_filter(None,256,1.,24.,method='iir',verbose=False)
    assert sos['sos'].shape==(4,6)and sos['padlen']==522
    return step,sos['sos'],sos['padlen']


def scipy_only(x):
    _,sos,pad=system()
    b=min(len(x)-1,pad)
    a=np.concatenate([2*x[[0]]-x[b:0:-1],x,2*x[[-1]]-x[-2:-b-2:-1]])
    offline=sosfiltfilt(sos,a,axis=0,padlen=0)[b:-b]
    forward=sosfilt(sos,x,axis=0)
    return x,offline,forward


def official(x):
    import mne
    step,_,_=system()
    def record():
        info=mne.create_info(CH,256,'eeg')
        return mne.io.RawArray(x.T.copy(),info,verbose=False)
    # No resampling, epoch, or whole pipeline attribution. Only the official raw step.
    return (x,step.transform(record()).get_data().T,
          record().filter(l_freq=1,h_freq=24,method='iir',phase='forward',picks='data',verbose=False).get_data().T)


def packet(x,onsets):
    q=eeg_view(x,dict(tick=onsets,rate=256))
    assert q['supported'].all()
    return features(q['x'])[0]


def trainbanks(training):
    r=[[]for _ in FILTERS];s=[[]for _ in FILTERS]
    for v in training:
        a=raw(v)
        assert a['phase']=='copy'
        idx=a['trial'];t=a['t'];run=a['run']
        assert np.array_equal(np.unique(idx),np.arange(10))
        stop=t[np.r_[np.diff(idx)>0,True]]+32;keep=t+154<=stop[idx]
        x=a['x'].astype(float)
        for l,(wave,ref)in enumerate(zip(official(x),scipy_only(x))):
            np.testing.assert_allclose(wave,ref,rtol=1.e-13,atol=1.e-11)
            item=dict(x=packet(wave,t),role=a['y'].astype(int),keep=keep)
            s[l].append(item)
            if run<=3:r[l].append(item)
    assert len(r[0])==3 and len(s[0])==6
    return [[train(items)for items in bank]for bank in [r,s]]


def continuation(x,cut):
    if cut<=1 or cut>=len(x):raise ValueError('Interior cutoff required')
    # Bounded continuation with the standard odd reflection at the join,
    # reusing earlier indices in a triangular sequence for the long tail.
    j=np.arange(1,len(x)-cut+1)%(2*cut-2)
    before=abs(j-(cut-1))
    z=np.concatenate([x[:cut],2*x[[cut-1]]-x[before]])
    assert len(z)==len(x)
    np.testing.assert_array_equal(x[:cut],z[:cut])
    return z


def compare_file(v,file,models,free,eligible):
    a=raw(v)
    x=a['x'].astype(float);t=a['t'];m=a['mask'].astype(float);idx=a['trial']
    assert free==(a['phase']=='free')
    condition=a['condition'];bank=official(x)
    for z,u in zip(bank,scipy_only(x)):np.testing.assert_allclose(z,u,rtol=1.e-13,atol=1.e-11)
    result=[];keep=[]
    if free:
        with np.load(FROZEN/f'{file:02}.npz')as z:
            js=z['indices'].tolist();reference=z['evidence'];pos=z['position']
        trials=eligible[eligible.file==file].trial.tolist()
    else:
        assert a['run']>3
        trials=list(range(10));assert len(t)>0
    for j in trials:
        indices=np.flatnonzero(idx==j)
        ticks=t[indices]
        assert (np.diff(ticks)==32).all()and len(ticks)>=7
        end=int(ticks[-1]+32)
        if free:assert pos[js.index(j)][0]==end
        def case(how):
            if how=='final':return (end,int((ticks+154<=end).sum()))
            q=3 if how=='early'else 18
            return int(ticks[q-1]+154),q
        for b,horizon in enumerate(['early','final'if free else 'eighteen']):
            cut,n=case(horizon)
            tt=ticks[:n]
            assert len(tt)==n and tt[-1]+154<=cut<=end<len(x)
            assert n==len(ticks)or ticks[n]+154>cut
            rows=indices[:n];matrix=m[rows]
            # Independent waveform calls. Prefix and alternative never receive actual later values.
            prefix=x[:cut].copy();twin=continuation(x,cut)
            cutoff=official(prefix)
            alternate=scipy_only(twin)
            if j==trials[0]:
                for z,u in zip(alternate,official(twin)):np.testing.assert_allclose(z,u,rtol=1.e-13,atol=1.e-11)
                for z,u in zip(cutoff,scipy_only(prefix)):np.testing.assert_allclose(z,u,rtol=1.e-13,atol=1.e-11)
            for l,(full,short,other)in enumerate(zip(bank,cutoff,alternate)):
                if l!=1:
                    np.testing.assert_array_equal(full[:cut],short)
                    np.testing.assert_array_equal(full[:cut],other[:cut])
                margins=np.stack([margin(models[l],packet(wave,tt))for wave in (full,short,other)])
                if l!=1:np.testing.assert_array_equal(margins,np.tile(margins[0],(3,1)))
                evidence=margins@matrix
                pred=split_max(evidence)
                if free and l==0:
                    prior=reference[js.index(j),b]
                    np.testing.assert_allclose(evidence[0],prior,rtol=1.e-10,atol=1.e-9)
                    np.testing.assert_array_equal(split_max(prior),pred[0])
                result.append(dict(person=a['person'],task='free'if free else 'copy',source_id=file,
                     condition=condition,trial=j,budget=horizon,responses=n,deadline=cut-int(ticks[0]),
                     full_length=len(x),suffix=len(x)-cut,method=FILTERS[l],
                     changed_cut=int(not np.array_equal(pred[0],pred[1])),
                     changed_suffix=int(not np.array_equal(pred[0],pred[2])),
                     changed_boundary=int(not np.array_equal(pred[1],pred[2])),
                     tv_cut=abs(pred[0]-pred[1]).sum()/2,tv_suffix=abs(pred[0]-pred[2]).sum()/2,
                     max_margin_cut=abs(margins[0]-margins[1]).max(),
                     max_margin_suffix=abs(margins[0]-margins[2]).max()))
                keep.append(pred)
    return result,keep


def run(i):
    with threadpool_limits(limits=1):
        quality=pd.read_csv(QUALITY/'audit.csv',usecols=['file','trial','valid'])
        training,external=records(i)
        first,second=trainbanks(training)
        cases=[]
        for j,v in enumerate(training):
            if '_run-'in v['file']and int(v['file'].split('_run-')[-1][0])>3:
                cases.append(compare_file(v,j,first,False,None))
        assert len(cases)==3
        for k,v in external:
            u=quality[quality.valid==1]
            cases.append(compare_file(v,k,second,True,u))
        rr=pd.DataFrame([q for r,p in cases for q in r])
        pred=np.stack([w for r,p in cases for w in p])
        assert pred.shape==(len(rr),3,36)
        f=OUT/(f'{i:02}.npz')
        save(f,prob=pred,**{k:rr[k].to_numpy(dtype=str if rr[k].dtype.kind=='O'else None)for k in rr})
        return len(rr)


def main():
    verify_inputs();system()
    meta=[]
    import mne,moabb
    from moabb.datasets import preprocessing
    from moabb.paradigms import p300
    for k in [mne.filter,preprocessing,p300]:
        f=Path(k.__file__)
        meta.append(dict(module=k.__name__,version=version(k.__name__.split('.')[0]),
                         sha256=sha256(f.read_bytes()).hexdigest()))
    tab(790,'software',meta)
    with ProcessPoolExecutor(3)as pool:
        sizes=list(pool.map(run,range(1,12)))
    assert sum(sizes)==(330+1656)*2*3
    tab(790,'seal',[sealed()])
    print('sealed 3 inputs for each condition',sum(sizes),flush=True)


if __name__=='__main__':main()
