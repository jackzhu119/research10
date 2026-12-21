"""S158-160. Preserve actual run order and every true sample boundary."""
from pathlib import Path
import sys,re,hashlib
import numpy as np
import pandas as pd
import h5py
from multisite_source import WIDE,ROOT,sha,columns
from wide_source import filtering
from mi_four import covs
from longitudinal_clock import diagnostic,check_meta,publish
from external_signals import write

def all_epochs(x,cue,fs):
    """Frequency design at the actual sample rate, no later support."""
    if x.shape[0]!=14 or not np.isfinite(x).all() or not (np.ptp(x,axis=1)>0).all():raise ValueError
    ix=lambda t:int(np.rint(fs*t))
    start=ix(-1.)
    idx=cue[:,None]+np.arange(start,ix(2.5))
    assert idx.min()>=0 and idx.max()<x.shape[1]
    assert np.min(np.diff(cue))>ix(4.)
    trials=x[:,idx].transpose(1,0,2).astype(float)
    keys=[hashlib.sha256(t.copy(order='C').tobytes()).hexdigest() for t in trials]
    z=filtering(filtering(trials,fs,(1.,40.)),fs,(8.,30.))
    epochs={name:covs(z[:,:,ix(lo)-start:ix(hi)-start]) for name,lo,hi in
            [('task',.5,2.5),('early',1.,2.),('pre',-1.,0.)]}
    return dict(**epochs,digest=np.array(keys),cue=cue,fs=fs)

def net(base,p,folder):
    code=f'NET-{p:02}'
    ref=pd.read_csv(ROOT/'catalog/source_NET.csv').set_index('file')
    rows=pd.read_csv(base/'NetClock/runs.csv');s=rows[rows.person==p]
    assert len(s)==24
    files=[]
    for r in s.itertuples():
        f=base/'NetClock'/r.file
        if sha(f)!=r.sha256:raise ValueError('changed timing')
        with np.load(f) as v:
            k=v['key'].item();h=ref.loc[k];src=base/code/k
            assert h.dataset==code and 'sha256:'+sha(src)==h.identity and src.stat().st_size==h.bytes
            cue=v['cue'];fs=float(v['fs']);names=v['names'].tolist()
            raw=np.memmap(src,dtype='<f4',mode='r',shape=(int(v['length']),len(names)))
            x=raw[:,columns(names,WIDE)].T.astype(float)*.1
            assert np.isfinite(raw).all()
            a=all_epochs(x,cue,fs)
            a.update(y=v['y'],stim=np.zeros(len(cue),int))
            check=write(folder,f'NET-{p:02}-{r.day}-{r.run}',a)
            files.append(dict(person=p,study='NET',day=r.day,run=r.run,n=len(cue),**check))
    pd.DataFrame(files).to_csv(folder/(code+'.csv'),index=False)
    return len(files)

def string(z):return ''.join(map(chr,z[()].ravel()))
def brandl_clocks(h,base,p):
    """Use the time series origin, not a condition-specific crop."""
    z=base/f'Brandl-Meta/sub-{p}/ses-0/eeg'
    records=[];links=[]
    for part in [0,1]:
        m=h[h['mrk_orig'][part,0]];sig=h[h['cnt_orig'][part,0]]
        units=string(sig['yUnit']);assert units=='µV'
        names=[string(h[i]).upper() for i in sig['clab'][()].ravel()]
        assert len(names)==len(set(names))==63 and set(WIDE)<=set(names)
        assert float(sig['fs'][0,0])==1000
        lengths=sig['T'][()].ravel().astype(int)
        assert len(lengths)==(6 if part else 1) and sig['x'].shape==(63,int(lengths.sum()))
        starts=np.r_[0,lengths.cumsum()[:-1]]
        ts=m['time'][()].ravel()
        np.testing.assert_allclose(ts,np.rint(ts),atol=1.e-6,rtol=0)
        positions=ts.round().astype(int)-1
        code=m['event/desc'][()].ravel()
        assert np.isfinite(code).all() and np.all(np.diff(positions)>0)
        assert set(code)<={0,5,11,12,21,22,31,32,41,42,51,52,61,62,101,102}
        code=code.astype(int)
        np.testing.assert_array_equal(positions[code==0],starts)
        stim=np.flatnonzero((code>=11)&(code<=62))
        # Derivative feedback table order is condition-wise, up to a time shift.
        for condition in (range(1,7) if part else [0]):
            group=stim[code[stim]//10==condition] if part else stim
            file,=z.glob(f'*_run-{condition}_events.tsv')
            y=pd.read_csv(file,sep='\t')
            assert len(y)==len(group)
            np.testing.assert_array_equal(y.value,code[group]%10)
            np.testing.assert_array_equal(y.trial_type,np.array(['left_hand','right_hand'])[y.value-1])
            np.testing.assert_allclose(y.onset,y['sample']/1000,rtol=0,atol=1.e-8)
            diff=positions[group]-y['sample'].to_numpy()
            assert np.ptp(diff)==0
            links.append(dict(person=p,condition=condition,n=len(y),shift_samples=diff[0],
                  max_spacing=y.onset.diff().max(),source_table=file.name))
        for j,(start,n) in enumerate(zip(starts,lengths)):
            ix=stim[(positions[stim]>=start)&(positions[stim]<start+n)]
            t=positions[ix]-start;target=code[ix]%10-1;condition=code[ix]//10 if part else np.zeros(len(ix),int)
            # For incomplete logs, unobserved end and feedback codes remain missing.
            end=np.full(len(ix),-1);feedback=np.full(len(ix),-1)
            next_index=np.r_[ix[1:],np.searchsorted(positions,start+n)]
            for a,(i,stop) in enumerate(zip(ix,next_index)):
                tail=code[i+1:stop]
                where=np.flatnonzero(tail==5);resp=np.flatnonzero(np.isin(tail,[101,102]))
                if len(where)==1:end[a]=positions[i+1+where[0]]-positions[i]
                if len(resp)==1:feedback[a]=tail[resp[0]]
            obs=end[end>=0]
            assert obs.min()>2500
            records.append(dict(day=1,part=part,run=j+1 if part else 0,y=target,cue=t,stim=condition,start=start,n=n,
                           names=names,end=end,feedback=feedback))
    return records,links

def brandl(base,p,folder):
    code=f'Brandl-{p:02}'
    # DepositOnce is authoritative. The NEMAR snapshot ends prematurely
    # for pp16, so consume its full university copy only (S160a).
    name=f'pp{p}.mat'
    src=base/'Berlin'/name if p==16 else base/code/'sourcedata'/name
    ref=pd.read_csv(ROOT/'results/S158/Brandl_primary.csv').set_index('file').loc[name]
    assert sha(src)==ref.sha256 and src.stat().st_size==ref.bytes
    assert ref.mirror_check==('exact_prefix' if p==16 else 'identical')
    files=[]
    with h5py.File(src) as h:
        records,links=brandl_clocks(h,base,p)
        for b in records:
            t=b['cue'];end=b['end'];y=b['y'];part=b['part'];r=b['run']
            x=h[h['cnt_orig'][part,0]]['x']
            # Original MATLAB chunks contain all channels. Read each run once.
            z=x[:,b['start']:b['start']+b['n']][columns(b['names'],WIDE)]
            v=all_epochs(z,t,1000.)
            v.update(y=y,stim=b['stim'],end=end,feedback=b['feedback'])
            check=write(folder,f'Brandl-{p:02}-1-{r}',v)
            files.append(dict(person=p,study='Brandl',day=1,run=r,part=part,**check,**diagnostic(t,1000.,y),
                        available=(b['n']-t[-1])/1000.,missing_ends=(end==-1).sum(),
                        missing_feedback=((b['feedback']==-1).sum() if part else 0),
                        minimum_end=end[end>0].min()/1000.,maximum_end=end[end>0].max()/1000.))
    pd.DataFrame(files).to_csv(folder/(code+'.csv'),index=False)
    pd.DataFrame(links).to_csv(folder/f'paired-{p:02}.csv',index=False)
    return len(files)

def finish(base,key,folder,dest):
    check_meta(base,key);t=pd.concat([pd.read_csv(f) for f in sorted(folder.glob(key+'-*.csv'))],ignore_index=True)
    assert len(t)==t.file.nunique()=={'NET':456,'Brandl':112}[key]
    seen=set()
    for r in t.itertuples():
        f=folder/r.file
        assert r.bytes==f.stat().st_size and sha(f)==r.sha256
        with np.load(f) as v:
            assert v['task'].shape==v['pre'].shape==v['early'].shape==(r.n,13,13)
            seen.update(v['digest'])
    print(key,len(seen),int(t.n.sum()),'unique and total')
    if len(seen)!=t.n.sum():
        if key!='NET' or len(seen)!=12988 or t.n.sum()!=14431:raise ValueError('Repeated segments require a source check')
        # S159a retains contaminated source files for the archive, and locks
        # disjoint subjects for inference independently of their performance.
        from net_identity import check
        check(base,base/'NetCheck',dest)
    t.to_csv(folder/'receipts.csv',index=False)
    if key=='Brandl':
        publish(t,dest,'Brandl')
        u=pd.concat([pd.read_csv(f) for f in sorted(folder.glob('paired-*.csv'))])
        assert len(u)==112 and u.n.sum()==t.n.sum()
        d=t.groupby('part').agg(trials=('n','sum'),missing_ends=('missing_ends','sum'),
          missing_feedback=('missing_feedback','sum'),min_end=('minimum_end','min'),max_end=('maximum_end','max'))
        d.to_csv(dest/'Brandl_markers.csv')
        l=u.groupby('condition').agg(rows=('n','sum'),runs=('n','size'),longest_gap=('max_spacing','max'),
             min_translation=('shift_samples','min'),max_translation=('shift_samples','max'))
        l.to_csv(dest/'Brandl_crosswalk.csv')
if __name__=='__main__':
    base=Path(sys.argv[1]);key=sys.argv[2];dest=Path(sys.argv[3])
    if sys.argv[4]=='finish':finish(base,key,dest,Path(sys.argv[5]))
    else:
        reader={'NET':net,'Brandl':brandl}[key]
        print(key,sum(reader(base,p,dest) for p in map(int,sys.argv[4:])),'native runs')
