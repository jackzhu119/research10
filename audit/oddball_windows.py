"""S288b. Import EEGLAB as data, never run toolbox or release scripts."""
from pathlib import Path
import re,sys,json
import numpy as np
import scipy.io
import pandas as pd
from oddball_design import marks,view,CORE,VIS,ROOT
from oddball_inputs import part
from replay_inputs import verify,pin
from single_display import SITES,segment
from replay_raw import dirname

def load(f):
    fields=['event','chanlocs','data','nbchan','pnts','srate','trials','ref']
    w=scipy.io.loadmat(f,variable_names=fields+['EEG'],simplify_cells=True)
    obj=w.get('EEG',w)
    if not isinstance(obj,dict) or any(k not in obj for k in fields if k!='ref'):raise ValueError('EEGLAB fields')
    return obj
def integer(v):
    try:
        x=float(str(v).strip())
        if int(x)==x:return int(x)
    except (ValueError,TypeError):pass
    return -1

def locations(obj,d,k):
    t=[];y=[]
    for ev in obj['event']:
        n=integer(ev['type'])
        if 1<=n//10<=5 and 1<=n%10<=5:
            t.append(float(ev['latency']));y.append(n)
    q,v=marks(d,k)
    np.testing.assert_array_equal(y,v)
    latency=np.array(t)
    sample=q['sample'].astype(float).to_numpy()
    delta=latency-sample
    # EEGLAB events are one-based. BIDS conversions can use one-based
    # samples or subtract one before export. Reconcile without amplitude.
    err=np.array([np.max(np.abs(delta-j))for j in [0,1]])
    offset=int(err.argmin())
    if err.min()>.50001:raise ValueError(('event relinking needed',k,len(v),delta.min(),delta.max()))
    ticks=np.rint(latency-1.).astype(int)
    assert np.all(np.diff(ticks)>0)
    rate=float(obj['srate'])
    onset=q.onset.to_numpy(float)
    return ticks,v%10-1,dict(index_offset=offset,sample_residual=err.min(),
       onset_residual=np.abs(onset*rate-ticks).max(),latency_rounding=np.max(abs(latency-1-ticks)))

def ocular(names,k):
    if k==CORE:chosen=['HEOG_RIGHT','HEOG_LEFT','VEOG_LOWER']
    else:chosen=['HEOG R','HEOG L','VEOG L']
    return [names.index(c)for c in chosen]
def bins(X,ticks,rate,post=True):
    # Express edges as integer milliseconds. Ceiling implements half-open
    # sampling when the bins are not integral multiples of the sample time.
    start,base=(50,-100)if post else(-850,-1000)
    intervals=[(base,base+100)]+[(start+100*j,start+100*(j+1))for j in range(7)]
    cells=[];valid=np.ones(len(ticks),bool)
    for a,b in intervals:
        ix=np.arange(int(np.ceil(a*rate/1000)),int(np.ceil(b*rate/1000)))
        idx=ticks[:,None]+ix
        good=(idx[:,0]>=0)&(idx[:,-1]<len(X))
        m=np.zeros((len(idx),X.shape[1]),float)
        m[good]=X[idx[good]].mean(1,dtype=float)
        valid&=good
        cells.append(m)
    u=np.stack(cells[1:],1)-cells[0][:,None,:]
    u[~valid]=np.nan
    if not np.isfinite(u[valid]).all():raise ValueError('nonfinite recorded value')
    return u.astype('f4'),valid

def one(base,k,f,table,manifest):
    x=load(f)
    rate=int(x['srate']);n=int(x['pnts']);p=int(x['nbchan'])
    assert x['trials']==1 and x['srate']==rate and rate==(1024 if k==CORE else 500)
    raw=x['data'];other=''
    if isinstance(raw,str):
        side=f.with_suffix('.fdt')
        assert k==CORE and Path(raw).name==side.name and side.stat().st_size==4*n*p
        other=manifest[side.name]
        y=np.memmap(side,mode='r',dtype='<f4',shape=(n,p))
    else:
        assert isinstance(raw,np.ndarray)and raw.shape==(p,n)
        y=raw.T
    names=[a['labels'].upper().strip()for a in x['chanlocs']]
    assert p==len(names)==len(set(names))
    meta=base/'s288meta'/k/f.parent.parent.name/'eeg'
    md=meta/f.name.replace('_eeg.set','_channels.tsv')
    tab=pd.read_csv(md,sep='\t',keep_default_na=False)
    ref=tab.name.str.upper().str.strip().tolist()
    assert names==ref,(names,ref)
    ticks,v,clock=locations(x,table,k)
    group,regular,tie=segment(k,v,ticks)
    ix=group.ravel()
    assert len(group)>=2 and tie
    locations0=[names.index(ch)for ch in SITES]+ocular(names,k)
    vals=y[:,locations0]
    z,ok=bins(vals,ticks[ix],rate)
    pre,early=bins(vals,ticks[ix],rate,False)
    if not (ok&early).all():raise ValueError(('explicit incomplete windows',ok.sum(),early.sum(),len(ix)))
    saved=dict(post=z,pre=pre,letters=v[group],rows=group,stim_time=ticks[ix],sites=np.array([names[j]for j in locations0]),
           set_hash=manifest[f.name],other_hash=other,channel_hash=pin(md.read_bytes()))
    report=dict(dataset=k,person=f.parent.parent.name,n=n,rate=rate,leads=p,epochs=len(ix),nominal=regular,
               episodes=len(group),available=len(ticks),complete_post=ok.sum(),complete_pre=early.sum(),worst_pre=ticks[ix].min(),
               smallest_tail=n-ticks[ix].max(),digest=manifest[f.name],raw_digest=other,max_amplitude=np.max(np.abs(z)),
               scale_fields='|'.join(sorted(set(tab.units)))if 'units'in tab else '',**clock)
    return saved,report

def extract(base,k,num):
    d=base/dirname(k,num)
    out=base/'s288features'/dirname(k,num);out.mkdir(parents=True,exist_ok=True)
    master={p.split('/')[0]:(scope,q)for scope,p,q in view(base,k)}
    manifest={Path(u['file']).name:verify(d/k/u['file'],u)for u in part(base,k,num)}
    files=sorted((d/k).rglob('*.set'))
    assert len(files)==sum(f.endswith('.set')for f in manifest)
    summary=[]
    for f in files:
        tag=f.parent.parent.name
        scope,q=master[tag]
        z,r=one(base,k,f,q,manifest)
        dest=out/(tag+'.npz')
        np.savez_compressed(dest,**z)
        with np.load(dest,allow_pickle=False)as stored:
            for key,y in z.items():np.testing.assert_array_equal(stored[key],y)
        summary.append(dict(**r,scope=scope,feature_hash=pin(dest.read_bytes())))
    v=pd.DataFrame(summary);v.to_csv(out/'shape.csv',index=False)
    print(k,num,len(v),v.epochs.sum(),v.index_offset.value_counts().to_dict(),float(v.sample_residual.max()),flush=True)
def summary(base):
    src=base/'s288features';records=[]
    for k,n in [(CORE,2),(VIS,9)]:
        d=pd.concat([pd.read_csv(src/dirname(k,j)/'shape.csv')for j in range(1,n+1)],ignore_index=True)
        assert d.person.nunique()==len(d)==(40 if k==CORE else 286)
        assert d.digest.nunique()==d.feature_hash.nunique()==len(d)
        records.append(d)
    d=pd.concat(records)
    assert d.digest.nunique()==d.feature_hash.nunique()==len(d)
    a=d.groupby(['dataset','nominal','rate','index_offset']).agg(
        files=('person','size'),samples=('n','sum'),marked=('available','sum'),usable=('epochs','sum'),
        complete_post=('complete_post','sum'),complete_pre=('complete_pre','sum'),min_early=('worst_pre','min'),
        min_tail=('smallest_tail','min'),error=('sample_residual','max'),onset_error=('onset_residual','max'),
        max_abs=('max_amplitude','max'),rounding=('latency_rounding','max'))
    a.to_csv(ROOT/'results/S288/windows.csv')
    print(a.to_string())
if __name__=='__main__':
    if sys.argv[2]=='summary':summary(Path(sys.argv[1]))
    else:extract(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
