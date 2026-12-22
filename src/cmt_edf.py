"""Verify original EDF+ timing and samples before alignment to the hardware log."""
from pathlib import Path
import sys,re
from dataclasses import dataclass
import numpy as np,pandas as pd
import pyedflib
from cmt_schedule import ROOT

def prefix_lcs(a,b):
    d=np.zeros((len(a)+1,len(b)+1),np.int32)
    for j,z in enumerate(a):
        d[j+1,1:]=np.maximum.accumulate(np.maximum(d[j,1:],d[j,:-1]+(z==b)))
    return d
def mandatory(a,b):
    """Only report relations true of every longest monotone alignment."""
    a=np.asarray(a);b=np.asarray(b)
    if np.array_equal(a,b):return np.arange(len(a)),len(a)
    f=prefix_lcs(a,b);g=prefix_lcs(a[::-1],b[::-1])[::-1,::-1]
    length=f[-1,-1]
    skippable=(f[:-1]+g[1:]).max(1)==length
    possible=(f[:-1,:-1]+g[1:,1:]+1==length)&(a[:,None]==b[None,:])
    i,j=np.where((~skippable&(possible.sum(1)==1))[:,None]&possible)
    match=np.full(len(a),-1);match[i]=j
    assert (np.diff(j)>0).all()
    return match,length

def tal(rows):
    # First TAL of every data record is its start time, not an event.
    found=[];onsets=[]
    for r in rows:
        raw=r.tobytes().rstrip(b'\0').split(b'\0')
        t,empty=raw[0].split(b'\x14',1)
        if not empty.startswith(b'\x14'):raise ValueError('Unexpected initial annotation')
        onsets.append(float(t))
        for v in raw:
            if not v:continue
            t,*values=v.split(b'\x14')
            when=float(t.split(b'\x15')[0])
            for label in values:
                if label:found.append((when,label.decode()))
    if not np.allclose(np.diff(onsets),.25,atol=1.e-7,rtol=0):raise ValueError('Discontinuity')
    return [(t-onsets[0],v)for t,v in found]

@dataclass
class Recording:
    raw:np.ndarray
    names:list
    scale:np.ndarray
    offset:np.ndarray
    events:np.ndarray
    other:np.ndarray
    checks:dict
    @property
    def n(self):
        return len(self.raw)*250
    def samples(self,idx):
        if idx.min()<0 or idx.max()>=self.n:raise IndexError
        q=self.raw[idx//250,:,idx%250]
        return q
    def physical(self,v):
        return v*self.scale+self.offset
def open_recording(f):
    with open(f,'rb')as inp:
        head=inp.read(256)
        n=int(head[236:244]);h=int(head[184:192]);channels=int(head[252:])
        assert head[192:197]==b'EDF+C' and float(head[244:252])==.25 and channels==67 and h==17408
        def get(k,kind):
            return np.array([kind(inp.read(k).strip().decode('ascii')) for j in range(channels)])
        name=get(16,str);get(80,str);units=get(8,str)
        a=get(8,float);b=get(8,float);lo=get(8,float);hi=get(8,float)
        get(80,str);samples=get(8,int);get(32,str)
        assert inp.tell()==h and name[-1]=='EDF Annotations' and np.all(units[:-1]=='uV')
        assert (samples[:-1]==250).all() and samples[-1]==1000
        assert np.all(hi>lo) and np.all(b>a) and np.all(hi<=32767) and np.all(lo>=-32768)
        scale=(b-a)/(hi-lo);offset=a-scale*lo
    raw=np.memmap(f,dtype='<i2',mode='r',offset=h,shape=(n,samples.sum()))
    assert f.stat().st_size==h+n*int(samples.sum())*2
    tags=tal(raw[:,-1000:])
    sig=raw[:,:-1000].reshape(n,66,250)
    notes=[]
    for tk,label in tags:
        match=re.fullmatch(r'8Bit\s+(\d+)',label)
        notes.append((tk,int(match[1])if match else -1))
    t=np.array([u for u,m in notes],float);codes=np.array([m for u,m in notes])
    ev=np.isin(codes,[*range(11,17),*range(21,27)])
    assert np.all(np.diff(t[ev])>0)
    u=np.rint(t*1000).astype('int64')
    assert np.allclose(u[ev],t[ev]*1000,atol=1e-6,rtol=0)
    rec=Recording(sig,list(name[:-1]),scale[:-1],offset[:-1],np.stack([u[ev],codes[ev]],1),u[~ev],{})
    anchors=np.unique(np.linspace(0,rec.n-257,5).astype(int))
    with pyedflib.EdfReader(str(f))as r:
        ts,_,desc=r.readAnnotations()
        assert r.getSignalLabels()==rec.names and (r.getSampleFrequencies()==1000).all()
        assert (r.getNSamples()==rec.n).all() and len(ts)==len(tags)
        np.testing.assert_allclose(ts,t,atol=1e-6,rtol=0)
        assert np.array_equal(desc,np.array([label for t,label in tags]))
        err=0;outside=0
        for start in anchors:
            data=rec.samples(start+np.arange(257))
            outside+=np.sum((data<lo[:-1])|(data>hi[:-1]))
            for j in range(66):
                py=r.readSignal(j,int(start),257)
                err=max(err,np.max(np.abs(data[:,j]*rec.scale[j]+rec.offset[j]-py)))
        if err>1.e-6:raise ValueError('calibration mismatch')
    rec.checks=dict(records=n,samples=rec.n,annotations=len(ts),task=ev.sum(),unknown=(codes==-1).sum(),
        extra_8bit=((~ev)&(codes!=-1)).sum(),crosscheck_values=len(anchors)*257*66,max_error_uv=err,outside_nominal=outside,EEG_0_10=((lo[:64]==0)&(hi[:64]==10)).sum(),
        min_scale=scale[:64].min(),max_scale=scale[:64].max())
    return rec

def align(subject,records):
    segments=np.concatenate([np.column_stack([np.full(len(r.events),i,dtype=int),r.events])for i,r in enumerate(records)])
    cmd=subject[['TargetTrigCode','GoTrigCode']].values.ravel()
    best,n=mandatory(cmd,segments[:,2])
    sel=best.reshape(-1,2);good=(sel>=0).all(1)
    base=np.vstack([segments,[-1,-1,-1]])[sel]
    seg,t,code=np.moveaxis(base,2,0)
    within=good&(seg[:,0]==seg[:,1])&(t[:,0]<t[:,1])
    support=within.copy();misc=np.zeros(len(subject),bool)
    fringe=misc.copy()
    for j,r in enumerate(records):
        mask=((seg[:,1]==j)&within)
        a=t[mask,1]
        support[mask]=(a>=3108)&(a+2508<r.n)
        fringe[mask]=(a<4100)|(a+3100>=r.n)
        # Other annotations in feature-support intervals.
        ix=np.searchsorted(np.sort(r.other),np.stack([a-3108,a+2509]))
        misc[mask]=ix[0]!=ix[1]
    hw=subject.GoTrigHW.to_numpy()*1000
    dt=np.where(within,t[:,1]-t[:,0]-subject.preview.values*1e3,np.nan)
    lag=np.r_[np.nan,np.diff(t[:,1]-hw)]
    ok=within&np.r_[False,within[:-1]]&(subject.trial.values>1)&(seg[:,1]==np.roll(seg[:,1],1))
    lag[~ok]=np.nan
    df=subject[['person','block','trial','primary','y','s','z','success']].copy().reset_index(drop=True)
    df=df.assign(segment=seg[:,1],target=t[:,0],go=t[:,1],preview_error_ms=dt,gap_error_ms=lag,
        within=within,coverage=support,fringe=fringe,other_annotation=misc,
        observed_both=good,consecutive=good&(sel[:,1]==sel[:,0]+1))
    checks=dict(n_behavior=len(cmd),n_edf=len(segments),lcs=n,mandatory=(best>=0).sum(),
                within=within.sum(),usable=support.sum(),fringe=fringe.sum(),other=misc.sum())
    return df,checks

def process(base,pid,features=False):
    d=base/'s254';d.mkdir(exist_ok=True)
    folder=base/f'ms/CMT-{pid:02}'
    files=sorted(folder.rglob('*.edf'))
    expected=pd.read_csv(base/f's250/p{pid:02}.suffix')
    assert len(files)==len(expected) and all(expected.identical_remainder)
    assert [str(f.relative_to(folder)) for f in files]==sorted(expected.file)
    x=pd.read_csv(base/'s250/schedule.csv')
    a=x[x.person==pid]
    assert len(a)==378
    records=[open_recording(f)for f in files]
    df,checks=align(a,records)
    pd.DataFrame([dict(person=pid,file=str(f.relative_to(folder)),segment=k,**r.checks)for k,(f,r)in enumerate(zip(files,records))]).to_csv(d/f'{pid:02}.file',index=False)
    pd.DataFrame([dict(person=pid,**checks)]).to_csv(d/f'{pid:02}.audit',index=False)
    df.to_csv(d/f'{pid:02}.aligned',index=False)
    print(pid,checks,'preview max ms',round(df.preview_error_ms.abs().max(),4),'gap',round(df.gap_error_ms.abs().max(),4),flush=True)
    if features:
        from cmt_fir import extract
        extract(base,pid,records,df)
def complete(base):
    d=base/'s254'
    out=ROOT/'results/S254';out.mkdir(exist_ok=True)
    def read(s):return pd.concat([pd.read_csv(p)for p in sorted(d.glob('??.'+s))],ignore_index=True)
    f=read('file');df=read('aligned');v=read('audit')
    assert len(f)==40 and len(df)==12852 and len(v)==34 and df.person.nunique()==34
    checked=pd.concat([pd.read_csv(base/f's250/p{pid:02}.suffix')for pid in range(1,35)],ignore_index=True)
    assert set(checked.file)==set(f.file) and checked.body_sha256.nunique()==40 and checked.identical_remainder.all()
    checked.to_csv(ROOT/'catalog/CMT_body_identity.csv',index=False)
    info=dict(files=len(f),unique_cores=checked.body_sha256.nunique(),byte_count=checked.bytes.sum(),checked=checked.checked_suffix.sum(),
       clock_checks=f.records.sum(),sample_checks=f.crosscheck_values.sum(),max_error=f.max_error_uv.max(),raw_events=f.annotations.sum(),
       unknown=f.unknown.sum(),other_triggers=f.extra_8bit.sum(),nominal_0_10=f.EEG_0_10.sum(),values_outside_nominal=f.outside_nominal.sum(),EEG_scale_min=f.min_scale.min(),EEG_scale_max=f.max_scale.max(),people=len(v),people_full=(v.mandatory==756).sum(),
       same_stream=((v.n_behavior==v.n_edf)&(v.mandatory==v.n_edf)).sum(),
       **v.drop(columns='person').sum().to_dict())
    pd.Series(info).rename('value').to_csv(out/'coverage.csv');print(info)
    a=df[['preview_error_ms','gap_error_ms']].abs().describe(percentiles=[.01,.5,.95,.99,.999]).T
    a.to_csv(out/'clock.csv');print(a.round(6))
    b=df.groupby(['primary','z']).agg(trials=('trial','size'),both=('observed_both','sum'),consecutive=('consecutive','sum'),
                           within=('within','sum'),usable=('coverage','sum'),other=('other_annotation','sum'))
    b.to_csv(out/'alignment.csv')
    df.to_csv(d/'verified.csv',index=False)
if __name__=='__main__':
    base=Path(sys.argv[1])
    if sys.argv[2]=='complete':complete(base)
    else:
        for pid in sys.argv[2].split(','):process(base,int(pid),'features' in sys.argv)
