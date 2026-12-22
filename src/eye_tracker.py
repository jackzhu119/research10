"""S218. Audit the Cedrus edges before using device timestamps. No shift is fitted to hand data."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys,warnings
from concurrent.futures import ProcessPoolExecutor
from external_sources import checked
from external_signals import write
from eye_clocks import USER_EXCEPTIONS
from multisite_source import ROOT,sha

FIELDS=['RecordingTimestamp','GazePointIndex','EventMarkerValue','GazePointX (ADCSpx)','GazePointY (ADCSpx)',
    'ValidityLeft','ValidityRight','PupilLeft','PupilRight']
WINDOWS=['pre','active','post','last','second']
DATA=['x','y','both_x','left_pupil','right_pupil','coverage']

def assess(a,z,warn):
    t=a.RecordingTimestamp.to_numpy()
    if not np.isfinite(t).all() or not (np.diff(t)>=0).all():raise ValueError('device time')
    anchor=z['anchor'];lag=anchor-z['fix']
    marker=a.EventMarkerValue.to_numpy()
    rises=t[1:][(marker[1:]==1)&(marker[:-1]==0)]
    valid=np.isfinite(anchor);full=bool(valid.all() and len(anchor)==40)
    exact=np.isin(anchor,rises)
    order=bool(np.all(np.diff(anchor[valid])>0))
    if valid.any():
        span=float(np.ptp(lag[valid]))
        ok=((lag+500>=np.nanmax(lag))&(lag+2500<=np.nanmin(lag)+z['duration']))
    else:span=np.nan;ok=np.zeros(len(anchor),bool)
    primary=bool(full and order and exact.all() and ok.all() and not warn and z['recorded']==z['nrow'])
    return dict(samples=len(t),markers=len(rises),valid=int(valid.sum()),full=full,rising=int(exact.sum()),
        ordered=order,distinct=len(np.unique(anchor[valid])),span=span,containment=int(ok.sum()),
        padded=z['recorded']!=z['nrow'],warning=warn,strict=primary,
        max_gap=float(np.max(np.diff(t))),time_ties=int((np.diff(t)==0).sum()))

def summarize(a,start,stop):
    t=a.RecordingTimestamp.to_numpy()
    x=a[FIELDS[3]].to_numpy(float)
    b=(a.ValidityLeft==0)&(a.ValidityRight==0)
    raw=np.column_stack([x,a[FIELDS[4]],np.where(b,x,np.nan),a.PupilLeft,a.PupilRight])
    arr=np.full((len(start),len(DATA)),np.nan)
    assert start.shape==stop.shape
    edges=np.searchsorted(t,np.stack([start,stop])).T
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice')
        for j,(i,k) in enumerate(edges):
            if k>i and np.isfinite(start[j]):
                arr[j,:5]=np.nanmedian(raw[i:k],axis=0)
                arr[j,5]=np.isfinite(raw[i:k,0]).mean()
    return arr

def extract(a,z):
    base=z['anchor']-z['fix']
    cue=z['cue']+base;off=z['off']+base
    sections=[(cue-1000,cue),(cue+500,cue+2500),(off,off+1000),(off-1000,off),(off+1000,off+2000)]
    val=np.stack([summarize(a,x,y) for x,y in sections],axis=1)
    out=dict(windows=np.array(WINDOWS),channels=np.array(DATA),value=val)
    for name,t,n in [('onset',cue,50),('offset',off,30)]:
        x=(t[:,None]+100*np.arange(-10,n-10)).ravel()
        out[name]=summarize(a,x,x+100).reshape(len(cue),n,len(DATA))
    return out

def one(job):
    root,where,dst,r=job
    p=where/r['dataset']/r['file'];checked(p,r)
    _,task,person=r['dataset'].split('-')
    i=int(person);d=int(p.parent.name[-2:]);stem=f'{task}-{i:02}-{d}'
    with np.load(root/'s216'/(stem+'.npz')) as q:z=dict(q)
    a=pd.read_csv(p,usecols=lambda x:x in FIELDS,low_memory=False)
    missing=set(FIELDS)-set(a.columns)
    if missing-{'EventMarkerValue'}:raise ValueError((stem,missing))
    for k in missing:a[k]=np.nan
    a=a.dropna(subset=['GazePointIndex']).reset_index(drop=True)
    a=a[FIELDS].apply(pd.to_numeric,errors='raise')
    info=assess(a,z,(task,i,d) in USER_EXCEPTIONS)
    v=extract(a,z)
    complete=np.isfinite(v['value'][:,1,0]-v['value'][:,0,0])
    w=write(dst,stem,v)
    return dict(task=task,person=i,day=d,n=len(z['cue']),**info,paired=int(complete.sum()),**w)
def run(root,where,dst,lo,hi,n=3):
    table=pd.read_csv(ROOT/'catalog/source_Eye216.csv')
    keys=[f'Tobii-{st}-{i:02}' for i in range(lo,hi+1) for st in ['ME','MI']]
    b=table[table.dataset.isin(keys)]
    assert set(keys)==set(b.dataset)
    dst.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(n) as pool:out=pd.DataFrame(pool.map(one,[(root,where,dst,r) for r in b.to_dict('records')]))
    out.to_csv(dst/f'check-{lo:02}-{hi:02}.csv',index=False)
    print(lo,hi,len(out),out.n.sum(),out.strict.sum(),out.paired.sum(),out.bytes.sum(),flush=True)
def finish(root,dest):
    folder=root/'s218'
    t=pd.concat([pd.read_csv(p) for p in sorted(folder.glob('check-*.csv'))],ignore_index=True)
    assert len(t)==t.file.nunique()==126
    assert t.n.sum()==5039
    for a in t.itertuples():
        f=folder/a.file;assert sha(f)==a.sha256 and f.stat().st_size==a.bytes
        with np.load(f) as v:
            np.testing.assert_array_equal(v['channels'],DATA);np.testing.assert_array_equal(v['windows'],WINDOWS)
            assert v['value'].shape==(a.n,5,6) and not np.isinf(v['value']).any()
            assert v['onset'].shape==(a.n,50,6) and v['offset'].shape==(a.n,30,6)
    t.to_csv(folder/'receipts.csv',index=False)
    dest.mkdir(exist_ok=True,parents=True)
    b=pd.concat([x.assign(subset=k) for k,x in [('all',t),('full',t[t.full&~t.padded]),('strict',t[t.strict])]])
    q=b.groupby(['task','subset']).agg(people=('person','nunique'),runs=('file','size'),complete=('full','sum'),trials=('n','sum'),
        anchors=('valid','sum'),rising=('rising','sum'),contained=('containment','sum'),paired=('paired','sum'),
        max_gap_ms=('max_gap','max'),median_lag_span_ms=('span','median'),max_lag_span_ms=('span','max'))
    q.to_csv(dest/'synchrony.csv');print(q.to_string())
    print('edge discrepancies',len(t[t.valid!=t.rising]))
if __name__=='__main__':
    if sys.argv[1]=='finish':finish(*map(Path,sys.argv[2:4]))
    else:run(*map(Path,sys.argv[1:4]),*map(int,sys.argv[4:]))
