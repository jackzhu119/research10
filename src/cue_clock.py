"""S167. Compare two presentation chronologies on held-out packet responses.

Training data are reconstructed from private Drive archives, with class labels
excluded from the response calculation. The clock is indirect physiology.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from long_interval import aux_features
from extra_signal import covariances
from wide_source import filtering
from multisite_source import ROOT,sha
from external_signals import write
from longitudinal_clock import check_meta
from stats_common import describe,holm

EDGES=np.array([-2,0,2,10,11,12,13])
TIMES=np.arange(-6,14)

def epochs(x,t,offset,fs=200):
    idx=t[:,None]+np.rint(offset*fs).astype(int)+np.arange(fs)
    if np.min(idx)<0 or np.max(idx)>=x.shape[1]:raise ValueError
    return x[:,idx].transpose(1,0,2)

def response(x,t,reference=True,fs=200,events=EDGES):
    """Dot product of evoked time courses in disjoint, balanced packet halves."""
    if len(t)%4 or not np.isfinite(x).all():raise ValueError
    if reference:x=x-x.mean(0)
    a=filtering(x,fs,(1.,30.))
    rms=np.sqrt((a*a).mean())
    if rms<=0:raise ValueError('No activity')
    a=a/rms
    ix=t[None,:,None]+(events*fs)[:,None,None]
    def take(lo,hi):
        j=ix+np.arange(round(lo*fs),round(hi*fs))
        if j.min()<0 or j.max()>=a.shape[1]:raise ValueError('event support')
        return a[:,j].transpose(1,2,0,3)
    z=take(.08,.40)-take(-.3,-.05).mean(-1,keepdims=True)
    j=np.arange(len(t))//2%2
    means=np.stack([z[:,j==h].mean(1) for h in range(2)],axis=1)
    return means,(means[:,0]*means[:,1]).mean(axis=(1,2))

def crosswalk(q,p,d,m,fs):
    t=np.ceil(m['time']/5).astype(int)-1
    which='arithmetic' if d%2 else 'imagery'
    f,=(q/f'sub-{p}/ses-{d}{which}/eeg').glob('*events.tsv')
    b=pd.read_csv(f,sep='\t')
    typ=['subtraction','rest'] if d%2 else ['left_hand','right_hand']
    code=m['event']['desc'].astype(int)//16-1
    assert len(t)==20 and set(code)=={0,1} and (code[::2]!=code[1::2]).all()
    np.testing.assert_array_equal(t,b['sample'])
    np.testing.assert_allclose(t/fs,b.onset,atol=1.e-9,rtol=0)
    np.testing.assert_array_equal(np.array(typ)[code],b.trial_type)
    return t,code

def one(base,code,p,dest):
    q=base/'new/ShinA-Meta'
    key=f'ShinA-{p:02}'
    r,=[x for x in pd.read_csv(ROOT/'catalog/source_ShinA.csv').itertuples() if x.dataset==key]
    f=base/'restore'/code/key/r.file
    assert sha(f)==r.identity.split(':')[1]
    cnt=loadmat(f,simplify_cells=True)['cnt']
    mrk=loadmat(q/Path(r.file).with_name('mrk.mat'),simplify_cells=True)['mrk']
    ref=base/'new/ShinAInputs';refs=pd.read_csv(ref/'receipts.csv')
    a={};rows=[]
    for d,(u,m) in enumerate(zip(cnt,mrk)):
        fs=int(u['fs']);assert fs==200 and u['x'].shape[1]==32
        task='MA' if d%2 else 'MI';assert u['title']==task
        t,y=crosswalk(q,p,d,m,fs);x=u['x'].T.astype(float)
        prefix=f'd{d}_'
        for signal,c in [('eeg',x[:30]),('aux',x[30:])]:
            means,h=response(c,t,reference=signal=='eeg')
            a[prefix+signal+'_responses']=means
            for e,v in zip(EDGES,h):
                rows.append(dict(person=p,session=d,task=task,signal=signal,time=e,energy=v))
        a[prefix+'cue']=t
        if task!='MI':continue
        a[prefix+'y']=y
        a[prefix+'features']=np.stack([covariances(filtering(filtering(epochs(x[:30],t,e),
                                  fs,(1.,40.)),fs,(8.,30.))) for e in TIMES])
        a[prefix+'aux']=np.stack([aux_features(epochs(x[30:],t,e)) for e in TIMES])
        orig,=refs[(refs.person==p)&(refs.day==d)].itertuples()
        assert sha(ref/orig.file)==orig.sha256
        with np.load(ref/orig.file) as v:
            np.testing.assert_array_equal(y,v['y'])
            np.testing.assert_allclose(a[prefix+'features'][5],v['pre'],atol=1.e-12,rtol=1.e-10)
            np.testing.assert_allclose(a[prefix+'aux'][5],v['aux_pre'],atol=1.e-12,rtol=1.e-10)
    assert len(rows)==84
    saved=write(dest,key,a)
    pd.DataFrame(rows).to_csv(dest/(key+'.csv'),index=False)
    return dict(person=p,**saved)

def acquire(base,code,folder,people):
    folder.mkdir(exist_ok=True,parents=True)
    check_meta(base/'new','ShinA')
    receipts=[one(base,code,p,folder) for p in people]
    pd.DataFrame(receipts).to_csv(folder/(code+'.csv'),index=False)
    print(code,len(receipts),int(sum(t['bytes'] for t in receipts)))

def finish(folder,dest):
    r=pd.concat([pd.read_csv(f) for f in sorted(folder.glob('ShinARaw-*.csv'))])
    assert len(r)==r.person.nunique()==29
    for v in r.itertuples():assert sha(folder/v.file)==v.sha256
    r.to_csv(folder/'receipts.csv',index=False)
    t=pd.concat([pd.read_csv(f) for f in sorted(folder.glob('ShinA-*.csv'))])
    assert len(t)==29*84
    u=t.groupby(['person','task','signal','time']).energy.mean().reset_index()
    dest.mkdir(exist_ok=True,parents=True)
    v=u.groupby(['task','signal','time']).energy.agg(['mean','median','std','size'])
    v.to_csv(dest/'clock.csv')
    print(u.groupby(['task','signal','time']).energy.mean().unstack('time').round(5).to_string())
    return t

def clock_tests(folder):
    t=pd.concat([pd.read_csv(f) for f in sorted(folder.glob('ShinA-*.csv'))])
    for (task,sig),u in t.groupby(['task','signal']):
        d=u.groupby(['person','time']).energy.mean().unstack('time')
        for key,levels in [('combined',([-2,10,11],[2,12,13])),('instruction',([-2],[2])),
                           ('stop',([10],[12])),('offset',([11],[13]))]:
            a,b=levels
            x=d[a].mean(1)-d[b].mean(1)
            yield dict(task=task,signal=sig,endpoint=key,primary=(key=='combined' and sig=='eeg'),**describe(x))

if __name__=='__main__':
    if sys.argv[1]=='finish':finish(*map(Path,sys.argv[2:]))
    else:acquire(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),list(map(int,sys.argv[4:])))
