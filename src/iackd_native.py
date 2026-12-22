"""S226-S229. Read pinned continuous data once, preserve all trials and both clocks."""
import sys,re,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
import h5py
from scipy.fft import dct
from iackd_clock import FS,KEY,ROOT,paths,header,readmat
from iackd_link import mutual
from external_sources import checked

GRIDS=np.arange(-160,600,10).reshape(2,-1)
ROI=['central','front','parietal','direct','temple','occipital']
PHASE=['P','G','A','L','H','R']
EYE=['HEOG','VEOG','F7mF8']
SEG=['baseline','prepare','early','past']
BANDS=['beta','mu','high']
def normalize(v):
    n=v.shape[1]
    assert v.ndim==3 and np.isfinite(v).all()
    y=dct(v-v.mean(axis=-1,keepdims=True),type=2,axis=1,norm='ortho')
    f=np.arange(n)*100/(2*n)
    c=y[:,(f>=3)&(f<=25),:].reshape(len(v),-1)
    length=np.linalg.norm(c,axis=1)
    return c/np.where(length>0,length,1)[:,None]

def interp(y,t,tau):
    # y samples x channels on a per-trial grid
    assert y.shape[0]==len(t) and t[0]<=tau.min() and t[-1]>=tau.max() and (np.diff(t)>0).all()
    i=np.searchsorted(t,tau).clip(1,len(t)-1)
    a=((tau-t[i-1])/(t[i]-t[i-1]))[...,None]
    return a*y[i]+(1-a)*y[i-1]

def raw_interp(x,ticks,grid):
    p=ticks[:,None]+grid[None,:]*FS/1000
    i=np.floor(p).astype(int);a=(p-i)[...,None]
    if i.min()<0 or i.max()+1>=len(x):raise ValueError('Outside continuous EEG')
    return x[i]*(1-a)+x[i+1]*a

def fingerprint(x,mat,ticks):
    with h5py.File(mat,'r') as f:
        o=f['OUT'];n=1 if o['EEG'].dtype.kind!='O' else len(o['EEG'])
        v=np.stack([interp(readmat(f,o,j,'EEG'),readmat(f,o,j,'t_ms').ravel(),GRIDS) for j in range(n)])
    assert v.shape[-1]==x.shape[-1]
    m=[normalize(v[:,i])@normalize(raw_interp(x,ticks,g)).T for i,g in enumerate(GRIDS)]
    return np.stack(m)

def fingerprint_stats(score,assigned):
    n=len(assigned);idx=np.arange(n);assigned=np.asarray(assigned,int)
    u=pd.DataFrame(dict(segment=idx,event=assigned))
    for a,m in enumerate(score):
        assert np.isfinite(m).all() and len(m)==n
        tag='w%d_'%a
        pos=m[idx,assigned]
        top=np.sort(m,axis=1)[:,-2:]
        u[tag+'winner']=mutual(m)
        u[tag+'top']=m.argmax(axis=1)
        u[tag+'max']=top[:,1]
        u[tag+'margin']=top[:,1]-top[:,0]
        u[tag+'corr']=np.where(assigned>=0,pos,np.nan)
        u[tag+'rank']=np.where(assigned>=0,1+(m>pos[:,None]).sum(1),-1)
    return u

def take(x,ticks,n):
    p=ticks[:,None]+np.arange(n)
    valid=(p[:,0]>=0)&(p[:,-1]<len(x))
    z=x[p.clip(0,len(x)-1)].astype(float)
    z[~valid]=np.nan
    return z

def anatomy(x,names):
    def c(n):return x[:,names.index(n)]
    def lap(side):return c('C'+side)-(c('FC'+side)+c('CP'+side))/2
    return np.array([[lap('3'),lap('4')],[c('F7')-c('F3'),c('F8')-c('F4')],
           [c('P3')-c('CP3'),c('P4')-c('CP4')],[c('C3'),c('C4')],[c('T7')-c('C3'),c('T8')-c('C4')],
           [c('O1')-c('P3'),c('O2')-c('P4')]]).transpose(2,0,1)

def powers(z):
    win=np.hanning(FS+1)[:-1]
    a=np.fft.rfft((z-z.mean(axis=1,keepdims=True))*win[None,:,None,None],axis=1)
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.stack([np.log((abs(a[:,lo:hi+1])**2).sum(axis=1)) for lo,hi in [(13,30),(8,12),(35,45)]],axis=1)

def features(x,names,e):
    n=len(x);pre,tick,end,nxt=[e[k].to_numpy(int) for k in ['pre','tick','end','next']]
    before=np.r_[-1,end[:-1]]
    after=np.where(nxt<0,n,nxt)
    # If a prior contact is absent, do not assume its execution ended in time.
    adjacent=np.r_[True,end[:-1]>=0]
    real=(pre>=0)&(pre<tick)&(tick<end)
    eye=(pre>=FS//2)&(pre-FS//2>=before)&adjacent&(tick>=pre+round(.9*FS))
    early=eye&real&(end>=tick+round(.6*FS))
    beta=(pre>=FS)&(pre-FS>=before)&adjacent&real&(tick+FS<=end)&(end+2*FS<=after)
    early2=(pre>=FS)&adjacent&(pre-FS>=before)
    earlier=pre-FS
    b=anatomy(x,names)
    energy=np.stack([powers(take(b,starts,FS))for starts in (earlier,pre,tick,end-FS,end,end+FS)],axis=1)
    def c(name):return x[:,names.index(name)]
    ocular=np.column_stack([c('HEOG'),c('VEOG'),c('F7')-c('F8')])
    rest=take(ocular,pre-FS//2,FS//2).mean(axis=1)
    prep=take(ocular,pre+round(.4*FS),FS//2).mean(axis=1)
    move=take(ocular,tick+round(.1*FS),FS//2).mean(axis=1)
    past=take(ocular,pre-FS,FS//2).mean(axis=1)
    # Keep fixed bins for later falsification studies. A missing epoch is masked.
    traces=[]
    for starts in [pre-FS,end-FS]:
        z=take(x[:,:-1],starts,3*FS)
        trace=z.reshape(len(pre),192,16,-1).mean(2)
        trace[starts<0]=np.nan
        traces.append(trace.astype(np.float32))
    return dict(energy=energy,ocular=np.stack([rest,prep,move,past],axis=1),trace=np.stack(traces,axis=1),
                beta=beta,eye=eye,early=early,earlier=early2,before=before,after=after)

def triggers(x,e):
    # All raw changes, no presumed dictionary of pulse values or scaling.
    positions=np.flatnonzero(np.r_[True,x[1:]!=x[:-1]])
    values=x[positions]
    out=[]
    for key in ('pre','tick','end'):
        for lag in (-1,0,1):
            t=e[key].to_numpy(int);a=t[(t>=0)&(t+lag>=0)&(t+lag<len(x))]+lag
            v=x[a];entries,cnt=np.unique(v,return_counts=True)
            for i,j in zip(entries,cnt):
                mask=(v==i)
                out.append(dict(kind=key,lag=lag,value=i,count=j,edge=np.isin(a[mask],positions).sum()))
    return positions,values,pd.DataFrame(out)

def work(args):
    base,k,e,link,row=args
    a,_,mat,p=paths(base/'phase',*k)
    name='s%02d_%s_%02d'%(k[0],k[1],k[2])
    names,scale,samples=header(a)
    assert p.name==Path(row['file']).name
    sha=checked(p,row)
    raw=np.memmap(p,dtype='<f4',mode='r').reshape(-1,len(names))
    assert np.isfinite(raw).all() and len(raw)==samples
    x=raw*scale
    w=fingerprint(x[:,:-3],mat,e.tick.to_numpy())
    np.testing.assert_array_equal(e.event,np.arange(len(e)))
    np.testing.assert_array_equal(link.segment,np.arange(len(link)))
    assert np.all(link.linked==(link.event>=0))
    y=fingerprint_stats(w,link.event.to_numpy())
    i,v,d=triggers(raw[:,-1],e)
    derived=features(x,names,e)
    folder=base/'s226';dest=folder/(name+'.npz')
    np.savez_compressed(dest,**derived,score=w,trigger_tick=i,trigger_value=v,trigger_scale=scale[-1],
        channels=names,phase=PHASE,roi=ROI,eye_channels=EYE,eye_segments=SEG,bands=BANDS,tick=e.tick.to_numpy())
    def save(t,ext):
        t.assign(**dict(zip(KEY,k))).to_csv(folder/(name+ext+'.csv'),index=False)
    save(y,'_ranks');save(d,'_edges')
    meta=dict(file=dest.name,recording_sha256=sha,samples=len(x),segments=len(y),events=len(e),
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),changes=len(i)-1,unique=len(np.unique(v)),raw_min=v.min(),raw_max=v.max(),
        **{'eligible_'+key:derived[key].sum() for key in ('eye','early','beta')})
    save(pd.DataFrame([meta]),'_meta')
    return [1,len(x),len(y),len(e),dest.stat().st_size]

def run(base,lo,hi,jobs=2):
    sub=base/'s226';sub.mkdir(exist_ok=True)
    src=pd.read_csv(ROOT/'catalog/source_IACKD_phase.csv')
    pins={a['file']:a for a in src.to_dict('records')}
    e=pd.read_csv(base/'s224/events.csv');link=pd.read_csv(base/'s225/links.csv').groupby(KEY)
    tasks=[]
    for k,z in e[e.person.between(lo,hi)].groupby(KEY):
        p=paths(base/'phase',*k)[-1]
        tasks.append((base,k,z,link.get_group(k),pins[str(p.relative_to(p.parents[2]))]))
    with ProcessPoolExecutor(jobs) as pool:
        print('runs ticks segments events feature_bytes',np.sum(list(pool.map(work,tasks)),axis=0))
if __name__=='__main__':run(Path(sys.argv[1]),*map(int,sys.argv[2:]))
