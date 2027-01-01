"""S745. Raw eye stream without EEG plus separate registration diagnostic.
Primary eye path does not consume raw signals, targets, or subject outcomes.
"""
import json
import numpy as np,pandas as pd
from scipy.signal import correlate,sosfiltfilt,butter
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor
from first_order import BASE,ROOT,tab
from typing_packets import digest
from rotation_decomposition import save
import matrix_views as mv
from matrix_sources import SCP,source,ident
import gaze_source as gs
from flash_lda import head,moments,margin
from fit_views import ALPHABET

OUT=BASE/'s745prediction'
IDS=gs.PEOPLE[1:]
GRID=gs.DIR/'sourcedata/bcipy_metadata/symbol_positions.json'
TAGS=['history','eye','previous','eeg','joint','registered']
LAG=20*60


def name(i):return OUT/f'blind-{i:02d}.npz'


def xy(i):
    a=pd.read_csv(gs.raw(i),sep='\t')
    assert np.array_equal(a['timestamp'],np.arange(1,len(a)+1))
    t=a.lsl_timestamp.to_numpy()
    assert np.all(np.diff(t)>0)and len(t)%LAG==0
    g=a[['left_x','left_y','right_x','right_y']].to_numpy().reshape(len(t),2,2)
    valid=np.isfinite(g).all(-1)
    n=valid.sum(-1)
    point=np.where(valid[:,:,None],g,0).sum(1)/np.maximum(n,1)[:,None]
    return t-t[0],n>0,point


def simple(t,ok,point,tick,code,grid):
    # No dependence on EEG values. A complete visible interval is required.
    gaze=np.zeros((len(tick),2));available=np.zeros(len(tick),bool)
    for j,(a,b)in enumerate(tick[:,[0,-1]]):
        if a<t[0]or b>t[-1]:continue
        p,q=np.searchsorted(t,a),np.searchsorted(t,b,side='right')
        v=ok[p:q]
        if v.any():
            gaze[j]=np.median(point[p:q][v],axis=0)
            available[j]=True
    def distance(g,k):
        d=np.sum((g[:,None,:]-grid[code])**2,axis=2)
        return np.where(k[:,None],-d/(2*.11**2),0.)
    u=distance(gaze,available)
    prev=distance(np.roll(gaze,1,axis=0),np.r_[False,available[:-1]])
    return u,prev,available


def order(t,code):
    m,n=code.shape
    gap=np.diff(t,axis=1,prepend=t[:,0,None])
    elapsed=t-t[:,0,None]
    repeat=np.zeros_like(code,dtype=float)
    repeat[1:]=(code[1:,:,None]==code[:-1,None,:]).any(2)
    return np.concatenate([np.eye(len(ALPHABET))[code],
            np.tile(np.eye(n),(m,1,1)),elapsed[:,:,None],gap[:,:,None],repeat[:,:,None]],2)


def profile(t,ok,eeg,a,b):
    # Compute EEG(time + lag) vs dropout(time) on the same central support.
    start=int(np.ceil(a*60));end=int(np.floor(b*60))
    j=np.arange(start,end)
    p=np.searchsorted(t,j/60).clip(1,len(t)-1)
    p-=((j/60-t[p-1])<=(t[p]-j/60))
    eye=(~ok[p]).astype(float)
    # Independently process each half without filter support shared over split.
    raw=eeg[start*5:end*5]
    assert len(raw)==5*len(eye)
    f=butter(2,[1,8],fs=300,btype='bandpass',output='sos')
    v=np.abs(sosfiltfilt(f,raw)[::5])
    y=eye[LAG:-LAG]
    z=y-y.mean();n=len(y)
    if n<1 or not np.any(z):return np.zeros(2*LAG+1)
    u=correlate(v,z,mode='valid',method='fft')
    def roll(x):
        c=np.r_[0.,x.cumsum()]
        return c[n:]-c[:-n]
    d=np.sqrt(np.maximum(roll(v**2)-roll(v)**2/n,0)*np.dot(z,z))
    r=np.divide(u,d,out=np.zeros_like(d),where=d>0)
    assert len(r)==2*LAG+1
    for k in [0,LAG,2*LAG,int(r.argmax())]:
        if d[k]:
            np.testing.assert_allclose(r[k],np.corrcoef(v[k:k+n],y)[0,1],rtol=1.e-9,atol=1.e-11)
    return r


def registration(i,t,ok,half):
    row=next(r for r in source(SCP)if ident(r)[0]==i and r['file'].endswith('.eeg'))
    p=mv.physical(row)
    from fit_views import parse
    channels,rate,marks=parse(p.with_suffix('.vhdr'))
    assert np.isclose(rate,300)and len(channels)==19
    raw=np.memmap(p,dtype='<f4',mode='r').reshape(-1,len(channels))
    u=raw[:,[channels.index(k)for k in ['Fp1','Fp2','Pz']]].astype(float)
    np.testing.assert_array_equal(u[:,2],mv.load('wave',mv.name(mv.CB,i,1,'cal'))['pz'])
    v=u[:,:2].mean(1)-u[:,2]
    train=profile(t,ok,v,0,half)
    j=int(train.argmax())if np.ptp(train)else LAG
    test=profile(t,ok,v,half,min(t[-1],len(v)/300))
    return (j-LAG)/60.,train[j],test[j],rankdata(test)[j]/len(test),len(v)/300-t[-1]


def one(i):
    f=mv.name(mv.CB,i,1,'cal')
    t=mv.load('onset',f)['t'].reshape(100,10)
    assert t[50,0]-60>t[49,-1]+180
    tick=t/300.
    code=mv.load('display',f)['code'].reshape(100,10)
    assert np.all((code>=0)&(code<len(ALPHABET)))
    pos=json.loads(GRID.read_text())
    assert set(pos)==set(ALPHABET)
    grid=np.array([pos[a]for a in ALPHABET])
    et,ok,gaze=xy(i)
    eye,prior,cov=simple(et,ok,gaze,tick,code,grid)
    hist=order(tick,code)
    # Whitelist calibration labels, never use the second 50 in training.
    y=mv.load('role',f)['y'][:500].astype(int)
    def fit(x):
        u=x.reshape(1000,-1)
        return margin(head(moments(u[:500],y)),u[500:]).reshape(50,10)
    h=fit(hist)
    eeg=fit(mv.load('wave',f)['x'])
    half=(tick[49,-1]+tick[50,0])/2
    d,r0,r1,q,dur=registration(i,et,ok,half)
    alt,_,used=simple(et+d,ok,gaze,tick,code,grid)
    scores=np.stack([h,eye[50:],prior[50:],eeg,eeg+eye[50:],alt[50:]])
    assert np.isfinite(scores).all()and scores.shape==(6,50,10)
    save(name(i),scores=scores,names=TAGS,eye=cov[50:],prior=cov[49:99],
         alt=used[50:],timing=[d,r0,r1,q,dur],gap=t[50,0]-t[49,-1]-240)
    return i


def seal():return digest([name(i)for i in IDS])


def main():
    gs.seal()
    mv.seal(mv.CB,True)
    with ProcessPoolExecutor(3)as pool:assert list(pool.map(one,IDS))==IDS
    tab(745,'forecast',[seal()]);print(seal())


if __name__=='__main__':main()
