"""BCI Competition IV dataset 2b. S656. Native digital GDF and BNCI MAT cross-verification."""
import io,struct,zipfile,sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io import loadmat
from impact_inputs import BASE,ROOT,tab,save,aggregate,sha
from rest_sources import signals
from personal_quiet import Personal

D=BASE/'s656data'
P=BASE/'s656pre'
FS=250
TIMES={'early':(0,250),'long':(125,875)}
LABELS='research/s184/labels2b.zip'


def original():
    c=pd.read_csv(ROOT/'catalog/files.csv').set_index('key')
    data=io.BytesIO()
    for i in range(1001,1004):
        key=f'R10-{i}'
        f=BASE/'previous'/(key+'.part')
        assert sha(f)==c.loc[key,'sha256']
        data.write(f.read_bytes())
    data.seek(0)
    z=zipfile.ZipFile(data)
    assert len(z.namelist())==len(set(z.namelist()))==45 and z.testzip()is None
    return z


def gdf(b):
    assert b[:8]==b'GDF 1.99'
    size=struct.unpack_from('<H',b,184)[0]*256
    n,dt,hz,k=struct.unpack_from('<qIIH',b,236)
    assert size==1792 and (dt,hz,k)==(1,250,6)
    names=[b[256+16*j:272+16*j].strip().decode()for j in range(k)]
    assert names[:3]==['EEG:C3','EEG:Cz','EEG:C4'] and all(a.startswith('EOG:')for a in names[3:])
    def field(ix,fmt='<f8'):return np.frombuffer(b,fmt,k,256+ix*k)[:3]
    assert np.all(field(216,'<i4')==1)and np.all(field(220,'<i4')==3)
    x=np.frombuffer(b,'<i2',n*k,size).reshape(n,k)[:,:3]
    low,high,u,v=[field(l)for l in (104,112,120,128)]
    assert np.all(low==-high)and np.all(u==-v)
    s=size+2*n*k
    m=int.from_bytes(b[s+1:s+4],'little')
    assert b[s]==3 and struct.unpack_from('<f',b,s+4)[0]==FS and len(b)==s+8+m*12
    t=np.frombuffer(b,'<u4',m,s+8).astype(int)-1
    c=np.frombuffer(b,'<u2',m,s+8+4*m).astype(int)
    d=np.frombuffer(b,'<u4',m,s+8+8*m).astype(int)
    assert np.all(np.diff(t)>=0) and min(t)>=0 and t.max()<n
    return x*(high/v),t,c,d,x


def cov(z):
    x=z-z.mean(-1,keepdims=True);a=x@x.swapaxes(1,2)
    return a/a.trace(axis1=1,axis2=2)[:,None,None]


def verify(z,sol,k,member):
    b=z.read(k+'.gdf')
    x,t,c,d,integer=gdf(b)
    assert member['fs']==FS and list(member['classes'])==['left hand','right hand']
    np.testing.assert_allclose(member['X'][:,:3],x,rtol=0,atol=1.e-8)
    idx=np.isin(c,[769,770,783])
    cue=t[idx]
    y=loadmat(io.BytesIO(sol.read(k+'.mat')),simplify_cells=True)['classlabel'].astype(int)
    assert set(y)=={1,2} and len(cue)==len(y)==len(member['trial'])
    np.testing.assert_array_equal(member['trial']-1,t[c==768])
    np.testing.assert_array_equal(cue,t[c==768]+750)
    np.testing.assert_array_equal(y,member['y'])
    if k.endswith('T'):np.testing.assert_array_equal(y,c[idx]-768)
    else:assert np.all(c[idx]==783)
    runs=np.cumsum(c==32766)[idx]
    flag=np.isin(t[c==768],t[c==1023])
    np.testing.assert_array_equal(flag,member['artifacts'])
    opening=np.flatnonzero((c==276)&(d>=21*FS)&(t+d<=t[c==768].min()))
    assert (len(opening)==1)==(k not in ('B0102T','B0504E'))
    keep=int(k[3:5])>=3 and len(opening)==1
    sat=0
    if keep:
        a=t[opening[0]]
        q=np.arange(a,a+21*FS)
        win=cue[:,None]+np.arange(-2*FS,875)
        assert q[-1]<win.min() and win.max()<len(x)and np.all(win[1:,0]>win[:-1,-1])
        assert np.isfinite(x[win]).all() and np.isfinite(x[q]).all()
        # -2048 can also denote finite amplifier saturation. Check run boundaries
        # explicitly, as well as the full BNCI physical-unit comparison above.
        samples=np.r_[q,win.ravel()]
        assert not np.any(np.isin(samples,t[c==32766]))
        floor=samples[np.all(integer[samples]==-2048,axis=1)]
        sat=len(floor)
        if sat:
            assert np.abs(floor[:,None]-t[c==32766]).min()>FS
            assert (integer[floor-1]<-1000).all() and (integer[floor+1]<-1000).all()

        quiet,_=signals(x[q].T,FS)
        block,_=signals(x[win].transpose(0,2,1),FS)
        features={a:cov(block[:,:,2*FS+i:2*FS+j])for a,(i,j)in TIMES.items()}
        save(D/'signal'/(k+'.npz'),quiet=cov(quiet[:,FS:].reshape(3,20,FS).transpose(1,0,2)),**features)
        save(D/'outcome'/(k+'.npz'),y=y-1,can=np.diff(runs)==0,flag=flag)
    return dict(key=k,original=hashlib.sha256(b).hexdigest(),signals=x.size,saturation=sat,starts=len(y),flags=flag.sum(),
            open_samples=int(d[opening[0]])if len(opening)else 0,feedback=int(k[3:5])>=3,used=keep)


def prepare():
    # SHA identity of archived competition solutions as preserved with S184.
    assert sha(BASE/LABELS)==pd.read_csv(ROOT/'catalog/feedback_sources.csv').iloc[0].sha256
    e=pd.read_csv(ROOT/'catalog/graz_originals.csv').set_index('file')
    assert sha(BASE/'run31/B.pdf')==e.loc['B.pdf','sha256']
    z=original()
    sol=zipfile.ZipFile(BASE/LABELS)
    collect=[]
    for i in range(1,10):
        for stage,visits in [('T',[1,2,3]),('E',[4,5])]:
            f=f'B{i:02d}{stage}.mat'
            assert sha(BASE/'external'/f)==e.loc[f,'sha256']
            members=loadmat(BASE/'external'/f,simplify_cells=True)['data']
            assert len(members)==len(visits)
            for v,row in zip(visits,members):
                k=f'B{i:02d}{v:02d}{stage}'
                try:collect.append(verify(z,sol,k,row))
                except Exception:
                    print('verify',k,flush=True);raise
    a=pd.DataFrame(collect)
    assert len(a)==45 and a.used.sum()==26 and a.starts.sum()==6520
    a.to_csv(D/'audit.csv',index=False)
    tab(656,'original',[dict(files=len(a),trials=a.starts.sum(),values=a.signals.sum(),missing_open=sum(a.open_samples==0),
              triple_floor_samples=a.saturation.sum(),valid_feedback=a.used.sum(),test_trials=a.loc[a.used & a.key.str.endswith('E'),'starts'].sum(),
              test_flagged=a.loc[a.used & a.key.str.endswith('E'),'flags'].sum(),
              shortest=int(a.loc[a.used,'open_samples'].min()),eye_channels_used=0,
              **{'data_'+k:v for k,v in aggregate(list(D.glob('*/*.npz'))).items()})])


def outcome(k):
    with np.load(D/'outcome'/(k+'.npz'))as a:return a['y'],a['can']


def predict(window):
    files=[]
    for i in range(1,10):
        key=f'B{i:02d}03T'
        with np.load(D/'signal'/(key+'.npz'))as z:
            h=Personal(z[window],outcome(key)[0],z['quiet'])
        for v in (4,5):
            if (i,v)==(5,4):continue
            k=f'B{i:02d}{v:02d}E'
            with np.load(D/'signal'/(k+'.npz'))as z:
                state=h.prepare(z['quiet'])
                f=P/window/(k+'.npz')
                save(f,weight=h.weight,bias=h.bias,root=h.root,**{'state_'+a:b for a,b in state.items()},
                     **h.apply(z[window],state))
                files.append(f)
    assert len(files)==17
    return dict(panel=window,**aggregate(files))


def score():
    from impact_personal import aggregate as compare,finish
    level=[];forecast=[];primary=[];risk=[]
    ref=pd.read_csv(ROOT/'results/S656/seal.csv').set_index('panel')
    ref2=pd.read_csv(ROOT/'results/S656/original.csv').iloc[0]
    assert all(v==ref2['data_'+k]for k,v in aggregate(list(D.glob('*/*.npz'))).items())
    for window in TIMES:
        assert aggregate(list((P/window).glob('*.npz')))==ref.loc[window].to_dict()
        grouped=[]
        for i in range(1,10):
            b=[]
            for f in sorted((P/window).glob(f'B{i:02d}*.npz')):
                with np.load(f)as z:b.append((dict(z),*outcome(f.stem)))
            grouped.append(b)
        for start in [0,20]:
            r,w,c,t=compare('Graz2b_'+window,grouped,start,656)
            if start==0:primary.append(c[0])
            level.extend(r);forecast.extend(w);risk.extend(t)
    finish(656,primary)
    for k,v in [('performance',level),('forecast',forecast),('risk',risk)]:tab(656,k,v)


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        prepare()
        tab(656,'seal',[predict(window)for window in TIMES])
    elif sys.argv[1]=='score':score()
    else:raise ValueError()
