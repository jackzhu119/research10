"""S565. Cross-check primary bytes and export strictly separated clinical views."""
from pathlib import Path
import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE, ROOT, tab
from matrix_sources import META, STAGE, STORE, CHECK, COMMON, SCP, LEE, source, ident, checked
from fit_views import parse, paired, ALPHABET
from zheng_source import decode
from erp_extract import eeg_view
from rotation_decomposition import save
from typing_packets import digest

OB = 'open'
CB = 'celik'
SCRIPT = {'train':'NEURAL NETWORKS AND DEEP LEARNING', 'test':'PATTERN RECOGNITION MACHINE LEARNING'}
FOLDERS = ['wave','onset','role','display']


def name(ds,p,v,k):
    return f'{ds}-{p:02d}-{v}-{k}.npz'


def available(ds):
    if ds == OB:
        return [(p,v,k) for p in range(1,55) for v in [1,2] for k in ['train','test']]
    assert ds == CB
    return [(p,1,'cal') for p in range(1,23) if p!=4]


def load(tag, key):
    with np.load(STORE/tag/key, allow_pickle=False) as z:
        return dict(z)


def physical(r):
    f=STAGE/r['dataset']/r['file']
    assert 'sha256:'+checked(f,r)==r['identity']
    return f


def bdf(path,channels,events):
    import pyedflib as ed
    with path.open('rb') as f:
        h=f.read(256)
        assert h[:8]==b'\xffBIOSEMI'and h[192:197]==b'BDF+C'and float(h[244:252])==1
        nc,n,head=int(h[252:]),int(h[236:244]),int(h[184:192])
        def col(k,fn=str):
            return np.array([fn(f.read(k).decode('ascii').strip())for _ in range(nc)])
        label=col(16);col(80);units=col(8)
        low=col(8,float);high=col(8,float);a=col(8,int);b=col(8,int)
        col(80);width=col(8,int);col(32)
        assert f.tell()==head==256*(nc+1)and nc==67
        assert (width[:66]==1000).all()and label[66]=='BDF Annotations'
        assert (units[:66]=='uV').all()and (high>low).all()and (b>a).all()
        scale=(high-low)/(b-a);base=low-scale*a
        assert path.stat().st_size==head+3*n*width.sum()
    np.testing.assert_array_equal(label[:66], channels.name)
    z=np.memmap(path,mode='r',dtype='u1',offset=head,shape=(n,width.sum(),3))
    take=np.array([np.flatnonzero(label==u).item()for u in COMMON])
    with ed.EdfReader(str(path)) as f:
        assert f.signals_in_file==66 and (f.getNSamples()==n*1000).all()
        np.testing.assert_array_equal(f.getSignalLabels(), label[:66])
        at,_,desc=f.readAnnotations()
        keep=np.isin(desc,['Target','NonTarget'])
        np.testing.assert_allclose(at[keep]*1000,events['sample'],rtol=0,atol=1.e-5)
        np.testing.assert_array_equal(desc[keep],events.trial_type)
        assert keep.all()
        arr=[]
        for q in take:
            w=decode(z[:,q*1000:(q+1)*1000]).ravel()
            np.testing.assert_array_equal(w,f.readSignal(int(q),digital=True))
            np.testing.assert_allclose(w*scale[q]+base[q],f.readSignal(int(q)),rtol=1.e-10,atol=2.e-8)
            arr.append(w)
    return np.stack(arr,axis=1),scale[take]


def celik(path,channels,events):
    names, rate, markers=parse(path.with_suffix('.vhdr'))
    assert np.isclose(rate,300) and len(names)==19
    np.testing.assert_array_equal(names,channels.name)
    np.testing.assert_array_equal(markers,events[['sample','value']].to_numpy())
    raw=np.memmap(path,dtype='<f4',mode='r').reshape(-1,len(names))
    a=raw[:,[names.index(e) for e in COMMON]]
    ticks=events['sample'].to_numpy()
    assert np.all((ticks>=0)&(ticks<len(a)))
    with path.open('rb')as f:
        for t in np.unique(ticks):
            f.seek(4*len(names)*int(t))
            np.testing.assert_array_equal(np.frombuffer(f.read(4*len(names)),dtype='<f4'),raw[t])
    return a,np.full(len(COMMON),.1)


def signals(arr, scale, t, rate):
    """Sum in exact integer or double precision, then express contrasts in microvolts."""
    step=rate//20
    grid=t[:,None]+step*np.arange(-4,21)
    if grid.min()<0 or grid.max()>len(arr):raise ValueError('incomplete support')
    if not np.isfinite(arr).all():raise ValueError('invalid samples')
    z=np.diff(np.concatenate([np.zeros((1,len(COMMON))),np.cumsum(arr,axis=0,dtype=float)])[grid],axis=1)
    pst=(z[:,4:16]-z[:,:4].mean(1,keepdims=True))*(scale/step)
    ref=eeg_view(arr*scale,dict(tick=t,rate=rate))
    assert ref['supported'].all()
    np.testing.assert_allclose(pst, ref['x'][:,4:],rtol=2.e-6,atol=2.e-6)
    # Independent, direct read of every bin (including the additional final 400 ms).
    for i in range(0,len(t),128):
        ix=grid[i:i+128,:-1,None]+np.arange(step)
        chk=arr[ix].sum(axis=2,dtype=float)
        np.testing.assert_allclose(chk,z[i:i+128],rtol=1.e-11,atol=1.e-5)
    car=pst-pst.mean(2,keepdims=True)
    return dict(pz=arr[:,2].copy(),sums=z,scale=scale,x=car.reshape(len(t),-1))


def one(row):
    path=physical(row)
    ds=OB if row['dataset']==LEE else CB
    p,v,phase=ident(row)
    key=name(ds,p,v,phase)
    def other(s):
        return META/row['dataset']/row['file'].replace('_eeg'+path.suffix,s)
    f=json.loads(other('_eeg.json').read_text(encoding='utf-8-sig'))
    rate=1000 if ds==OB else 300
    assert f['SamplingFrequency']==rate
    e=pd.read_csv(other('_events.tsv'),sep='\t',keep_default_na=False)
    chan=pd.read_csv(other('_channels.tsv'),sep='\t')
    assert (chan.sampling_frequency==rate).all()
    np.testing.assert_allclose(e.onset,e['sample']/rate,rtol=0,atol=1.e-7)
    if ds==OB:
        assert f['EEGChannelCount']==62 and SCRIPT[phase] in f['Instructions']
        t=e['sample'].to_numpy()
        y=e.trial_type.eq('Target').to_numpy()
        np.testing.assert_array_equal(y.astype(int)+1,e.value)
        assert len(t)==len(SCRIPT[phase])*60
        n=60
        arr,scale=bdf(path,chan,e)
        assert np.all(y.reshape(-1,12).sum(1)==2)
    else:
        assert f['EEGChannelCount']==19 and f['TaskName']=='MatrixCalibration'
        t,y,code=paired(e)
        assert len(t)==1000 and y.sum()==90
        n=10
        assert np.all(y.reshape(-1,n).sum(1)<=1)
        names=e.trial_type.to_numpy()
        np.testing.assert_array_equal(e.value.to_numpy(),[ALPHABET.index(s)+1 if s in list(ALPHABET)
            else 29+(s=='target') for s in names])
        assert (np.diff(np.sort(code.reshape(-1,n),axis=1),axis=1)>0).all()
        arr,scale=celik(path,chan,e)
        save(STORE/'display'/key,code=code)
    role=y.reshape(-1,n)
    t0=t.reshape(-1,n)
    within=np.diff(t0)
    between=t0[1:,0]-t0[:-1,-1]
    assert np.all(np.diff(t)>0)
    assert within.max()<rate and between.min()>rate
    sig=signals(arr,scale,t,rate)
    save(STORE/'wave'/key,**sig)
    save(STORE/'onset'/key,t=t,rate=rate)
    save(STORE/'role'/key,y=y)
    def h(x):return hashlib.sha256(x.tobytes()).hexdigest()
    meta=dict(ds=ds,p=p,visit=v,phase=phase,blocks=len(t0),n=n,epochs=len(t),positive=int(y.sum()),
              absent=int((role.sum(1)==0).sum()),samples=len(arr),verified=arr.size,rate=rate,first=int(t[0]),
              min_lag=within.min(),max_lag=within.max(),between=between.min(),raw=row['identity'],
              channel=h(arr[:,2]),temporal=h(t),roles=h(y),bins=sig['sums'].size)
    (CHECK/(key+'.json')).write_text(json.dumps(meta,sort_keys=True,default=int))
    return key


def run(ds, lo, hi):
    todo=[a for a in source(LEE if ds==OB else SCP) if lo<=ident(a)[0]<=hi]
    if ds==CB:
        for r in todo:
            if not r['file'].endswith('.eeg'):physical(r)
    tasks=[r for r in todo if r['file'].endswith(('.bdf','.eeg'))]
    assert set(map(ident,tasks))=={z for z in available(ds)if lo<=z[0]<=hi}
    CHECK.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        result=list(pool.map(one,tasks))
    print('checked',ds,len(result),flush=True)


def seal(ds,check=False):
    out=[]
    for tag in FOLDERS:
        if tag=='display' and ds==OB:continue
        files=[STORE/tag/name(ds,*j) for j in available(ds)]
        out.append(dict(ds=ds,tag=tag,**digest(files)))
    if check:
        assert pd.read_csv(ROOT/f'results/S565/{ds}_views.csv').to_dict('records')==out
    return out


def finish(ds):
    rows=seal(ds)
    df=pd.DataFrame([json.loads((CHECK/(name(ds,*j)+'.json')).read_bytes()) for j in available(ds)])
    assert df.raw.is_unique and df.channel.is_unique
    if ds==CB:
        old=pd.read_csv(BASE/'s516checks/files.csv')
        assert not set(old.publication)&set(df.raw)
    stats=[]
    for (phase,pilot),g in df.groupby(['phase',df.p.eq(1)]):
        stats.append(dict(phase=phase,pilot=pilot,people=g.p.nunique(),files=len(g),blocks=g.blocks.sum(),
                          flashes=g.epochs.sum(),positive=g.positive.sum(),absent=g.absent.sum(),
                          min_lag=g.min_lag.min(),max_lag=g.max_lag.max(),min_between=g.between.min(),
                          rate=g.rate.min(),verified=g.verified.sum(),bins=g.bins.sum(),
                          distinct_pz=g.channel.nunique(),distinct_time=g.temporal.nunique(),distinct_role=g.roles.nunique()))
    tab(565,ds+'_checks',stats)
    tab(565,ds+'_views',rows)
    print(pd.DataFrame(stats).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='seal':finish(sys.argv[2])
    else:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
