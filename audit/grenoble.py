"""S693. Independent continuous 512 Hz -> 128 Hz P300 recording wrapper.

One raw per file. The wrapper keeps event samples on the original clock and
passes only 16 signals and a single event channel to the P300 paradigm. The
16 EEG channels follow the release order. No montage-dependent operation.
"""
import hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from zipfile import ZipFile
import numpy as np,pandas as pd
from scipy.io import loadmat
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from marker_views import schedule
from expanded_views import physical_groups

SETS=('dry','pc','vr')
NATIVE=BASE/'s693epochs'
SPLITS=BASE/'s694plans'
FITTED=BASE/'s694scores'
ARMS=('event','round','block')
DOI=('10.5281/zenodo.3266223','10.5281/zenodo.2605205')
WIDTH=513
DRAWS=32


def sessions(pilot=False):
    return [(g,i)for g in SETS for i in ([1]if pilot else range(2,65 if g=='dry'else 22))]


def main_cohort(g,i):
    return i>1 and (g!='dry'or i not in (61,62))


def path(folder,g,i):
    return folder/f'{g}_{i:02}.npz'


def record(folder,g,i,skip=()):
    with np.load(path(folder,g,i),allow_pickle=False)as a:
        return {k:a[k]for k in a.files if k not in skip}


def receipt(folder):
    return digest([path(folder,g,i)for g,i in sessions()])


def verify(folder,stage,key):
    assert receipt(folder)==pd.read_csv(ROOT/f'results/S{stage}/{key}.csv').iloc[0].to_dict()


def origin(g,i):
    if g=='dry':
        return BASE/f's423source/bi2014/{(i-1)//4+1:02}/subject_{i:02}.zip',BASE/'s376lit/bi2014'
    return BASE/f's444source/vr/{(i-1)//3+1:02}/subject_{i:02}_{g.upper()}.mat',BASE/'s434lit/vr_metadata'


def read(g,i):
    file,meta=origin(g,i)
    m=json.loads(meta.read_text())
    assert m['doi']==DOI[int(g!='dry')]
    item,=[z for z in m['files']if z['key']==file.name]
    assert item['size']==file.stat().st_size
    assert item['checksum']=='md5:'+hashlib.md5(file.read_bytes()).hexdigest()
    if g=='dry':
        with ZipFile(file)as z:
            assert z.testzip()is None
            with z.open(f'subject_{i:02}.mat')as f:
                a=loadmat(f,variable_names=['samples'])['samples']
    else:a=loadmat(file,variable_names=['data'])['data']
    assert a.ndim==2 and a.shape[1]==(19 if g=='dry'else 22)
    return a


def parse(g,a):
    finite=np.isfinite(a[:,17])
    v=np.where(finite,a[:,17],0).astype(int)
    np.testing.assert_array_equal(v[finite],a[finite,17])
    t=np.flatnonzero(np.isin(v//20,[1,2,3,4])&(v%20<6))
    starts=np.flatnonzero(v==100)
    stops=np.flatnonzero(v==102)
    if g=='dry':
        t2,jr,_,info=schedule('bi2014',v,512)
        np.testing.assert_array_equal(t,t2)
        edges=np.flatnonzero(np.isin(v,[100,104]))
        assert np.isin(a[t,18],[1,2]).all()
        y=(a[t,18]==2).astype(int)
    else:
        listed,sections=physical_groups(t,starts,stops)
        jr=np.array([r for r,_,_ in listed])
        assert len(starts)==12 and len(jr)==60 and (sections==12).all()
        edges=starts
        y=a[t,18].astype(int)
        np.testing.assert_array_equal(y,a[t,18])
        np.testing.assert_array_equal(1-y,a[t,19])
    np.testing.assert_array_equal(v[t]>=60,y)
    c=((v[t]//20-1)%2)*6+v[t]%20
    np.testing.assert_array_equal(np.unique(jr),np.sort(jr.ravel()))
    assert (np.sort(c[jr])==np.arange(12)).all()
    assert (y[jr].sum(1)==2).all()
    target=np.sort(c[jr][y[jr]==1].reshape(-1,2),axis=1)
    assert (target[:,0]<6).all()and(target[:,1]>=6).all()
    mark=np.searchsorted(edges,t[jr])
    assert (mark==mark[:,:1]).all()
    _,bl=np.unique(mark[:,0],return_inverse=True)
    if g!='dry':
        np.testing.assert_array_equal(np.bincount(bl),np.full(12,5))
    changes=sum(int(len(np.unique(target[bl==b],axis=0))!=1)for b in np.unique(bl))
    X=a[:,1:17].copy()
    bad=~np.isfinite(X)
    flag=bad.any(axis=1)
    loc=np.flatnonzero(flag)
    if flag.any():
        if (np.diff(loc)==1).any():raise ValueError('Systematic missing voltage rows')
        for h in np.flatnonzero(bad.any(axis=0)):
            nz=np.flatnonzero(~bad[:,h])
            X[bad[:,h],h]=np.interp(np.flatnonzero(bad[:,h]),nz,X[nz,h])
    assert np.isfinite(X).all()
    end=t[jr]+WIDTH
    edge=(end>len(a)).any(1)
    corrupt=(np.searchsorted(loc,end)!=np.searchsorted(loc,t[jr])).any(1)
    keep=~(edge|corrupt)
    assert keep.any()
    _,bb=np.unique(bl[keep],return_inverse=True)
    use=jr[keep].ravel()
    counts=dict(dataset=g,people=1,publisher_verified=1,rows=len(a),markers_missing=int(sum(~finite)),
           samples_missing=len(loc),cells_filled=int(bad.sum()),onsets=len(t),remainder=len(t)-jr.size,
           complete=len(jr),markers100=len(starts),markers102=len(stops),markers104=int(sum(v==104)),
           blocks_found=len(np.unique(bl)),blocks_variable=changes,
           edge_rounds=int(edge.sum()),missing_rounds=int(corrupt.sum()),dropped=int(sum(~keep)),
           rounds=len(bb),blocks=len(np.unique(bb)),events=len(use),targets=int(sum(y[use])))
    assert len(np.unique(bb))>=5 and (np.diff(t[use])>0).all()
    return X,dict(tick=t[use],y=y[use],code=c[use],block=np.repeat(bb,12)),counts


def epochs(g,X,r,compare):
    import mne,moabb
    from moabb.datasets.base import BaseDataset
    from moabb.paradigms import P300
    assert version('moabb')=='1.7.2'
    moabb.set_log_level('error')
    mne.set_log_level('ERROR')
    names=('Fp1 Fp2 F5 AFz F6'if g=='dry'else'Fp1 Fp2 FC5 Fz FC6').split()
    names+='T7 Cz T8 P7 P3 Pz P4 P8 O1 Oz O2'.split()
    tick=r['tick'];y=r['y']
    stim=np.zeros(len(X));stim[tick]=1+y
    info=mne.create_info(names+['STI 014'],512,['eeg']*16+['stim'])
    arr=mne.io.RawArray(np.r_[X.T*1.e-6,stim[None]],info,verbose=False)
    np.testing.assert_allclose(arr.get_data(picks='eeg').T*1.e6,X,rtol=1.e-14,atol=1.e-12)

    class Grenoble(BaseDataset):
        def __init__(self):
            super().__init__(subjects=[1],sessions_per_subject=1,events=dict(Target=2,NonTarget=1),
                   code='Grenoble',interval=[0,1],paradigm='p300')
        def _get_single_subject_data(self,subject):
            assert subject==1
            return {'0':{'0':arr.copy()}}
        def data_path(self,subject,**kwargs):
            raise RuntimeError('Only the verified in-memory object is supported')
    p=P300(resample=128);d=Grenoble()
    e,labels,meta=p.get_data(dataset=d,subjects=[1],return_epochs=True)
    np.testing.assert_array_equal(e.events[:,0],tick)
    np.testing.assert_array_equal(e.events[:,2],1+y)
    np.testing.assert_array_equal(labels=='Target',y)
    assert e.ch_names==names and e.info['sfreq']==128 and set(labels)=={'Target','NonTarget'}
    assert set(meta.session)==set(meta.run)=={'0'}
    x=e.get_data(copy=False)*1.e6
    if compare:
        a,b,m=p.get_data(dataset=d,subjects=[1])
        np.testing.assert_allclose(a,x,rtol=0,atol=1.e-10)
        np.testing.assert_array_equal(b,labels)
        assert m[['subject','session','run']].equals(meta[['subject','session','run']])
    assert x.shape==(len(tick),16,128)and np.isfinite(x).all()
    return x


def process(job):
    g,i=job
    X,r,entry=parse(g,read(g,i))
    x=epochs(g,X,r,True)
    if i!=1:save(path(NATIVE,g,i),x=x,**r)
    print(g,i,entry['blocks'],entry['blocks_variable'],entry['events'],entry['dropped'],flush=True)
    return dict(**entry,arrays_checked=1,primary=int(main_cohort(g,i)),person=i)


def run(pilot):
    with ProcessPoolExecutor(3)as pool:
        a=pd.DataFrame(pool.map(process,sessions(pilot)))
    if pilot:print(a.to_string(index=False))
    else:
        assert len(a)==103 and sum(a.primary)==101
        a.to_csv(NATIVE/'support.csv',index=False)
        table=a.drop(columns='person').groupby(['dataset','primary']).sum().reset_index()
        tab(693,'coverage',table)
        tab(693,'epochs',[receipt(NATIVE)])
        tab(693,'inputs',[dict(dataset=g,doi=DOI[int(g!='dry')],frequency=512,width=WIDTH,channels=16,points=128,
               rate=128,**digest([origin(d,i)[0]for d,i in sessions()if d==g])) for g in SETS])
        print(table.to_string(index=False))


if __name__=='__main__':
    assert sys.argv[1]in ('pilot','run')
    run(sys.argv[1]=='pilot')
