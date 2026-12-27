"""S484. Native-marker reconstruction and fixed negative control on full files."""
import sys,re,configparser,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from bin_control import fixed_map,baseline,project
from sparse_lags import expected,replay,mismatch
from speller_download import FOLDER,RAW,NEW,FS,streams
from first_order import BASE,tab
from rotation_decomposition import save

DEST=BASE/'s484views'


def eeg(g,s):
    v=RAW/g/(s+'_eeg.eeg')
    h=RAW/g/(s+'_eeg.vhdr')
    config=configparser.ConfigParser(interpolation=None)
    txt=h.read_text(encoding='utf-8-sig')
    config.read_string(txt[txt.index('[Common Infos]'):])
    common=config['Common Infos']
    assert common['DataFile']==v.name and common['DataOrientation']=='MULTIPLEXED'
    assert config['Binary Infos']['BinaryFormat']=='IEEE_FLOAT_32'
    assert float(common['SamplingInterval'])*FS[g]==1.e6
    count=int(common['NumberOfChannels'])
    names=[];scale=[]
    for j in range(count):
        t=config['Channel Infos']['Ch'+str(j+1)].split(',')
        if t[3]not in ('µV','μV','uV'):raise ValueError('unit')
        names.append(t[0]);scale.append(float(t[2]))
    x=np.fromfile(v,dtype='<f4').reshape(-1,count).astype(float)*np.array(scale)
    return x,names


def edf(g,s,z):
    import pyedflib
    path=RAW/g/(s+'_eeg.edf')
    with pyedflib.EdfReader(str(path))as f:
        labels=f.getSignalLabels()
        assert (f.getSampleFrequencies()==FS[g]).all()and np.ptp(f.getNSamples())==0
        assert all(f.getPhysicalDimension(j)in ('uV','µV','μV')for j in range(len(labels)))
        v=np.column_stack([f.readSignal(j)for j in range(len(labels))])
        t,_,status=f.readAnnotations()
        # These labels are checked for integrity, never fed to the detector.
        np.testing.assert_array_equal(status,z.trial_type.to_numpy())
        np.testing.assert_array_equal(np.rint(t*FS[g]),z['sample'])
    return v,labels


def mark(f):
    v=[];t=[]
    for line in f.read_text(encoding='utf-8-sig').splitlines():
        if not line.startswith('Mk'):continue
        row=line.split(',')
        if not row[0].endswith('Stimulus'):continue
        v.append(int(row[1].strip().lstrip('S')))
        t.append(int(row[2])-1)
    return np.array(v),np.array(t)


def onsets(g,s,z):
    if g=='nm000262':t=z['sample'].to_numpy(int)
    else:
        v,t=mark(FOLDER/g/(s+'_eeg.vmrk'))
        np.testing.assert_array_equal(v,z.value.to_numpy())
        if g=='nm001791':
            on=(v==32779)
            t=t[on]
            z=z.loc[on]
        else:np.testing.assert_array_equal(t,z['sample'])
    err=abs(t-np.rint(z.onset.to_numpy()*FS[g]))
    if not np.all(err<=(1 if g=='nm001791'else 0)):raise ValueError('marker mismatch')
    if not np.all(np.diff(t)>0):raise ValueError('repeated or unsorted marker')
    return t,int(np.count_nonzero(err))


def blind(g,s):
    d=FOLDER/g
    z=pd.read_csv(d/(s+'_events.tsv'),sep='\t')
    a=pd.read_csv(d/(s+'_channels.tsv'),sep='\t')
    X,sites=edf(g,s,z) if g=='nm000262'else eeg(g,s)
    assert list(a.name)==sites and len(sites)==len(set(sites))
    assert np.isfinite(X).all()
    t,err=onsets(g,s,z)
    return X,sites,t,err


def build(X,t,channel,rate,rng):
    x,q,p,inv=fixed_map(rate)
    good=(t+x[0]>=0)&(t+x[-1]<=len(X))
    ix=np.flatnonzero(good)
    u=t[ix]
    if len(u)<2:raise ValueError('unscorable stream')
    A=X[u[:,None]+np.arange(x[0],x[-1])]
    B=A[:,p,:]
    if not np.array_equal(A,B[:,inv,:]):raise ValueError('broken inverse')
    f,raw=project(A,q,True);fp,perm=project(B,q,True)
    if not np.array_equal(f,fp)or not np.array_equal(raw,perm):raise ValueError('changed bin arithmetic')
    output=dict(post=f,ix=ix,ticks=u)
    P=baseline(A[:,:,channel],q[4])
    R=baseline(B[:,:,channel],q[4])
    del A,B,raw,perm
    Z=rng.normal(size=len(X))
    W=baseline(Z[u[:,None]+np.arange(x[0],x[-1])],q[4])
    order=rng.permutation(len(u))
    pairs={};stats={}
    for label,wave in [('recorded',P),('permuted',R),('gaussian',W)]:
        e,fail=replay(wave,order)
        pairs[label]=e
        stats.update({label+'_ambiguous':int(fail),label+'_edges':len(e)})
    truth=expected(u,q[-1])
    for label,e in pairs.items():
        nmiss,nextra=mismatch(e,truth,q[-1],len(u))
        stats.update({label+'_missed':nmiss,label+'_extra':nextra})
    result=dict(width=q[-1],available=len(t),included=len(ix),flat=int((np.ptp(P,axis=1)==0).sum()),
        expected=len(truth),features=f.size,**stats)
    return dict(**output,**pairs),result


def process(key):
    g,s=key
    fil=DEST/g/(s+'.npz')
    line=fil.with_suffix('.csv')
    if line.exists()and fil.exists():return pd.read_csv(line).iloc[0].to_dict()
    rate=FS[g]
    X,sites,t,err=blind(g,s)
    rng=np.random.default_rng([484]+list((g+'/'+s).encode()))
    q,counts=build(X,t,sites.index('Pz'),rate,rng)
    save(fil,sites=np.asarray(sites),**q)
    row=dict(dataset=g,stream=s,person=s.split('/')[0],channels=len(sites),fs=rate,
             samples=len(X),tsv_discrepancies=err,**counts)
    m=pd.DataFrame([row])
    m.to_csv(line.with_suffix('.part'),index=False)
    line.with_suffix('.part').replace(line)
    return row


def digest(g):
    paths=sorted((DEST/g).glob('sub-*/**/*.npz'))
    h=hashlib.sha256()
    for path in paths:
        with path.open('rb')as f:h.update(hashlib.file_digest(f,'sha256').digest())
    return h.hexdigest()


def summary():
    rows=[]
    for g in NEW:
        group=streams(g)
        d=pd.DataFrame([pd.read_csv(DEST/g/(s+'.csv')).iloc[0]for s in group])
        assert d.stream.is_unique and list(d.stream)==group
        units=d.person.nunique()
        w=d.drop(columns=['dataset','stream','person','fs','width','channels']).sum().astype(int)
        rows.append(dict(dataset=g,rate=FS[g],width=d.width.iloc[0],runs=len(d),units=units,
                         **w.to_dict(),view_digest=digest(g)))
    tab(484,'physical',rows)
    print(pd.DataFrame(rows)[['dataset','units','runs','included','expected','recorded_edges',
        'recorded_missed','recorded_extra','permuted_edges','gaussian_missed','tsv_discrepancies']].to_string(index=False))


if __name__=='__main__':
    if 'summary'in sys.argv:summary()
    else:
        for g in NEW:
            a=streams(g)
            if 'test'in sys.argv:a=a[:2]
            with ProcessPoolExecutor(3)as pool:
                data=list(pool.map(process,[(g,s)for s in a]))
            print(g,len(data),sum(r['included']for r in data),flush=True)
