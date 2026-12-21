"""S164. Primary archive clocks, trial windows and derivative crosswalks."""
import re,io,zipfile,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from sklearn.covariance import oas
from multisite_source import ROOT,sha
from wide_source import filtering
from external_signals import write
from longitudinal_clock import check_meta

def covariances(x):
    """Variable montage extension of mi_four.covs with the same estimator."""
    if x.ndim!=3 or x.shape[1]<2 or not np.isfinite(x).all():raise ValueError
    d=x.shape[1]-1
    y=helmert(d+1)@(x-x.mean(axis=2,keepdims=True))
    n=y.shape[-1]
    emp=y@y.transpose(0,2,1)/n
    tr=np.trace(emp,axis1=1,axis2=2)
    if np.any(tr<=0):raise ValueError('no variance')
    mu=tr/d;alpha=np.mean(emp**2,axis=(1,2))
    num=alpha+mu**2;den=(n+1)*(alpha-mu**2/d)
    weight=np.minimum(1,np.divide(num,den,out=np.ones_like(den),where=den>0))[:,None,None]
    out=emp*(1-weight)+np.eye(d)*mu[:,None,None]*weight
    np.testing.assert_allclose(out[0],oas(y[0].T,assume_centered=True)[0],atol=1.e-10,rtol=1.e-9)
    return out/tr[:,None,None]

def epochs(x,fs,t,pauses):
    if x.ndim!=2 or not np.isfinite(x).all() or np.min(np.ptp(x,axis=1))<=0:raise ValueError
    def batch(start,end,marks=t):
        ix=marks[:,None]+np.arange(round(fs*start),round(fs*end))
        if ix.min()<0 or ix.max()>=x.shape[-1]:raise ValueError('source support')
        return x[:,ix].transpose(1,0,2).astype(float)
    raw=batch(-1,2.5)
    digest=np.array([hashlib.sha256(u.copy(order='C').tobytes()).hexdigest() for u in raw])
    u=filtering(filtering(raw,fs,(1.,40.)),fs,(8.,30.))
    z=dict(task=covariances(u[:,:,fs+fs//2:]),pre=covariances(u[:,:,:fs]),digest=digest)
    for name,start,stop in pauses:
        if np.min(np.diff(t))<stop*fs:raise ValueError('overlap')
        z[name]=covariances(filtering(batch(start,stop,t[:-1]),fs,(8.,30.)))
    return z

def protocol(y,k):
    if (len(y)%k) or set(np.unique(y))!=set(range(k)):raise ValueError
    g=y.reshape(-1,k);u,c=np.unique(g,axis=0,return_counts=True)
    return dict(n=len(y),groups=len(g),invalid=(np.sort(g,axis=1)!=np.arange(k)).any(1).sum(),
        types=len(u),peak=c.max(),word=hashlib.sha256(bytes(y.tolist())).hexdigest())

def state_field(state,header,key,width):
    """BCI2000 block layout is specified separately in every recording."""
    fields,=[s.split() for s in header if s.startswith(key+' ')]
    n,init,byte,bit=map(int,fields[1:])
    stop=byte+(bit+n+7)//8
    if n!=width or init!=0 or not 0<=bit<8 or not 0<=byte<stop<=state.shape[1]:
        raise ValueError('Invalid state bounds')
    z=np.zeros(len(state),dtype=np.uint32)
    for j in range(byte,stop):
        z|=state[:,j].astype(np.uint32)<<(8*(j-byte))
    return ((z>>bit)&((1<<n)-1)).astype(int)

def parse_tava(b):
    first=b[:200].splitlines()[0].decode('ascii')
    h=re.fullmatch(r'BCI2000V= 1.1 HeaderLen= (\d+) SourceCh= 280 StatevectorLen= 9 DataFormat= float32',first)
    if not h:raise ValueError('Unexpected header')
    stop=int(h[1]);txt=b[:stop].decode('latin1').splitlines()
    def val(k):
        row,=[t for t in txt if ' '+k+'= ' in t]
        return row.split(' '+k+'= ')[1].split('//')[0].split()
    for k,v in dict(SamplingRate='1000Hz',SampleBlockSize='40',SequenceType='1',
        StimulusDuration='3s',ISIMinDuration='4s',ISIMaxDuration='6s',NumberOfSequences='20').items():
        assert val(k)[0]==v,(k,val(k))
    assert val('Sequence')==['4','1','1','1','1']
    assert val('Stimuli')[10:14]==['Rest','Wrist','Elbow','Reach-Hold%20the%20Glass'],val('Stimuli')[:16]
    assert set(val('SourceChGain')[1:33])=={'0.0238419muV'}
    assert set(val('SourceChOffset')[1:33])=={'0'}
    dt=np.dtype([('x','<f4',(280,)),('state','u1',(9,))])
    assert dt.itemsize==1129
    a=np.frombuffer(b,dtype=dt,offset=stop)
    state=a['state']
    s=state_field(state,txt,'StimulusCode',16)
    assert set(s)==set(range(5)) and s[-1]==0
    t=np.flatnonzero((s[1:]!=0)&(s[1:]!=s[:-1]))+1
    ends=np.flatnonzero((s[1:]==0)&(s[:-1]!=0))+1
    # P08 file 1 opens with an already nonzero state, without a start
    # pulse. Represent separately from observed onsets with full support.
    opening=int(ends[0]) if s[0] else 0
    if opening:
        assert opening<t[0]-1000
        ends=ends[1:]
    pulse=state_field(state,txt,'StimulusBegin',1)>0
    assert not pulse[0] and len(t)==len(ends)
    np.testing.assert_array_equal(np.flatnonzero(pulse[1:]&~pulse[:-1])+1,t)
    # P03 Se01 has one 2960 ms pulse. Retain native widths and check
    # predeclared support, without filling or relocating any samples.
    assert ((ends-t)>=2500).all() and ((ends-t)<5000).all()
    assert (np.diff(t)>=6000).all()
    y=s[t]-1
    x=a['x'][:,:32].T.copy().astype(float)*.0238419
    return x,t,y,ends-t,opening

def verify_blob(data,pin):
    if len(data)!=pin['bytes'] or hashlib.sha256(data).hexdigest()!=pin['sha256']:raise ValueError('Source digest')

def tava(base,p,folder):
    root=base/'Tava-Meta'
    pins={r['file']:r for r in json.loads((root/'sourcedata/sourcedata_provenance.json').read_bytes())['files']}
    key=f'P{p:02}';file=key+'.zip';path='zenodo/18967205/'+file
    src=base/f'Tava-{p:02}'/'sourcedata'/path
    z=pd.read_csv(ROOT/'catalog/Tava_registry.csv').set_index('file').loc[file]
    assert src.stat().st_size==z.bytes==pins[path]['bytes'] and sha(src)==z.sha256==pins[path]['sha256']
    with src.open('rb') as f:assert 'md5:'+hashlib.file_digest(f,'md5').hexdigest()==z.publisher
    out=[]
    with zipfile.ZipFile(src) as outer:
        assert set(outer.namelist())=={key+f'_Se{d:02}.zip' for d in range(1,5)}
        for day in range(1,5):
            name=key+f'_Se{day:02}.zip';blob=outer.read(name)
            verify_blob(blob,pins[key+'/'+name])
            with zipfile.ZipFile(io.BytesIO(blob)) as inner:
                dat,=inner.namelist()
                b=inner.read(dat)
            ref=pins[key+'/'+dat];verify_blob(b,ref)
            x,t,y,width,opening=parse_tava(b)
            del b,blob
            other=root/f'sub-{p}/ses-{day-1}/eeg'
            files=list(other.glob('*events.tsv'))
            if files:
                assert len(files)==1
                info=pd.read_csv(files[0],sep='\t',encoding='utf-8-sig')
                np.testing.assert_array_equal(info['sample'],t[y<3])
                np.testing.assert_allclose(info.onset,t[y<3]/1000.,atol=1.e-9,rtol=0)
                np.testing.assert_array_equal(info.trial_type,np.array(['rest','right_hand','right_elbow_flexion'])[y[y<3]])
                np.testing.assert_array_equal(info.value,np.array([1,3,2])[y[y<3]])
            else:assert p in (2,3) and day==1 and dat=='HS001R01.DAT'
            v=epochs(x,1000,t,[('pause',5.,6.)]);v.update(y=y,cue=t,opening=opening,width=width,fs=1000)
            saved=write(folder,f'Tava-{p:02}-{day}',v)
            diag=dict(person=p,day=day,mapped=int(bool(files)),source_bytes=ref['bytes'],source_digest=ref['sha256'],
                  first=t[0]/1000.,minimum=np.diff(t).min()/1000.,maximum=np.diff(t).max()/1000.,
                  opening=opening,shorter=(width<3000).sum(),longer=(width>3000).sum(),min_width=width.min(),max_width=width.max(),
                  gap3=np.diff(t[y<3]).max()/1000.,support=(x.shape[1]-t[-1])/1000.)
            out.append(dict(**diag,**saved,**protocol(y,4),**{'three_'+k:v for k,v in protocol(y[y<3],3).items()}))
    pd.DataFrame(out).to_csv(folder/f'Tava-{p:02}.csv',index=False)
    return len(out)

def finish(base,key,folder,dest):
    check_meta(base,key)
    t=pd.concat([pd.read_csv(f) for f in sorted(folder.glob(key+'-*.csv'))],ignore_index=True)
    assert len(t)==t.file.nunique()=={'Tava':48,'ShinA':87,'Vagaja':26}[key]
    seen=set();n=0
    for r in t.itertuples():
        f=folder/r.file
        assert sha(f)==r.sha256 and f.stat().st_size==r.bytes
        with np.load(f) as v:
            n+=len(v['y']);seen.update(v['digest'])
            assert len(v['y'])==r.n==len(v['pre'])==len(v['task'])
    if len(seen)!=n:raise ValueError('Duplicate windows')
    if key=='Tava':assert t.source_digest.is_unique
    t.to_csv(folder/'receipts.csv',index=False)
    agg=dict(runs=('n','size'),people=('person','nunique'),trials=('n','sum'),groups=('groups','sum'),
            bad=('invalid','sum'),templates=('word','nunique'),mapped=('mapped','sum'),min_gap=('minimum','min'),
            max_gap=('maximum','max'),after=('support','min'))
    if key=='Tava':agg.update(shorter=('shorter','sum'),longer=('longer','sum'),min_width=('min_width','min'),max_width=('max_width','max'),kept=('three_n','sum'),kept_groups=('three_groups','sum'),
              bad3=('three_invalid','sum'),templates3=('three_word','nunique'),max3=('gap3','max'))
    summary=t.groupby('day').agg(**agg)
    dest.mkdir(exist_ok=True,parents=True)
    summary.to_csv(dest/(key+'_source.csv'));print(summary.to_string(),n,'unique')
if __name__=='__main__':
    base=Path(sys.argv[1]);key=sys.argv[2];folder=Path(sys.argv[3])
    folder.mkdir(exist_ok=True,parents=True)
    if sys.argv[4]=='finish':finish(base,key,folder,Path(sys.argv[5]))
    else:
        from long_interval import shin,vr
        reader={'Tava':tava,'ShinA':shin,'Vagaja':vr}[key]
        print(key,sum(reader(base,p,folder) for p in map(int,sys.argv[4:])),'source runs')
