"""S145. Original HGD EDF. Verify labels, sampling, continuity and physic readings.

Use only the named central EEG sensors. Group boundaries fixed by file offset.
"""
from pathlib import Path
import sys,re,hashlib
import numpy as np
import pandas as pd
import pyedflib
from multisite_source import WIDE,ROOT,columns,sha
from mi_four import bands
from hgd_acquire import events
NAMES=['right_hand','left_hand','rest','feet']
BIDS=['feet','left_hand','rest','right_hand']

def rows(f,p,split):
    name=events(p,split)
    path=f/'metadata'/name
    ref=pd.read_csv(ROOT/'catalog/hgd_metadata.csv').set_index('file').loc[name]
    if sha(path)!=ref.sha256 or path.stat().st_size!=ref.bytes:raise ValueError('Event verification failed')
    z=pd.read_csv(path,sep='\t')
    assert set(z.trial_type)==set(NAMES)
    np.testing.assert_array_equal(np.array(BIDS)[z.value.to_numpy()-1],z.trial_type.to_numpy())
    return z

def direct(path):
    with path.open('rb') as s:
        h=s.read(256);width=int(h[184:192]);a=s.read(width-256)
    nc=int(h[252:256]);count=int(h[236:244])
    assert h[:8].strip()==b'0' and h[192:197]==b'EDF+C' and int(h[244:252])==1
    assert width==(nc+1)*256 and nc==134
    def extract(offset,size,dtype=str):
        return np.array([a[offset*nc+j*size:offset*nc+(j+1)*size].strip().decode() for j in range(nc)]).astype(dtype)
    channels=extract(0,16)
    assert channels[-1]=='EDF Annotations'
    eeg=[k.removeprefix('EEG ').upper() for k in channels[:-1]]
    assert sum(k.startswith('EEG ') for k in channels)==128
    lead=np.array(columns(eeg,WIDE))
    assert all(channels[i].startswith('EEG ') for i in lead)
    assert set(extract(96,8)[lead])=={'uV'}
    physlo,physhi,diglo,dighi=[extract(i,8,float)[lead] for i in (104,112,120,128)]
    assert np.all(physhi>physlo) and np.all(dighi>diglo)
    samples=extract(216,8,int);fs=500
    assert set(samples[:-1])=={fs}
    assert width+2*sum(samples)*count==path.stat().st_size
    data=np.memmap(path,dtype='<i2',mode='r',offset=width,shape=(count,sum(samples)))
    ev=[];number=fs*(nc-1)
    for i,raw in enumerate(data[:,number:]):
        tags=raw.tobytes().rstrip(b'\x00').split(b'\x00')
        if not re.fullmatch(rb'\+[0-9.]+\x14\x14',tags[0]) or float(tags[0][:-2])!=i:raise ValueError('Clock gap')
        for tag in tags[1:]:
            m=re.fullmatch(rb'\+([0-9.]+)\x15([0-9.]+)\x14([a-z_]+)\x14',tag)
            if not m:raise ValueError('Unparsed annotation '+repr(tag[:80]))
            ev.append((float(m[1]),float(m[2]),m[3].decode()))
    x=np.stack([data[:,j*fs:(j+1)*fs].reshape(-1) for j in lead])
    levels=(x==diglo[:,None])|(x==dighi[:,None])
    scale=(physhi-physlo)/(dighi-diglo)
    rate=float(levels.mean())
    v=x*scale[:,None]+(physlo-scale*diglo)[:,None]
    del data
    with pyedflib.EdfReader(str(path)) as g:
        time,duration,task=g.readAnnotations()
        np.testing.assert_array_equal(task,[a[2] for a in ev])
        np.testing.assert_allclose(time,[a[0] for a in ev],atol=1.e-8,rtol=0)
        np.testing.assert_allclose(duration,[a[1] for a in ev],atol=1.e-8,rtol=0)
        assert set(g.getSampleFrequencies())=={fs}
        err=0
        for j,k in enumerate(lead):
            assert g.getLabel(int(k))==channels[k]
            np.testing.assert_array_equal(g.readSignal(int(k),digital=True),x[j])
            err=max(err,np.max(abs(g.readSignal(int(k))-v[j])))
        if err>1.e-8:raise ArithmeticError('Physical conversion')
    return v,levels,fs,time,duration,task,err

def extract(root,p,split):
    file=f'{split}/{p}.edf';code=f'HGD-{p:02}'
    path=root/'raw'/code/file
    rec=pd.read_csv(ROOT/'catalog/source_HGD.csv').set_index('file').loc[file]
    if sha(path)!=rec.identity.split(':')[1] or path.stat().st_size!=rec.bytes:raise ValueError('Original hash')
    e=rows(root,p,split)
    x,sat,fs,t,u,c,err=direct(path)
    np.testing.assert_array_equal(e.trial_type,c)
    np.testing.assert_allclose(u,4.,rtol=0,atol=1.e-6)
    np.testing.assert_allclose(e.duration,u,rtol=0,atol=1.e-6)
    time=np.rint(t*fs).astype(int)
    np.testing.assert_array_equal(e['sample'],time)
    np.testing.assert_allclose(e.onset,time/fs,atol=1.e-6,rtol=0)
    y=np.array([NAMES.index(a) for a in c]);n=len(y)
    assert np.diff(time).min()>=5*fs
    idx=time[:,None]+np.arange(-fs,4*fs)
    assert idx.min()>=0 and idx.max()<x.shape[1]
    v=x[:,idx].transpose(1,0,2)
    flagged=sat[:,idx].any((0,2));rails=int(sat.sum())
    del x,sat
    assert np.isfinite(v).all()
    digests=[hashlib.sha256(b.astype('<f8',copy=False).tobytes()).hexdigest() for b in v]
    mats=bands(v,fs,fs)
    h=n//4;r=(n-1)//4
    aligned=(np.sort(y[:4*h].reshape(-1,4),axis=1)==np.arange(4)).all(1)
    rotated=(np.sort(y[1:1+4*r].reshape(-1,4),axis=1)==np.arange(4)).all(1)
    quality=dict(person=p,split=split,recordings=1,events=n,unique=len(set(digests)),
       packets=h,complete=aligned.sum(),bad=h-aligned.sum(),tail=n%4,offset=r,rotated=rotated.sum(),
       min_spacing=np.diff(time).min()/fs,rate=fs,saturated_samples=rails,flagged=flagged.sum(),
       max_conversion_error=err,max_clock_error=np.max(abs(t-time/fs)),contents=rec.bytes)
    return dict(y=y,sample=time,digest=np.array(digests),flag=flagged,
                split=np.repeat(split,n),index=np.arange(n),**mats),quality

def unit(root,p):
    folder=root/'HGD';folder.mkdir(exist_ok=True)
    a,x=extract(root,p,'train');b,z=extract(root,p,'test')
    out={k:np.concatenate([a[k],b[k]]) for k in a}
    if len(set(out['digest']))!=len(out['y']):raise ValueError('Repeated epoch')
    f=folder/f'HGD-{p:02}.npz'
    np.savez_compressed(f,**out)
    with np.load(f,allow_pickle=False) as r:
        for k in out:np.testing.assert_array_equal(out[k],r[k])
    pd.DataFrame([x,z]).to_csv(folder/f'qc-{p:02}.csv',index=False)
    print('checked',p,x['events'],z['events'],x['bad'],z['bad'],max(x['max_clock_error'],z['max_clock_error']))

def finish(root,dest):
    folder=root/'HGD';dest.mkdir(parents=True,exist_ok=True)
    rec=[];qc=[];seen=set()
    for p in range(1,15):
        f=folder/f'HGD-{p:02}.npz'
        with np.load(f,allow_pickle=False) as u:
            for h in u['digest']:
                if h in seen:raise ValueError('Repeated epoch')
                seen.add(h)
        rec.append(dict(dataset='HGD',person=p,file=f.name,bytes=f.stat().st_size,sha256=sha(f)))
        qc.append(pd.read_csv(folder/f'qc-{p:02}.csv'))
    pd.DataFrame(rec).to_csv(folder/'receipts.csv',index=False)
    q=pd.concat(qc)
    assert len(seen)==q.events.sum()
    s=q.groupby('split')
    r=s[['recordings','events','unique','packets','complete','bad','tail','offset','rotated','saturated_samples','flagged','contents']].sum()
    r['bad_files']=s.bad.apply(lambda t:(t!=0).sum());r['min_spacing']=s.min_spacing.min()
    r['max_clock_error']=s.max_clock_error.max();r['max_conversion_error']=s.max_conversion_error.max()
    r.to_csv(dest/'source.csv');print(r.to_string())

if __name__=='__main__':
    if sys.argv[2]=='finish':finish(Path(sys.argv[1]),Path(sys.argv[3]))
    else:unit(Path(sys.argv[1]),int(sys.argv[2]))
