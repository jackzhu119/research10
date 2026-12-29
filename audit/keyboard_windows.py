"""S623-624. Release checks, local features, private labels and independent time audit.
The outcome view is kept separate and is never an input to ERP inference.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter,sosfiltfilt
from keyboard_sources import BASE,source_eye,source_won,checked,EYE,WON,wonpath,check
from rotation_decomposition import save
from zheng_source import decode
from likelihood_inputs import remove_constant

KEYS='ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789_'
SITES='FZ CZ CP1 CP2 P3 PZ PO4 O1'.split()
K=BASE/'s623views'
Z=BASE/'s624views'
GUARD=BASE/'s626windows'
PILOT={'eye':1,'won':4}
GRID=np.vstack((np.arange(36)[None,:]//6==np.arange(6)[:,None],
                np.arange(36)[None,:]%6==np.arange(6)[:,None])).astype('u1')


def key_numbers(s):
    return np.array([KEYS.index(c)for c in s],dtype='u1')


def join(s,i,v):
    return f'{s}_{i:03d}_{v:02d}.npz'


def digest(f):
    with f.open('rb')as z:return hashlib.file_digest(z,'sha256').hexdigest()


def eeg8(x,t,fs):
    """Identical to S605 including two centering operations; direct validation."""
    q=(np.arange(13)*fs+19)//20
    assert np.isfinite(x).all() and t.min()>=0 and t.max()+q[-1]<=len(x)
    assert np.all(t[1:,0]>=t[:-1,-1]+q[-1])
    assert np.all(np.diff(t,axis=1)>0)
    b=np.stack([x[t[:,:,None]+np.arange(a,c)].mean(2,dtype=float)
                for a,c in zip(q,q[1:])],axis=2)
    ref=np.stack([np.mean(x[t[0,0]+a:t[0,0]+c],axis=0,dtype=float)
                 for a,c in zip(q,q[1:])])
    np.testing.assert_allclose(b[0,0],ref,rtol=1e-12,atol=1e-9)
    return remove_constant(b)


def won_replay(x,t):
    """Offline SWLDA-compatible path, whole runs filtered independently.
    No use of the filtered view for the pre-specified local analysis.
    """
    x=x.astype(float)
    sos=butter(4,(.5,10),btype='bandpass',fs=512,output='sos')
    y=sosfiltfilt(sos,x-x.mean(0),axis=0,padlen=24)
    assert t.min()>=103 and t.max()+307<=len(y)
    base=y[t[:,:,None]+np.arange(-103,0)].mean(2)
    out=np.stack([y[t[:,:,None]+np.arange(24*j,24*j+24)].mean(2)-base
                  for j in range(12)],axis=2)
    direct=(y[t[0,0]:t[0,0]+307]-y[t[0,0]-103:t[0,0]].mean(0))
    np.testing.assert_allclose(direct[:288].reshape(12,24,32).mean(1),out[0,0],atol=1e-10)
    return out.reshape(*t.shape,384)


def manual(f,keep):
    with f.open('rb')as z:
        h=z.read(256)
        assert h[:8]==b'\xffBIOSEMI' and h[192:197]==b'BDF+C' and float(h[244:252])==1
        n=int(h[236:244]);C=int(h[252:]);size=int(h[184:192])
        def col(k,F=str):return np.array([F(z.read(k).decode('ascii').strip())for _ in range(C)])
        names=col(16);col(80);unit=col(8)
        lo=col(8,float);hi=col(8,float);a=col(8,int);b=col(8,int)
        col(80);length=col(8,int);col(32)
        assert z.tell()==size==256*(C+1) and C==67
        assert (length[:66]==1000).all()and names[66]=='BDF Annotations'
        assert (unit[:65]=='uV').all()and (b>a).all()and (hi>lo).all()
        scale=(hi-lo)/(b-a);base=lo-a*scale
    if f.stat().st_size!=size+3*n*length.sum():raise ValueError('BDF shape')
    mm=np.memmap(f,mode='r',dtype='u1',offset=size,shape=(n,length.sum(),3))
    for j in keep:
        d=decode(mm[:,j*1000:(j+1)*1000]).ravel()
        yield names[j],d,d*scale[j]+base[j]


def read_bdf(f,c):
    import pyedflib
    with pyedflib.EdfReader(str(f))as q:
        names=q.getSignalLabels()
        assert names==c.name.tolist()[:66]and len(names)==66
        keep=[[a.upper()for a in names].index(s)for s in SITES]+[names.index('Trig')]
        assert all(c.type.iloc[j]=='EEG' for j in keep[:-1])
        assert q.getNSamples().min()==q.getNSamples().max()
        assert all(q.getSampleFrequency(j)==1000 for j in keep)
        obs=np.stack([q.readSignal(j)for j in keep],axis=1)
        for k,(s,d,x)in enumerate(manual(f,keep)):
            assert s==names[keep[k]]
            np.testing.assert_array_equal(d,q.readSignal(keep[k],digital=True))
            np.testing.assert_allclose(x,obs[:,k],atol=1.e-7,rtol=1.e-10)
    return obs[:,:-1],np.rint(obs[:,-1]).astype(int)


def check_exposure(t,a,y,m,truth):
    assert a.shape==(*t.shape,36) and np.all(a.sum(2)==6)
    assert np.all(a.sum(1)==m)and t.shape==truth.shape
    np.testing.assert_array_equal(a[np.arange(len(y)),:,y],truth)
    assert np.all(truth.sum(1)==m)
    return int(sum(len(np.unique(b.T,axis=0))<36 for b in a))


def write(s,i,v,d,x,t,a,r,train,y,online=None,codes=None,extra=None):
    k=join(s,i,v)
    assert np.array_equal(train,train.astype(bool))and len(train)==len(a)
    data=dict(local=x,design=a,trial=r,train=train,calibration=y[train])
    if codes is not None:data['codes']=codes
    save(d/'input'/k,**data)
    if extra is not None:save(d/'secondary'/k,features=extra)
    if not (~train).any():return
    out={'answer':y[~train]}
    if online is not None:out['observed']=online[~train]
    save(d/'scoring'/k,**out)


def eye(i,v,rows):
    files={a['kind']:EYE/a['dataset']/a['file']for a in rows}
    stamps={a['kind']:checked(files[a['kind']],a)for a in rows}
    g=pd.read_table(files['events.tsv'],keep_default_na=False)
    c=pd.read_table(files['channels.tsv'],keep_default_na=False)
    x,z=read_bdf(files['eeg.bdf'],c)
    assert np.isfinite(x).all()
    np.testing.assert_allclose(g.onset*1000,g['sample'],atol=1e-6,rtol=0)
    u=g[g.trigger_code.ne('n/a')]
    mark=u['sample'].astype(int).to_numpy()
    raw=np.flatnonzero(z)
    match=len(set(zip(raw,z[raw]))&set(zip(mark,u.trigger_code.astype(int))))
    q=g[g.trial_type.isin(['flash_target','flash_nontarget'])].copy()
    q['n']=q.trial.astype(int)
    r=q.n.unique()
    assert len(q)==18*len(r)and np.all(q.n.values.reshape(-1,18)==r[:,None])
    assert q.groupby('n').target_symbol.nunique().eq(1).all()
    assert np.array_equal(r,np.arange(2 if(i,v)==(8,1)else 1,51))
    y=key_numbers(q.target_symbol.values[::18])
    a=np.zeros((len(q),36),'u1')
    for k,w in enumerate(q.flashed_symbols):
        assert len(w.split())==6
        a[k,key_numbers(w.split())]=1
    a=a.reshape(len(r),18,36)
    t=q['sample'].to_numpy().reshape(-1,18)
    roles=q.trial_type.eq('flash_target').to_numpy().reshape(-1,18)
    aliases=check_exposure(t,a,y,3,roles)
    xx=eeg8(x,t,1000)
    train=(v==1)&(r<=20)
    write('eye',i,v,K,xx,t,a,r,train,y)
    if v==1:timepack('eye',i,v,x[:,5],t[~train],600)
    return dict(i=int(i),visit=int(v),samples=len(x),n=len(r),training=int(train.sum()),
                aliases=aliases,triggers=len(raw),listed=len(mark),matched=match,
                log_only=int((r>40).sum()),min_inter_command=int((t[1:,0]-t[:-1,-1]).min()),stamps=stamps)


def timepack(s,i,v,x,t,n):
    a=x[t.ravel()[:,None]+np.arange(n)]
    k=join(s,i,v)
    save(GUARD/'native'/k,wave=a)
    save(GUARD/'timing'/k,tick=t)


def won(i,v,rows):
    files={a['kind']:wonpath(a)for a in rows}
    for a in rows:check(a,files[a['kind']].read_bytes())
    stamps={k:digest(f)for k,f in files.items()}
    q=loadmat(files['eeg.set'],simplify_cells=True)
    assert q['data']==files['eeg.fdt'].name
    assert q['srate']==512 and q['nbchan']==32 and q['trials']==1
    c=pd.read_table(files['channels.tsv'],keep_default_na=False)
    names=[o['labels']for o in q['chanlocs']]
    assert c.name.tolist()==names
    keep=[[a.upper()for a in names].index(s)for s in SITES]
    x=np.fromfile(files['eeg.fdt'],dtype='<f4').reshape(-1,32)
    assert np.isfinite(x).all()and len(x)==q['pnts']
    np.testing.assert_allclose(q['times'],np.arange(len(x))*1000/512,rtol=1e-10,atol=1e-6)
    seq=q['event_sequence'];roles=q['event_target']
    assert len(x)==len(seq)==len(roles)
    u=np.flatnonzero(seq)
    np.testing.assert_array_equal(u,np.flatnonzero(roles))
    for field in ['event','urevent']:
        np.testing.assert_array_equal([e['latency']-1 for e in q[field]],u)
        np.testing.assert_array_equal([e['type']for e in q[field]],roles[u])
    assert np.isin(roles[u],[1,2]).all()
    rows=q['eventID']
    assert rows.shape==(15,2)and rows[1,1]=='target'and rows[2,1]=='non-target'
    for j in range(12):
        assert rows[j+3,0].startswith(f'event_sequence: {j+1} (')
        assert rows[j+3,1].endswith('row'if j<6 else 'column')
    z=seq[u].reshape(-1,15,12)
    assert (np.sort(z,axis=2)==np.arange(1,13)).all()
    t=u.reshape(-1,180)
    assert np.all(np.diff(t,axis=1)==96)
    assert len(t)==(5 if v<8 else 7)
    y=key_numbers(q['text_to_spell'])
    online=key_numbers(q['text_result'])if v>=8 else None
    if v>=8:
        assert len(online)==len(y)
        np.testing.assert_allclose(np.mean(online==y),q['online_acc'],atol=1e-7,rtol=0)
    codes=seq[u].reshape(-1,180)-1
    a=GRID[codes]
    aliases=check_exposure(t,a,y,30,(roles[u]==1).reshape(-1,180))
    train=np.full(len(t),v<8,bool)
    local=eeg8(x[:,keep],t,512)
    extra=won_replay(x,t)
    write('won',i,v,Z,local,t,a,np.arange(1,len(t)+1),train,y,online,codes,extra)
    if v>=8:timepack('won',i,v,x[:,keep[5]],t,308)
    return dict(i=int(i),visit=int(v),samples=len(x),n=len(t),training=int(train.sum()),
                aliases=aliases,triggers=len(u),listed=len(q['event']),matched=len(u),
                min_inter_command=int((t[1:,0]-t[:-1,-1]).min()),stamps=stamps)


def process(s,lo,hi):
    table,reader,d=(source_eye(),eye,K)if s=='eye'else(source_won()[1],won,Z)
    assert s in ('eye','won')
    for (i,v),u in table[table.i.between(lo,hi)].groupby(['i','visit']):
        k=join(s,i,v)
        meta=d/'meta'/(k+'.json')
        if not meta.exists():
            print('process',s,i,v,flush=True)
            q=reader(int(i),int(v),u.to_dict(orient='records'))
            meta.parent.mkdir(exist_ok=True,parents=True)
            meta.write_text(json.dumps(q,sort_keys=True))
    print('validated',s,lo,hi,flush=True)


if __name__=='__main__':
    mode,span=sys.argv[1:]
    process(mode,*map(int,span.split('-')))
