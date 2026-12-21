"""S164-166. Two primary imagery protocols with well separated pairs."""
from pathlib import Path
import re,json,sys
import pandas as pd
import numpy as np
from scipy.io import loadmat
from extra_signal import epochs,covariances,protocol
from external_signals import write
from multisite_source import ROOT,sha
from wide_source import filtering

def resolve(base,key,p):
    code=f'{key}-{p:02}'
    ref=pd.read_csv(ROOT/'catalog'/('source_'+key+'.csv'))
    v,=ref[ref.dataset==code].itertuples()
    f=base/code/v.file
    assert 'sha256:'+sha(f)==v.identity and f.stat().st_size==v.bytes
    return f,base/(key+'-Meta'),Path(v.file)

def validate(meta,x,fs,t,y,names):
    single=lambda tail:next(meta.glob('*_'+tail))
    a=pd.read_csv(single('events.tsv'),sep='\t',encoding='utf-8-sig')
    np.testing.assert_array_equal(a['sample'],t)
    np.testing.assert_allclose(a.onset,t/fs,atol=1.e-8,rtol=0)
    np.testing.assert_array_equal(a.value,y+1)
    np.testing.assert_array_equal(a.trial_type,np.array(['left_hand','right_hand'])[y])
    hdr=json.loads(single('eeg.json').read_text(encoding='utf-8-sig'))
    assert hdr['SamplingFrequency']==fs
    listed=pd.read_csv(single('channels.tsv'),sep='\t',encoding='utf-8-sig')
    np.testing.assert_array_equal(listed.name,names)
    assert set(listed.type)=={'EEG'} and set(listed.sampling_frequency)=={fs}
    assert t[0]>=fs and np.all(np.diff(t)>=21*fs)
    support=(x.shape[1]-t[-1])/fs
    if support<10:raise ValueError('Short final interval')
    return dict(mapped=1,support=support,first=t[0]/fs,minimum=np.diff(t).min()/fs,maximum=np.diff(t).max()/fs,
                length=x.shape[-1],duration_discrepancy=support-(hdr['RecordingDuration']-t[-1]/fs))

def aux_features(q):
    """Time-domain controls with native sensor values, no EEG mixing."""
    if not np.isfinite(q).all():raise ValueError('auxiliary channels')
    return np.concatenate([np.log1p(np.std(q,axis=-1)),np.log1p(np.std(np.diff(q,axis=-1),axis=-1))],axis=1)

def window(x,aux,fs,t):
    z=epochs(x,fs,t,[('pause',11.,12.)])
    def clip(data,start,end,n):
        idx=t[:n,None]+np.arange(round(start*fs),round(end*fs))
        assert 0<=idx.min() and idx.max()<data.shape[1]
        return data[:,idx].transpose(1,0,2).astype(float)
    full=filtering(filtering(clip(x,-1.,8.,len(t)),fs,(1.,40.)),fs,(8.,30.))
    z['late']=covariances(full[:,:,7*fs:])
    # Numerically test prefix equivalence on actual signals.
    np.testing.assert_allclose(z['task'],covariances(full[:,:,fs+fs//2:3*fs+fs//2]),rtol=1.e-8,atol=1.e-12)
    for k,start,end in [('task',.5,2.5),('pre',-1,0),('late',6,8),('pause',11,12)]:
        z['aux_'+k]=aux_features(clip(aux,start,end,len(t)-int(k=='pause')))
    return z

def shin(base,p,folder):
    f,q,rel=resolve(base,'ShinA',p)
    cnt=loadmat(f,simplify_cells=True)['cnt']
    mrk=loadmat(q/rel.with_name('mrk.mat'),simplify_cells=True)['mrk']
    assert len(mrk)==len(cnt)==6
    out=[]
    for d in [0,2,4]:
        where=q/f'sub-{p}/ses-{d}imagery/eeg'
        m=mrk[d];u=cnt[d];fs=200
        assert u['fs']==fs and u['title']=='MI' and u['yUnit']=='uV'
        assert u['x'].shape==(u['T'],32)
        names=np.asarray(u['clab'],str)
        np.testing.assert_array_equal(names[30:],['VEOG','HEOG'])
        ms=np.asarray(m['time'],float);t=np.ceil(ms/5).astype(int)-1
        code=m['event']['desc'].astype(int)
        assert len(code)==20 and set(code)=={16,32}
        y=code//16-1
        np.testing.assert_array_equal(m['y'],np.eye(2)[y].T)
        x=u['x'][:,:30].T.astype(float)
        bounds=validate(where,x,fs,t,y,names[:30])
        v=window(x,u['x'][:,30:].T,fs,t)
        v.update(y=y,cue=t,fs=fs,names=names,ms=ms)
        a=write(folder,f'ShinA-{p:02}-{d}',v)
        out.append(dict(person=p,day=d,lag_min=np.min(ms-5*t),lag_max=np.max(ms-5*t),
                        **bounds,**a,**protocol(y,2)))
    pd.DataFrame(out).to_csv(folder/f'ShinA-{p:02}.csv',index=False)
    return len(out)

def vr(base,p,folder):
    f,q,rel=resolve(base,'Vagaja',p)
    hdr=(q/rel.with_suffix('.vhdr')).read_text(encoding='utf-8-sig')
    for key in ['DataOrientation=MULTIPLEXED','NumberOfChannels=38','SamplingInterval=2000',
                'DataFormat=BINARY','BinaryFormat=IEEE_FLOAT_32']:assert key in hdr.splitlines()
    leads=re.findall(r'^Ch([0-9]+)=(.+?),,([0-9.]+),([^\n]+)',hdr,re.M)
    assert [int(a[0]) for a in leads]==list(range(1,39))
    names=np.array([a[1] for a in leads])
    np.testing.assert_array_equal(names[32:],['EMGL','EMGR','Temp','x_dir','y_dir','z_dir'])
    scale=np.array([float(a[2]) for a in leads])
    np.testing.assert_array_equal(scale,np.repeat([.0406901,1.07288,1.],[32,3,3]))
    assert [x[3] for x in leads]==['µV']*35+['mg']*3
    marks=(q/rel.with_suffix('.vmrk')).read_text(encoding='utf-8-sig')
    v=np.array(re.findall(r'Stimulus,S\s*(\d+),(\d+),',marks),int)
    ix=np.flatnonzero(np.isin(v[:,0],[7,8]))
    assert len(ix)==40 and (v[ix+1,0]==9).all() and (v[ix+2,0]==10).all()
    assert np.array_equal(v[ix-1,0],np.full(40,5))
    assert (v[ix[::2]-3,0]==3).all() and (v[ix[::2]-4,0]==2).all()
    assert (v[ix[1::2]-3,0]==10).all()
    start=v[ix,1]-1;stop=v[ix+2,1]-1;y=v[ix,0]-7;fs=500
    x=np.memmap(f,mode='r',dtype='<f4').reshape(-1,38).T.astype(float)*scale[:,None]
    bounds=validate(q/f'sub-{p}/ses-0/eeg',x,fs,start,y,names[:32])
    z=window(x[:32],x[32:],fs,start)
    z.update(y=y,cue=start,fs=fs,names=names,stop=stop,marker=v)
    saved=write(folder,f'Vagaja-{p:02}-1',z)
    values=dict(person=p,day=1,end_min=np.min(stop-start)/fs,end_max=np.max(stop-start)/fs,**bounds,**saved,**protocol(y,2))
    pd.DataFrame([values]).to_csv(folder/f'Vagaja-{p:02}.csv',index=False)
    return 1
