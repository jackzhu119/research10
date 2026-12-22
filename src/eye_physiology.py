"""S217 raw EEG support, timing verification, and training features. No test-label fitting."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib,sys
import pyedflib
from pause_transfer import LEADS,anatomical,models,prior
from external_signals import epochs,write
from external_sources import checked
from multisite_source import columns,ROOT,sha
from mi_four import bands,covs
from wide_source import filtering

EXTRA='FP1 FP2 AF3 AF4 F7 F8 F5 F6 T7 T8 TP7 TP8 P5 P6 P1 P2 HEO M1 M2'.split()
CH=LEADS+EXTRA
LEVELS=['pre','early','mid','late','legacy','last','off','cue5','off2']
ROIS=['legacy','central','front','temple','parietal','fp','aux']
def bipolar(data):
    def c(name):return data[:,CH.index(name)]
    def lap(ch,neighbors):return c(ch)-data[:,columns(CH,neighbors.split())].mean(1)
    def pair(l,r):return np.stack([l,r],axis=1)
    return np.stack([pair(lap('C3','FC3 C1 C5 CP3'),lap('C4','FC4 C2 C6 CP4')),
           pair(lap('C3','C1 C5 CP3'),lap('C4','C2 C6 CP4')),
           pair(c('F7')-c('F5'),c('F8')-c('F6')),
           pair(c('T7')-c('TP7'),c('T8')-c('TP8')),
           pair(c('P5')-c('P1'),c('P6')-c('P2')),
           pair(c('FP1')-c('AF3'),c('FP2')-c('AF4')),
           pair(c('M1'),c('M2'))],axis=1)

def times(z):
    cue=z['cue'];off=z['off'];trigger=z['legacy']
    if not ((trigger<cue).all() and (cue+4000<=off).all() and (off[:-1]+1000<=trigger[1:]).all()
        and (off[:-1]+2000<=cue[1:]).all() and (cue[:-1]+6000<=cue[1:]).all()):raise ValueError('overlap')
    return [cue-1000,cue+500,cue+1500,cue+2500,trigger+5000,off-1000,off,cue+5000,off+1000]

def take(raw,start,length=1000):
    if start.min()<0 or start.max()+length>raw.shape[1]:raise ValueError('incomplete')
    return raw[:,start[:,None]+np.arange(length)].transpose(1,0,2)

def raw_bdf(p,z):
    with pyedflib.EdfReader(str(p)) as f:
        assert set(f.getSampleFrequencies())=={1000}
        names=[n.upper() for n in f.getSignalLabels()]
        assert len(names)==len(set(names))==66
        indices=columns(names,CH)
        m=f.readSignal(names.index('TRIG'))
        onset=np.flatnonzero(m>.5)
        np.testing.assert_array_equal(onset,z['legacy'])
        np.testing.assert_allclose(m[onset],z['y']+1,rtol=0,atol=.001)
        tm,dur,description=f.readAnnotations()
        mask=np.isin(description,['left_hand','right_hand'])
        np.testing.assert_array_equal(np.rint(tm[mask]*1000).astype(int),onset)
        np.testing.assert_array_equal(description[mask],np.where(z['y']==1,'right_hand','left_hand'))
        np.testing.assert_allclose(dur[mask],4.,rtol=0,atol=1.e-7)
        assert {f.getPhysicalDimension(k) for k in indices}=={'uV'}
        raw=np.stack([f.readSignal(k) for k in indices])
        if not (np.isfinite(raw).all() and (np.ptp(raw[:len(LEADS)],1)>0).all()):raise ValueError('invalid signal')
        rail=np.array([((x<=f.getPhysicalMinimum(k)+1.e-10)|(x>=f.getPhysicalMaximum(k)-1.e-10)).sum() for x,k in zip(raw,indices)])
    return raw,rail

def features(raw,z,bank):
    y=z['y'];cue=z['cue'];off=z['off']
    spectrum=[];frozen=[];old=[]
    for start in times(z):
        q=take(raw,start)
        a=anatomical(q[:,:len(LEADS)],1000)[:,0]
        b=bipolar(q)
        hat=np.fft.rfft((b-b.mean(-1,keepdims=True))*np.hanning(1001)[:-1],axis=-1)
        ps=np.log(np.square(np.abs(hat[:,0,:,13:31])).sum(-1))
        np.testing.assert_allclose(a,ps[:,1]-ps[:,0],rtol=0,atol=1.e-9)
        h=covs(filtering(q[:,:14],1000,(8.,30.)))
        frozen.append(prior(h,bank).mean(0))
        spectrum.append(hat[...,8:45].astype(np.complex64));old.append(a)
    c=take(raw[:14],cue-1000,4000)
    digest=[hashlib.sha256(q.copy(order='C').tobytes()).hexdigest() for q in c]
    out=dict(y=y,levels=np.array(LEVELS),rois=np.array(ROIS),channels=np.array(CH),
        beta=np.stack(old,1),hgd=np.stack(frozen,1),spectrum=np.stack(spectrum,1),
        digest=np.array(digest),**bands(c,1000,1000))
    # Preceding second and 4 s of directional cue, or last second and following 2 s.
    for name,t,n in [('onset',cue,50),('offset',off,30)]:
        a=take(raw,t-1000,n*100)
        b=a.reshape(len(y),len(CH),n,100)
        out[name+'_uv']=b.mean(-1).astype(np.float32)
        out[name+'_sd']=b.std(-1).astype(np.float32)
    return out

def one(job):
    root,where,dst,row=job
    p=where/row['dataset']/row['file']
    checked(p,row)
    task=row['dataset'][3:5];i=int(row['dataset'][-2:]);d=int(p.parent.name[-2:])
    stem=f'{task}-{i:02}-{d}'
    with np.load(root/'s216'/(stem+'.npz')) as a:z=dict(a)
    raw,rail=raw_bdf(p,z)
    bank=models(root/'model148')
    out=features(raw,z,bank)
    w=epochs(raw[:len(LEADS)],z['y'],z['legacy'],1000,5)
    np.testing.assert_array_equal(w['contrast'][:,-1,0],out['beta'][:,4])
    np.testing.assert_allclose(prior(w['delay'],bank).mean(0),out['hgd'][:,4],rtol=0,atol=1.e-11)
    if task=='ME':
        b=root/'new/EyeMEInputs'
        k=f'EyeME-{i:02}-{d}-0.npz'
        assert sha(b/k)==pd.read_csv(b/'receipts.csv').set_index('file').loc[k,'sha256']
        with np.load(b/k) as check:
            for name,a in w.items():np.testing.assert_array_equal(a,check[name])
    out.update({'old_'+name:w[name] for name in ['pre','task','digest','contrast']})
    out.update(rails=rail)
    t=write(dst,stem,out)
    return dict(task=task,person=i,day=d,n=len(z['y']),bdf_minus_rows=raw.shape[1]-int(z['nrow']),
         missing_time=int(z['nrow']-z['recorded']),rails=int(rail[:len(LEADS)].sum()),aux_rails=int(rail[len(LEADS):].sum()),
         flat_aux=int((np.ptp(raw[len(LEADS):],1)==0).sum()),**t)
def extract(root,where,dst,task,lo,hi,n=3):
    dst.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(ROOT/'catalog/source_Eye216.csv')
    keys=[f'Eye{task}-{i:02}' for i in range(lo,hi+1)]
    b=table[table.dataset.isin(keys)]
    assert set(keys)==set(b.dataset)
    with ProcessPoolExecutor(n) as pool:t=pd.DataFrame(pool.map(one,[(root,where,dst,r) for r in b.to_dict('records')]))
    t.to_csv(dst/f'check-{task}-{lo:02}-{hi:02}.csv',index=False)
    print(task,lo,hi,len(t),t.n.sum(),t.bytes.sum(),t.rails.sum(),t.flat_aux.sum(),t.bdf_minus_rows.min(),t.bdf_minus_rows.max())
def finish(dst,out):
    a=pd.concat([pd.read_csv(x) for x in sorted(dst.glob('check-*.csv'))]).reset_index(drop=True)
    assert len(a)==a.file.nunique()==126
    hashes=set()
    for v in a.itertuples():
        p=dst/v.file;assert sha(p)==v.sha256 and p.stat().st_size==v.bytes
        with np.load(p) as d:
            assert all(np.isfinite(d[k]).all() for k in d.files if d[k].dtype.kind not in 'US')
            assert len(d['y'])==v.n
            for key in ['digest','old_digest']:hashes.update(d[key])
    assert len(hashes)==2*a.n.sum()
    a.to_csv(dst/'receipts.csv',index=False)
    out.mkdir(exist_ok=True,parents=True)
    tab=a.groupby('task').agg(people=('person','nunique'),runs=('file','size'),events=('n','sum'),
        padded_time_rows=('missing_time','sum'),min_BDF_minus_rows=('bdf_minus_rows','min'),
        max_BDF_minus_rows=('bdf_minus_rows','max'),central_rails=('rails','sum'),
        additional_rails=('aux_rails','sum'),flat_aux=('flat_aux','sum'))
    tab.to_csv(out/'support.csv');print(tab.to_string())
if __name__=='__main__':
    if sys.argv[1]=='finish':finish(*map(Path,sys.argv[2:4]))
    else:extract(*map(Path,sys.argv[1:4]),sys.argv[4],*map(int,sys.argv[5:]))
