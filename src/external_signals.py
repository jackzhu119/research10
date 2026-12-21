"""S152-154. Native clocks compared with event files. No whole-record filtering."""
from pathlib import Path
import sys,hashlib,re,json
import numpy as np
import pandas as pd
import pyedflib
from scipy.io import loadmat
from multisite_source import native_path,ROOT,sha,columns,GRAZ,WIDE
from pause_transfer import LEADS,anatomical
from mi_four import bands,covs
from wide_source import filtering
from external_clocks import SUN_NAMES,damm

def observed_starts(stim):
    """A nonzero value at sample zero has no observable onset.

    It is not admitted as a task event. Every observed transition to a
    nonzero level must match *both* independent event tables exactly.
    """
    on=np.flatnonzero((stim[1:]!=0)&(np.diff(stim)!=0))+1
    initial=0
    if stim[0]!=0:
        initial=int(np.flatnonzero(stim!=stim[0])[0])
        if stim[initial]!=0 or not len(on) or initial>=on[0]:
            raise ValueError('Unresolved leading trigger')
    return on,initial

def read_bv(p,meta):
    raw=meta.with_suffix('.vhdr').read_text(encoding='utf-8-sig')
    for field in ('DataFile='+p.name,'SamplingInterval=1000.0','DataFormat=BINARY',
                'DataOrientation=MULTIPLEXED','BinaryFormat=IEEE_FLOAT_32','NumberOfChannels=69'):
        assert field in raw.splitlines(),field
    leads=re.findall('^Ch([0-9]+)=(.+?),,([0-9.]+),µV',raw,re.M)
    assert [int(n) for n,x,u in leads]==list(range(1,70))
    labs=[x.upper() for n,x,u in leads]
    assert labs[-1]=='TRIGGER' and len(set(labs))==len(labs)
    b=np.memmap(p,mode='r',dtype='<f4').reshape(-1,69)
    stim=b[:,-1].astype(float)
    on,leading=observed_starts(stim)
    codes=stim[on]/1.e7
    if not np.allclose(codes,np.rint(codes),rtol=0,atol=1.e-5):raise ValueError('Auxiliary marker scaling')
    ix=columns(labs,LEADS)
    v=np.stack([b[:,k].astype(float)*float(leads[k][2]) for k in ix])
    return v,labs,on,np.rint(codes).astype(int),0,leading

def binary(p,fs,study,event,info):
    with pyedflib.EdfReader(str(p)) as f:
        names=[n.upper() for n in f.getSignalLabels()]
        assert len(names)==len(set(names))
        assert set(f.getSampleFrequencies())=={fs}
        ix=columns(names,LEADS)
        assert {f.getPhysicalDimension(k) for k in ix}=={'uV'}
        v=np.stack([f.readSignal(k) for k in ix])
        rails=sum(((a<=f.getPhysicalMinimum(k)+1.e-10)|(a>=f.getPhysicalMaximum(k)-1.e-10)).sum() for k,a in zip(ix,v))
        if study=='EyeME':
            marker=f.readSignal(names.index('TRIG'))
            on=np.flatnonzero(marker>.5)
            code=np.rint(marker[on]).astype(int)
            assert np.max(abs(marker[on]-code))<.001
            t,d,y=f.readAnnotations()
            keep=np.isin(y,SUN_NAMES[:2])
            np.testing.assert_array_equal(y[keep],event.trial_type)
            np.testing.assert_array_equal(np.rint(t[keep]*fs).astype(int),on)
            np.testing.assert_allclose(d[keep],4.,rtol=0,atol=1.e-7)
        else:
            marker=f.readSignal(names.index('MARKER'))
            assert len(marker)>=len(event)+5120
            assert np.max(abs(marker-np.rint(marker)))<.001
            m=np.rint(marker).astype(int)
            np.testing.assert_array_equal(m[:5120],0)
            np.testing.assert_array_equal(m[5120:5120+len(event)],event.trial_type)
            t=np.flatnonzero((m>=3)&np.r_[True,np.diff(m)!=0])
            on=t[t<len(event)+5120];code=m[on]-2
            cue,y,_,_=damm(event,info)
            np.testing.assert_array_equal(on,cue)
            np.testing.assert_array_equal(code,y+1)
        return v,names,on,code,int(rails),0

def align(base,rec):
    sub=rec.person;day=rec.day;run=rec.run
    key=rec.study.split('-')[0]
    if key=='Sun':q=f'sub-{sub:02}/ses-{day:02}/eeg/sub-{sub:02}_ses-{day:02}_task-graz_run-{run:02}_eeg.eeg'
    elif key=='Damm':
        mode='random' if rec.study=='Damm-R' else 'sequential'
        q=f'sub-{sub:02}/eeg/sub-{sub:02}_task-{mode}_run-{run:02}_eeg.edf'
    else:q=f'sub-{sub}/ses-{day-1}/eeg/sub-{sub}_ses-{day-1}_task-imagery_run-{run}_eeg.bdf'
    meta=base/(key+'-Meta')/q
    a=meta.name.split('eeg.')[0]
    def sidecar(x):return meta.with_name(a+x)
    event=pd.read_csv(sidecar('events.tsv'),sep='\t')
    info=json.loads(sidecar('eeg.json').read_text())
    fs=int(info['SamplingFrequency']);assert fs==rec.rate
    code=key+f'-{sub:02}'
    if key=='EyeME':
        folder=base/code/'sourcedata'/f'S{sub:02}'/f'Sess{day:02}';p,=folder.glob('*.bdf')
    else:p=base/code/q
    ref=pd.read_csv(ROOT/'catalog'/('source_'+key+'.csv')).set_index('file').loc[str(p.relative_to(base/code))]
    assert ref.dataset==code and p.stat().st_size==ref.bytes and 'sha256:'+sha(p)==ref.identity
    if key=='Sun':x,names,cue,values,rails,leading=read_bv(p,meta)
    else:x,names,cue,values,rails,leading=binary(p,fs,key,event,info)
    y=values-1
    channels=pd.read_csv(sidecar('channels.tsv'),sep='\t')
    if key!='EyeME':np.testing.assert_array_equal(channels.name.str.upper(),names)
    else:assert set(LEADS)<=set(channels.name.str.upper())
    if key!='Damm':
        np.testing.assert_array_equal(event['sample'],cue)
        np.testing.assert_array_equal(event.value,values)
    stem=f'{rec.study}-{sub:02}-{day}-{run}'
    with np.load(base/'Clocks151'/(stem+'.npz')) as labels:
        np.testing.assert_array_equal(labels['cue'],cue)
        np.testing.assert_array_equal(labels['y'],y)
    assert len(cue)==rec.n and hashlib.sha256(bytes(y.tolist())).hexdigest()==rec.schedule_sha256
    assert np.isfinite(x).all() and (np.ptp(x,axis=1)>0).all()
    return stem,x,y,cue,fs,rails,leading

def epochs(x,y,cue,fs,pause):
    assert x.shape[0]==len(LEADS) and np.isfinite(x).all()
    assert np.diff(cue).min()>=fs*(pause+2)
    idx=cue[:,None]+np.arange(-fs,fs*3)
    if idx.min()<0 or idx.max()>=x.shape[1]:raise ValueError('Incomplete support on task')
    all_task=x[:14,idx].transpose(1,0,2)
    hashes=[hashlib.sha256(a.copy(order='C').tobytes()).hexdigest() for a in all_task]
    v=bands(all_task,fs,fs)
    ok=cue+(pause+1)*fs<=x.shape[1]
    # Final incomplete trial can train or score active; cannot donate a delayed window.
    assert ok[:-1].all()
    contrasts=[]
    for s in (.5,1.5,2.5,pause):
        valid=cue+int((s+1)*fs)<=x.shape[1]
        w=x[:,cue[valid,None]+int(s*fs)+np.arange(fs)].transpose(1,0,2)
        a=np.full((len(y),2),np.nan);a[valid]=anatomical(w,fs)
        contrasts.append(a)
    np.testing.assert_array_equal(valid,ok)
    delay=np.full_like(v['pre'],np.nan)
    delay[ok]=covs(filtering(w[:,:14],fs,(8.,30.)))
    return dict(y=y,cue=cue,**v,contrast=np.stack(contrasts,1),valid=ok,delay=delay,
                digest=np.array(hashes),rate=fs,window=pause)

def write(folder,stem,v):
    folder.mkdir(exist_ok=True,parents=True)
    f=folder/(stem+'.npz')
    with f.with_suffix('.partial').open('wb') as z:np.savez_compressed(z,**v)
    with np.load(f.with_suffix('.partial')) as z:
        for k,t in v.items():np.testing.assert_array_equal(z[k],t)
    f.with_suffix('.partial').replace(f)
    return dict(file=f.name,sha256=sha(f),bytes=f.stat().st_size)

def participant(base,key,sub,folder):
    rows=pd.read_csv(ROOT/'results/S151/runs.csv')
    use=(rows.person==sub)&(rows.study.str.split('-').str[0]==key)
    assert use.any()
    records=[]
    for rec in rows[use].itertuples():
        stem,x,y,cue,fs,rails,leading=align(base,rec)
        pause=7 if key=='Damm' else 5
        v=epochs(x,y,cue,fs,pause)
        witness=write(folder,stem,v)
        records.append(dict(**witness,study=rec.study,person=sub,day=rec.day,run=rec.run,n=len(y),
            valid=v['valid'].sum(),raw_marker_matches=len(y),rail_samples=rails,leading=leading,
            min_lead=np.diff(cue).min()/fs-pause-1,images_bad=rec.mismatched_images))
    pd.DataFrame(records).to_csv(folder/f'{key}-{sub:02}.csv',index=False)
    return len(records)

def graz(root,folder):
    records=[]
    for sub in range(1,10):
        for day,mode in enumerate('TE',1):
            f=native_path(root,'Graz',f'A{sub:02}{mode}.mat')
            d=loadmat(f,simplify_cells=True)['data']
            blocks=[q for q in d if len(np.atleast_1d(q['trial']))]
            assert len(blocks)==6
            for run,q in enumerate(blocks,1):
                assert q['fs']==250 and list(q['classes'])[:2]==['left hand','right hand']
                x=q['X'][:,columns(GRAZ,LEADS)].T
                y=np.array(q['y'],int)-1
                np.testing.assert_array_equal(np.bincount(y),[12]*4)
                cue=np.array(q['trial'],int)-1+500
                v=epochs(x,y,cue,250,5)
                v['flags']=np.asarray(q['artifacts'],bool)
                stem=f'Graz-{sub:02}-{day}-{run}'
                witness=write(folder,stem,v)
                records.append(dict(**witness,study='Graz',person=sub,day=day,run=run,n=len(y),
                      valid=v['valid'].sum(),raw_marker_matches=0,rail_samples=-1,
                      min_lead=np.diff(cue).min()/250-6,images_bad=0))
    pd.DataFrame(records).to_csv(folder/'Graz-ALL.csv',index=False)
    print('Graz',len(records),sum(r['n'] for r in records),min(r['min_lead'] for r in records))

def finish(folder,key,dest):
    rows=pd.concat([pd.read_csv(p) for p in sorted(folder.glob(key+'-*.csv'))],ignore_index=True)
    assert len(rows)==rows.file.nunique()=={'Graz':108,'Sun':170,'Damm':80,'EyeME':63}[key]
    seen=set()
    for r in rows.itertuples():
        f=folder/r.file
        assert sha(f)==r.sha256 and f.stat().st_size==r.bytes
        with np.load(f) as v:
            assert v['task'].shape==(r.n,13,13)
            seen.update(v['digest'])
    if key=='Sun':
        # Earlier strict reader failed if even one initial nonzero level was present.
        # Its successful rows necessarily had zero leading samples.
        rows['leading']=rows['leading'].fillna(0).astype(int)
        dest.mkdir(parents=True,exist_ok=True)
        rows[rows.leading>0][['study','person','day','run','leading','n','raw_marker_matches']].to_csv(dest/'leading.csv',index=False)
    rows.to_csv(folder/'receipts.csv',index=False)
    t=rows.groupby('study').agg(runs=('file','size'),people=('person','nunique'),trials=('n','sum'),
        delayed=('valid','sum'),verified_trigger=('raw_marker_matches','sum'),min_lead=('min_lead','min'),
        rails=('rail_samples','sum'),bad_images=('images_bad','sum'))
    if key=='Graz':t['rails']=np.nan;t['verified_trigger']=np.nan
    dest.mkdir(parents=True,exist_ok=True)
    t.to_csv(dest/(key+'_source.csv'))
    print(t.to_string(),len(seen),'unique',flush=True)
    if len(seen)!=rows.n.sum():raise ValueError('Repeated sensor segments, investigate')
if __name__=='__main__':
    if sys.argv[1]=='graz':graz(*map(Path,sys.argv[2:4]))
    elif sys.argv[1]=='finish':finish(Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
    else:
        base=Path(sys.argv[1]);key=sys.argv[2];people=map(int,sys.argv[4:])
        print(key,sum(participant(base,key,p,Path(sys.argv[3])) for p in people),'verified')
