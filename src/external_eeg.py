"""Source-only S31 extraction from Kim v5 (CC BY 4.0 per DataCite)
and Wang v1 (CC BY-NC 4.0, research). Never publish raw recordings.
"""
import argparse,io,hashlib,json,re,tempfile,traceback,zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.io import loadmat
from public_files import ROOT,download
from stieger_eeg import digest
from forenzo_source import PADS,RecoverableRangeFile,string,ints,sha
from rekernel import burg,independent

def meta(name):
    return json.loads((ROOT/'catalog'/(name+'.json')).read_text())['files']

def montage(base):
    f=next(x for x in meta('kim_v5') if x['name'].endswith('.loc'))
    path,_=download(base,f)
    a=[v.split() for v in path.read_text().splitlines() if v.strip()]
    assert list(map(int,[v[0] for v in a]))==list(range(1,69))
    labs=[v[-1].rstrip('.').upper() for v in a]
    aux=[33,43,65,66,67,68]
    assert [labs[i-1] for i in aux]==['M1','M2','VEO','HEO','EKG','EMG']
    return [v for i,v in enumerate(labs,1) if i not in aux]

def components(signals,labels,dur,offset):
    assert len(signals)==len(dur) and len(labels)==len(set(labels))==62
    w=np.zeros((6,62))
    for i,(sensor,others) in enumerate(PADS.items()):
        w[i,labels.index(sensor)]=1.
        w[i,[labels.index(k) for k in others.split()]]=-.25
    assert np.all((w!=0).sum(axis=1)==5)
    first=4-offset//40
    n=len(dur);q=np.full((n,max(151,int(dur.max()//40))+1-first,6),np.nan)
    control=0.;bad=0
    for j,x in enumerate(signals):
        assert x.shape[0]==len(labels) and x.shape[1]>=offset+dur[j]
        y=x[:,:offset+dur[j]].astype(float,copy=False)
        assert np.isfinite(y).all()
        z=np.ascontiguousarray(w@y,dtype=np.float32)
        idx=offset+np.arange(first,1+dur[j]//40)*40-160
        if not len(idx):continue
        assert idx[0]==0 and idx[-1]+160==len(z[0])
        a=burg(z,idx[:,None]+z.shape[1]*np.arange(6),1)
        q[j,:len(idx)]=a
        bad+=int(not (np.isfinite(a)&(a>0)).all())
        if j==0:
            c=independent(z[0,:160],1)
            np.testing.assert_allclose(a[0,0],c,rtol=1e-8,atol=1e-10)
            control=float(abs(a[0,0]-c)/c)
    return dict(first=first,power=q,sensors=np.array(list(PADS))),dict(nonfinite_packets=bad,burg_relerr=control)

def write(path,record,arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix('.partial')
    with temp.open('wb') as f:np.savez_compressed(f,**arrays)
    with np.load(temp) as q:
        for k,v in arrays.items():np.testing.assert_array_equal(q[k],v)
    temp.replace(path)
    record['derived']=digest(path)
    path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    return record
def check(path):
    if path.exists() and path.with_suffix('.json').exists():
        record=json.loads(path.with_suffix('.json').read_text())
        assert digest(path)==record['derived']
        return record

def kim(job):
    base,pilot,info,labels=job
    name=info['name']
    p,v=map(int,re.fullmatch(r'S(\d+)_Session(\d+).mat',name).groups())
    path=base/'kim'/Path(name).with_suffix('.npz')
    ready=check(path)
    if ready:
        assert ready['md5']==info['md5'] and ready['source']==name
        return ready
    with tempfile.TemporaryDirectory(dir=base) as temp:
        root=pilot if pilot and (pilot/name).is_file() else Path(temp)
        f,h=download(root,info)
        b=loadmat(f,variable_names=['BCI'],squeeze_me=True,struct_as_record=False)['BCI']
    assert b.srate==1000 and len(b.data)==len(b.TrialData)
    assert int(b.metadata.SubjectNumber)==p and int(b.metadata.Session)==v
    runs=[];timing=[];cmd=[];edge=[];slots=[];phases=[];axes=[]
    for i,(t,x) in enumerate(zip(b.TrialData,b.data,strict=True)):
        d=x.shape[1]-5000
        assert 0<d<=6040 and d%40==0
        np.testing.assert_allclose(t.trialLength*1000,d,rtol=0,atol=1e-7)
        r=int(t.runNumber);slot=int(t.trialNumber)
        phase=str(t.prePostIntervention);axis=str(t.taskParadigm)
        assert phase in ('pre','post') and axis==('LR' if r<=3 else 'UD') and 1<=r<=6
        y=int(t.targetNum)
        assert y in (1,2) and str(t.result) in ('invalid','hit','miss')
        u={'hit':y,'miss':3-y,'invalid':0}[str(t.result)]
        runs.append(r);timing.append(d);slots.append(slot);cmd.append(y);edge.append(u);phases.append(phase);axes.append(axis)
    n=len(timing)
    runkey=np.array(runs)+6*(np.array(phases)=='post')
    assert len(set(zip(runkey,slots)))==n and np.all(np.diff(runkey)>=0)
    assert np.all(np.diff(np.array(slots))[np.diff(runkey)==0]>0)
    dur=np.array(timing)
    both=np.diff(runkey)==0
    eq=np.array([u[:,-1000:].tobytes()==v[:,:1000].tobytes() for u,v in zip(b.data,b.data[1:])])
    arrays,audit=components(b.data,labels,dur,4000)
    data=dict(**arrays,person=p,visit=v,command=np.array(cmd),edge=np.array(edge),duration=dur,slot=np.array(slots),
              axis=np.array(axes),run=np.array(runs),phase=np.array(phases))
    record=dict(source=name,person=p,visit=v,bytes=info['size'],md5=info['md5'],sha256=h,n=n,runs=len(set(runkey)),
           complete=int(n==300 and np.all(np.bincount(runkey)[1:]==25)),early_invalid=int(sum((dur<6040)&(np.array(edge)==0))),
           within=int(both.sum()),shared_within=int((eq&both).sum()),shared_across=int((eq&~both).sum()),
           allowed=(p,v)!=(6,2),**audit)
    return write(path,record,data)

def readstring(obj):
    v=obj[()].reshape(-1)
    assert v.dtype==np.uint64 and v[0]==1 and v[1]==2
    n=int(v[2])*int(v[3])
    z=v[4+n:].tobytes().decode('utf-16-le')
    sizes=np.r_[0,np.cumsum(v[4:4+n].astype(int))]
    assert sizes[-1]<=len(z) and not z[sizes[-1]:].rstrip('\0')
    return [z[i:j] for i,j in zip(sizes,sizes[1:])]

def wang(raw,name):
    meta=Path(name).stem
    pid,label=meta.split('_',1);p=int(pid[1:])
    groups=re.fullmatch(r'sess(\d+)_run(\d+)(UD)?',label)
    v,r=(0,0) if label=='run0' else (int(groups[1]),int(groups[2]))
    with h5py.File(io.BytesIO(raw)) as f:
        g=f['runData'];m=g['meta']
        n=int(m['n_trials'][()].item())
        assert string(m['subject_id'])==pid and string(m['group'])==('BCI2000Control' if 'trialTargetCode' in g else 'BCI2000Control_Run37plus')
        assert int(m['sampling_rate_hz'][()].item())==1000
        a=[f[q] for q in f['#subsystem#/MCOS'][()].ravel()]
        # Native MCOS layouts with optional outcome/force_label string arrays.
        # Resolve metadata from the actual reference and check the layout.
        idx=int(m['run'][()].ravel()[4])+7
        assert idx==len(a)-7 and readstring(a[idx])==[label]
        typ=readstring(a[idx+1])[0];labels=[q.upper() for q in readstring(a[idx+3])]
        rec=dict(source=name,person=p,visit=v,run=r,task_type=typ,n=n)
        if 'trialTargetCode' not in g:
            assert g['trialSignal'].ndim==3 and g['trialSignal'].shape[:2]==(n,len(labels))
            return dict(**rec,axis='fixed',use='other_controller'),None
        axis={'BCI2000_Run0_LR':'LR','BCI2000_LR':'LR','BCI2000_UD':'UD','2D':'2D'}[typ]
        assert (axis=='UD')==label.endswith('UD')
        get=lambda q:f[q][()].reshape(-1)
        fields=[string(f[z]) for z in a[idx-2][()].ravel()]
        values={field:get(q) for field,q in zip(fields,a[idx-7][()].ravel(),strict=True)}
        assert len(set(fields))==len(fields)
        assert set(readstring(a[2]))=={pid} and set(readstring(a[3]))=={label}
        original=readstring(a[4])
        assert len(set(original))==1
        command=ints(values['target_label']);duration=ints(values['trial_length_samples'])
        on=ints(values['trial_start_sample']);end=ints(values['trial_end_sample']);slots=ints(values['trial_index'])
        assert len(command)==len(on)==len(end)==n and np.all(np.diff(slots)>0)
        assert (command>=1).all() and (command<=(4 if axis=='2D' else 2)).all()
        assert (duration>0).all() and np.all(duration%40==0)
        if np.any(duration>6040):
            assert (p,v,r)==(2,4,1) and duration[0]==6600 and on[0]==1 and np.all(duration[1:]<=6040)
        np.testing.assert_array_equal(end-on+1,duration)
        np.testing.assert_allclose((on-1)/1000,values['trial_start_time_sec'],rtol=0,atol=1e-8)
        gap=on[1:]-end[:-1]-1
        assert (gap>=0).all()
        contiguous=(gap==4000)&(np.diff(slots)==1)
        hit,miss,abort=[ints(values[k]) for k in ['hit','miss','abort']]
        assert np.all(hit+miss+abort==1)
        signals=[f[q][()] for q in g['trialSignal'][()].ravel()]
        assert len(signals)==n
        pos=[d for d in ['trialCursorPosX','trialCursorPosY'] if d in g]
        assert len(pos)==(2 if axis=='2D' else 1)
        positions=[np.stack([get(g[k][()].ravel()[j]) for k in pos],axis=1) for j in range(n)]
        for i,ref in enumerate(g['trialTargetCode'][()].ravel()):
            assert signals[i].shape==(62,duration[i])
            assert len(get(ref))==duration[i] and np.all(get(ref)==command[i])
            z=positions[i]
            assert len(z)==duration[i] and np.isfinite(z).all()
            assert np.all(z.reshape(-1,40,len(pos))==z[::40,None,:])
        # Independent audit. Use neither cursor values nor behavioral status in EEG computation.
        last=np.stack([z[0] for z in positions[1:]])-2047.5
        extreme=np.argmax(abs(last),axis=1)
        chosen=1+2*extreme+(last[np.arange(n-1),extreme]<0)
        tie=(np.abs(last)==np.abs(last).max(axis=1,keepdims=True)).sum(axis=1)>1
        can=contiguous&(~tie)&(abort[:-1]==0)
        conflict=can&((command[:-1]==chosen)!=hit[:-1])
        credible=can&~conflict
        edge=np.where(abort>0,0,np.where(hit>0,command,3-command))
        if axis=='2D':
            edge=np.where(abort>0,0,-1)
            edge[np.flatnonzero(credible)]=chosen[credible]
        coord=np.full((n,max(151,int(duration.max()//40)),len(pos)),np.nan)
        for j,z in enumerate(positions):
            z=z[40::40]
            coord[j,:len(z)]=z-2047.5
        amps,audit=components(signals,labels,duration,0)
    data=dict(**amps,command=command,duration=duration,edge=edge,slot=slots,hit=hit,miss=miss,abort=abort,axis=axis,
              on=on,contiguous=contiguous,xy=coord,person=p,visit=v,run=r)
    row=dict(**rec,axis=axis,original=original[0],use='isolated' if r==0 else 'candidate',reached=int(sum(hit+miss)),
             conflicts=int(conflict.sum()),checked=int(can.sum()),unresolved=int(sum(edge<0)),gaps=int(sum(~contiguous)),
             short=int(sum(duration<160)),early_abort=int(sum((duration<6040)&(abort>0))),**audit)
    return row,data

def audit_kim(base,dest,pilot,jobs):
    files=[q for q in meta('kim_v5') if re.fullmatch(r'S\d+_Session\d+.mat',q['name'])]
    assert len(files)==71
    labels=montage(base)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records=[]
        for record in pool.map(kim,[(base,pilot,f,labels) for f in files]):
            records.append(record)
            if len(records)%5==0:print('kim',len(records),flush=True)
    x=pd.DataFrame(records).drop(columns='derived')
    assert x.sha256.nunique()==len(x) and x.allowed.sum()==70
    dest.mkdir(exist_ok=True,parents=True)
    x.to_csv(dest/'kim.csv',index=False)
    print(x.groupby('allowed')[['bytes','n','complete','early_invalid','within','shared_within','shared_across','nonfinite_packets']].sum().to_string())

def audit_wang(base,dest):
    entry=meta('wang_v1')[0]
    assert entry['name']=='BCI2000Control.zip'
    results=[];failed=[];md=hashlib.md5();sh=hashlib.sha256()
    with RecoverableRangeFile(entry) as h,zipfile.ZipFile(h) as z:
        members=sorted(z.infolist(),key=lambda x:x.header_offset)
        starts=[m.header_offset for m in members]+[entry['size']]
        assert starts[0]==0
        for j,m in enumerate(members):
            left,right=starts[j:j+2]
            h.data=b''.join(h.retrieve(a,min(a+64*2**20,right)) for a in range(left,right,64*2**20))
            h.start=left
            md.update(h.data);sh.update(h.data)
            if m.is_dir():continue
            assert m.filename.endswith('.mat')
            raw=z.read(m)
            assert zipfile.crc32(raw)==m.CRC and len(raw)==m.file_size
            path=base/'wang'/(Path(m.filename).stem+'.npz')
            try:
                row=check(path)
                if row:
                    assert row['source']==m.filename and row['sha256']==sha(raw)
                else:
                    row,arrays=wang(raw,m.filename)
                    row.update(bytes=m.file_size,sha256=sha(raw),crc=m.CRC)
                    if arrays is not None:row=write(path,row,arrays)
                results.append(row)
            except Exception as e:
                trace=traceback.extract_tb(e.__traceback__)[-1]
                failed.append(m.filename)
                print('failed',m.filename,type(e).__name__,trace.lineno,str(e)[:110],flush=True)
                if len(failed)==4:raise
            if len(results)%25==0:print('wang',len(results),flush=True)
    assert md.hexdigest()==entry['md5'],('ZIP MD5 conflict',md.hexdigest())
    assert not failed,failed
    x=pd.DataFrame(results).drop(columns='derived')
    assert x.sha256.nunique()==len(x)==392
    dest.mkdir(exist_ok=True,parents=True)
    x.to_csv(dest/'wang.csv',index=False)
    (dest/'wang-archive.json').write_text(json.dumps(dict(md5=md.hexdigest(),sha256=sh.hexdigest(),bytes=entry['size'],members=len(x)),indent=2)+'\n')
    print(x.groupby(['axis','use'])[['n','reached','conflicts','checked','unresolved','gaps','short','early_abort','nonfinite_packets']].sum().to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--pilot',type=Path)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--dataset',choices=['kim','wang','both'],default='both')
    a=parser.parse_args()
    assert __debug__ and 1<=a.jobs<=3
    if a.dataset in ('kim','both'):audit_kim(a.base,a.dest,a.pilot,a.jobs)
    if a.dataset in ('wang','both'):audit_wang(a.base,a.dest)
