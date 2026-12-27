"""Acquire only the relevant arrays from checksum-verified official MATLAB v1 files.

Whole objects are temporary in memory. Only task EEG, task markers and
validation records persist. No keyboard or questionnaire fields are exported.
"""
import json,sys,os,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,requests,h5py
from figshare_rsvp import items
from first_order import BASE,tab
from won_members import once
from won_release import OUT
from rotation_decomposition import save
from typing_packets import digest

STORE=BASE/'s528source'
STAGE=BASE/'s528stage'


def obtain(k):
    a=items()[f's{k:02d}.mat']
    STAGE.mkdir(exist_ok=True)
    dest=STAGE/f'{k:03d}.mat'
    while not dest.exists()or dest.stat().st_size<a['size']:
        start=dest.stat().st_size if dest.exists()else 0
        stop=min(a['size'],start+24*1024**2)
        for j in range(42):
            try:
                p=once(a,start,stop)
                with dest.open('ab')as d:d.write(p)
                break
            except (IOError,requests.RequestException)as e:
                if j==41:raise RuntimeError('unable to obtain public MATLAB data')from None
                if j in (0,4,12,30):print('incomplete request',k,start,type(e).__name__,j,flush=True)
                time.sleep(min(105,3*2**min(6,j)))
    if dest.stat().st_size!=a['size']:raise ValueError('size mismatch')
    with dest.open('rb')as f:md=hashlib.file_digest(f,'md5').hexdigest()
    if md!=a['computed_md5']:raise ValueError('source md5 mismatch')
    with dest.open('rb')as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    return dest,dict(source=a['reference'],md5=md,sha256=h,bytes=a['size'])


def pilot():
    f,meta=obtain(4)
    with h5py.File(f,'r')as h:
        print(list(h.keys())[:8])
        x=h['EEG'] if 'EEG'in h else h
        print(list(x.keys()))
        for j in ['RSVP','train','test']:
            print(j,type(x[j]).__name__,getattr(x[j],'shape',None))
            if j!='RSVP':continue
            for k in ('data','srate','markers_target','chanlocs'):
                a=x[j][k]
                print(k,type(a).__name__,getattr(a,'shape',None),getattr(a,'dtype',None))
                if k=='markers_target'and hasattr(a,'shape'):
                    z=a[...];print(z.min(),z.max(),np.count_nonzero(z))
    print(meta['bytes'])



from scipy.io import loadmat
import pandas as pd


def raw_times(q):
    z=q['markers_target'][...].ravel()
    if not np.isin(z,[0,1,2]).all():raise ValueError('role fields')
    pos=np.flatnonzero(z)
    return np.c_[pos,z[pos]].astype(int)


def text_field(a):
    return ''.join(chr(int(v))for v in a[...].ravel()).strip()


def verify_source(k):
    out=STORE/f'{k:03d}.npz'
    result=STORE/f'{k:03d}.json'
    if result.exists() and out.exists():
        a=json.loads(result.read_text())
        if a['export']!=hashlib.sha256(out.read_bytes()).hexdigest():raise ValueError('changed object')
        return a
    path,meta=obtain(k)
    folder=OUT/f'case{k:03d}'
    f,=folder.glob('*_eeg.set')
    z=loadmat(f,simplify_cells=True)
    b=z.get('EEG',z)
    stamps=np.array([(float(v['latency'])-1,float(v['type']))for v in b['event']])
    assert int(b['nbchan'])==32 and b['srate']==512 and b['trials']==1
    file,=folder.glob('*.fdt')
    w=np.fromfile(file,dtype='<f4').reshape(-1,32)
    assert len(w)==b['pnts']and file.name==b['data']
    ch=[x['labels']for x in b['chanlocs']]
    ext=pd.read_csv(next(folder.glob('*_channels.tsv')),sep='\t')
    eeg=json.loads(next(folder.glob('*_eeg.json')).read_text())
    with h5py.File(path,'r')as h:
        obj=h['EEG']if 'EEG'in h else h
        x=obj['RSVP']
        y=raw_times(x)
        m=x['data'][...]
        rate=x['srate'][...].item()
        assert m.shape==w.shape and rate==512 and np.isfinite(m).all()
        agreement=int(np.sum(m==w))
        names=[text_field(h[r])for r in x['chanlocs']['labels'][...].ravel()]
        assert len(names)==len(set(names))==32
        rest=stamps[len(y):]
        matches=[]
        for task in ('train','test'):
            for ref in obj[task][...].ravel():
                other=raw_times(h[ref])
                if not len(rest)or len(other)<len(rest):continue
                pos=other[-len(rest):]
                matches.append((int((pos[:,0]==rest[:,0]).sum()),int((pos==rest).all(1).sum())))
        d1,d2=map(max,zip(*matches))if matches else (0,0)
        info=dict(**meta,record=k,samples=len(w),values=w.size,exact=agreement,max_diff=float(np.abs(m-w).max()),
             channels=int(names==ch),table=int(names==ext.name.to_list()),json_rate=int(eeg.get('SamplingFrequency',-1)==512),
             count=len(y),nt=int((y[:,1]==1).sum()),bids_events=len(stamps),extra=len(rest),
             prefix=int(np.array_equal(stamps[:len(y)],y)),resets=int((np.diff(stamps[:,0])<=0).sum()),
             tail_clock_match=d1,tail_both_match=d2,sequence_sha=hashlib.sha256(y.tobytes()).hexdigest(),
             signal_sha=hashlib.sha256(m.astype('<f8',copy=False).tobytes()).hexdigest())
        bank=dict(markers=y,channel=np.array(names),sampling=np.array(rate))
        # The verified public FDT already contains the entire waveform if exactly equal.
        if agreement!=w.size:bank['reference']=m
        save(out,**bank)
    result.write_text(json.dumps(dict(**info,export=hashlib.sha256(out.read_bytes()).hexdigest()),sort_keys=True))
    path.unlink()
    return json.loads(result.read_text())


def run():
    STORE.mkdir(exist_ok=True)
    records=[]
    with ThreadPoolExecutor(2)as pool:
        for i,h in enumerate(pool.map(verify_source,[4]+[j for j in range(1,56)if j!=4]),1):
            if i==1:print('pilot',h['count'],h['prefix'],h['exact'],h['channels'],h['table'],h['json_rate'],flush=True)
            records.append(h)
            if i%5==0:print('fully verified',i,flush=True)
    d=pd.DataFrame(records)
    d.to_csv(STORE/'all.csv',index=False)
    tab(528,'sources',[dict(files=len(d),verified_public_objects=d.sha256.nunique(),bytes_read=d.bytes.sum(),
        exact_waves=(d.exact==d['values']).sum(),exact_samples=d.exact.sum(),values=d['values'].sum(),
        max_difference=d.max_diff.max(),unique_signals=d.signal_sha.nunique(),channel_agreement=d.channels.sum(),
        table_agreement=d.table.sum(),rate_agreement=d.json_rate.sum(),roles=d['count'].sum(),targets=d.nt.sum(),
        distinct_sequences=d.sequence_sha.nunique(),prefix_agreement=d.prefix.sum(),embedded_extra=d.extra.sum(),
        nonmonotone=(d.resets>0).sum(),best_p300_tail_clock=d.tail_clock_match.sum(),best_p300_tail_both=d.tail_both_match.sum())])
    tab(528,'source_seal',[digest(list(STORE.glob('*.npz')))])
    print('complete',len(d),d.exact.sum(),d.prefix.sum())


if __name__=='__main__':run()
