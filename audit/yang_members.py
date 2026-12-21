"""S142. Retrieve named publisher members by ZIP64 byte range. No untrusted paths."""
import hashlib,sys,json,re,zipfile,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
import numpy as np
import pandas as pd
from dreyer_archive import Archive
ROOT=Path(__file__).resolve().parents[1]
REF=json.loads((ROOT/'catalog/yang_v5.json').read_text())
PREFIX='WBCIC_SHU Motor Imagery dataset/'
DOCS=['README.md','CHANGES','task-motorimagery_channels.tsv','task-motorimagery_events.json',
      'code/pre-processed/preprocessed.m','dataset_description.json']
TOTAL={2:51,3:11}

def key(arm,p,day,kind):
    i=f'sub-{p:03}';j=f'ses-{day:02}';k=f'{i}_{j}_task-motorimagery_eeg'
    assert 1<=p<=TOTAL[arm] and 1<=day<=3
    if kind=='evt':
        if arm==3 and p==4:k=k.replace('ses-','ses')
        return f'sourcedata/{arm}C dataset/{i}/'+(j+'/eeg' if arm==2 else k)+'/evt.bdf'
    if kind=='mat':
        # Keep the physical directory ID and original path verbatim. Validate against BDF independently.
        if arm==2 and p>=11:k=k.replace(i,f'sub-{p+1:03}')
        middle='' if (arm,p,day)==(2,1,3) else 'eeg/'
        return f'derivatives/{arm}C dataset_processeddata/{i}/{j}/{middle}{k}.mat'
    raise ValueError

def request(job):
    tail,dest,member,basename=job
    archive=Archive(REF);archive.offset=REF['size']-len(tail);archive.buffer=tail
    f=dest/basename
    with zipfile.ZipFile(archive) as z:
        info=z.getinfo(PREFIX+member)
        if f.exists():raw=f.read_bytes()
        else:
            begin=info.header_offset;limit=begin+info.compress_size+4096
            for j in range(6):
                try:
                    archive.seek(begin);archive.read(limit-begin);raw=z.read(info)
                    break
                except (requests.RequestException,ValueError) as ex:
                    if j==5:raise
                    time.sleep(2**j)
        if len(raw)!=info.file_size or zipfile.crc32(raw)!=info.CRC:raise ValueError('Publisher member mismatch')
    if not f.exists():f.write_bytes(raw)
    return dict(file=basename,member=member,bytes=len(raw),crc32=f'{info.CRC:08x}',sha256=hashlib.sha256(raw).hexdigest())

def directory():
    a=Archive(REF)
    with zipfile.ZipFile(a) as z:
        expect=[key(arm,p,day,kind) for arm in TOTAL for p in range(1,TOTAL[arm]+1) for day in [1,2,3] for kind in ['evt','mat']]
        names=[p.removeprefix(PREFIX) for p in z.namelist() if p.endswith('evt.bdf') or ('/derivatives/' in p and p.endswith('.mat'))]
        assert sorted(expect)==sorted(names),(len(names),list(set(expect)-set(names))[:2])
        assert set(DOCS)<={p.removeprefix(PREFIX) for p in z.namelist()}
    return a.buffer

def obtain(root,group,arm,lo,hi,workers=4):
    d=root/group;d.mkdir(exist_ok=True,parents=True)
    tail=directory();todo=[]
    if not arm:
        todo=[(tail,d,k,Path(k).name) for k in DOCS]
        todo+=[(tail,d,key(a,i,j,'evt'),f'C{a}-{i:03}-{j}.bdf') for a in TOTAL for i in range(1,TOTAL[a]+1) for j in [1,2,3]]
    else:
        todo=[(tail,d,key(arm,i,j,'mat'),f'C{arm}-{i:03}-{j}.mat') for i in range(lo,hi+1) for j in [1,2,3]]
    with ThreadPoolExecutor(workers) as ex:items=list(ex.map(request,todo))
    out=pd.DataFrame(items)
    f=ROOT/'catalog'/'yang'/(group+'.csv');f.parent.mkdir(exist_ok=True)
    if f.exists():pd.testing.assert_frame_equal(pd.read_csv(f,dtype={'crc32':str}),out)
    else:out.to_csv(f,index=False)
    print(group,len(items),out.bytes.sum(),flush=True)

def bdf(file,verify=False):
    raw=file.read_bytes()
    if raw[:8]!=b'\xffBIOSEMI':raise ValueError
    hdr=int(raw[184:192]);n=int(raw[236:244]);nc=int(raw[252:256])
    assert hdr==768 and nc==2 and raw[272:288].strip()==b'BDF Annotations'
    assert int(raw[688:696])==1 and int(raw[696:704])==100
    assert len(raw)==hdr+n*303
    pat=rb'([+-][0-9]+(?:[.][0-9]+)?)(?:\x15[0-9.]+)?\x14([0-9]+)\x14'
    events=[(float(t),int(c)) for i in range(n) for t,c in re.findall(pat,raw[hdr+i*303+3:hdr+(i+1)*303])]
    t,c=map(np.asarray,zip(*events))
    if verify:
        import mne
        with mne.use_log_level('ERROR'):b=mne.read_annotations(file)
        np.testing.assert_allclose(t,b.onset,atol=1.e-6,rtol=0.)
        np.testing.assert_array_equal(c,b.description.astype(int))
    return t,c

def timeline(file,arm,verify=False):
    t,c=bdf(file,verify)
    use=np.isin(c,[1,2,3])
    time=t[use];y=c[use]
    block=(c==9).cumsum()[use]
    if len(block):block=block-block[0]+1
    return time,y,block,c

def audit(folder,dest):
    rows=[]
    for file in sorted(folder.glob('C*.bdf')):
        a,p,d=map(int,file.stem[1:].split('-'))
        t,y,b,c=timeline(file,a,True)
        counts=np.bincount(b)[1:]
        intervals=np.diff(t)[np.diff(b)==0]
        rows.append(dict(arm=a,folder_day=d,sessions=1,events=len(c),hands=np.isin(y,[1,2]).sum(),trials=len(y),
              nominal=int(len(y)==100*a),blocks=len(counts),nominal_blocks=int(len(counts)==5 and np.all(counts==20*a)),
              extra_types=int(bool(set(c)-{1,2,3,7,8,9})),min_spacing=intervals.min(),max_spacing=intervals.max(),
              repeated=int(len(set(t))<len(t)),ordered=int(np.all(np.diff(t)>0))))
    z=pd.DataFrame(rows);assert len(z)==186
    g=z.groupby(['arm','folder_day'])
    out=g[[k for k in z if k not in ['arm','folder_day','min_spacing','max_spacing']]].sum()
    out['min_spacing']=g.min_spacing.min();out['max_spacing']=g.max_spacing.max()
    dest.mkdir(exist_ok=True,parents=True)
    out.to_csv(dest/'bdf.csv');print(out.round(5).to_string())
if __name__=='__main__':
    if sys.argv[1]=='events':audit(Path(sys.argv[2]),Path(sys.argv[3]))
    else:obtain(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
