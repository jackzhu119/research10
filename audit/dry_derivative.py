"""Verify the separately archived BrainVision conversion without trusting event order."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256,sha1
import os,time,json,re,sys,requests
import numpy as np,pandas as pd
from dry_prepare import BASE,ROOT,tab,TRACE,KEY,stamp,path,tasks,digest

MIRROR=BASE/'s772bids'
META=BASE/'s770lit'
URL='https://data.nemar.org/nm001653/v1.0.0/'


def listed():
    index=META/'nm001653_files.json'
    if not index.exists():
        r=requests.get(URL+'manifest.json',timeout=60);r.raise_for_status();index.write_bytes(r.content)
    d=json.loads(index.read_bytes())
    rec=[x for x in d if x['path'].startswith('sub-')or x['path']in (
       'task-cvepspelling_events.json','LICENSE','README.md','dataset_description.json','CHANGES')]
    assert len([a for a in rec if a['path'].endswith('.eeg')])==48
    for a in rec:
        assert '..' not in a['path']and a['bytes_url']==URL+a['path']
    return rec


def test(a,r):
    k=a['checksum_algorithm']
    assert k in ('git','sha256')
    q=sha1(b'blob '+str(len(r)).encode()+b'\0'+r)if k=='git'else sha256(r)
    assert len(r)==a['size']and q.hexdigest()==a['checksum']


def get(a):
    f=MIRROR/a['path']
    if f.exists():test(a,f.read_bytes());return
    for k in range(6):
        try:
            x=requests.get(a['bytes_url'],timeout=(15,80));x.raise_for_status()
            r=x.content;test(a,r)
            f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(r)
            return
        except requests.RequestException:
            time.sleep(6+10*k)
    raise RuntimeError(a['path'])


def pull():
    d=listed()
    with ThreadPoolExecutor(3)as p:
        for i,_ in enumerate(p.map(get,d)):
            if (i+1)%60==0:print('verified',i+1,flush=True)
    print('all',len(d),sum(x['size']for x in d),flush=True)


def equal(i,k):
    root=MIRROR/f'sub-{i:02d}'/'eeg'
    pre=root.name
    prefix='sub-%02d_task-cvepspelling_acq-%s_'%(i,k)
    hdr=(root/(prefix+'eeg.vhdr')).read_text(encoding='utf-8-sig')
    assert re.search(r'DataOrientation=\s*MULTIPLEXED',hdr) and re.search(r'BinaryFormat=\s*IEEE_FLOAT_32',hdr)
    b=(root/(prefix+'eeg.eeg')).read_bytes()
    t=pd.read_csv(root/(prefix+'events.tsv'),sep='\t')
    with np.load(path(i,k,TRACE))as z:
        exact=int(z['expected'].item()==sha256(b).hexdigest())
        assert len(b)==int(z['bytes'])==len(t)*630*15*4
        np.testing.assert_array_equal(t['source_trial'],z['source_trial'])
        np.testing.assert_array_equal(t['training'],z['training'])
    with np.load(path(i,k,KEY))as z:
        np.testing.assert_array_equal(t['target_code'],z['label']+1)
    np.testing.assert_allclose(t.onset,np.arange(len(t))*1.05,rtol=0,atol=1.e-10)
    np.testing.assert_allclose(t.duration,1.05,atol=1.e-12)
    return dict(condition=k,blocks=1,epoch_entries=len(t),values=len(b)//4,binary_identical=exact,
        headers=1,trial_flag_label_match=len(t))


def verify():
    src=listed()
    for a in src:test(a,(MIRROR/a['path']).read_bytes())
    m=pd.read_csv(ROOT/'results/S772/seal.csv').set_index('view')
    for f,r in [(TRACE,'trace'),(KEY,'truth')]:assert stamp(f)==m.loc[r].to_dict()
    a=pd.DataFrame([equal(i,k)for i,k in tasks()]).groupby('condition',as_index=False).sum()
    print(a.to_string(index=False))
    tab(772,'material',[digest([MIRROR/v['path']for v in src])])
    tab(772,'derivative',a.to_dict('records'))


if __name__=='__main__':
    if 'pull'in sys.argv:pull()
    verify()
