"""S444. Public acquisition protocols for timing controls. No questionnaires."""
import json,sys,hashlib,zipfile,re,os
from io import BytesIO
from pathlib import Path
import numpy as np
import requests
from scipy.io import loadmat,whosmat
from concurrent.futures import ThreadPoolExecutor
from first_order import BASE
from marker_references import ROOT

HOME=BASE/'s444source'
IDS={'vr':2605205,'bi2013':2669187,'bi2014b':3267302,'bi2015b':3268762}
SIZE={'vr':6,'bi2013':2,'bi2014b':2,'bi2015b':2}
COUNT={'vr':42,'bi2013':73,'bi2014b':19,'bi2015b':22}


def record(g):
    m=ROOT/(g+'_metadata')
    if not m.is_file():
        r=requests.get('https://zenodo.org/api/records/'+str(IDS[g]),timeout=(20,90));r.raise_for_status()
        ROOT.mkdir(exist_ok=True)
        m.write_bytes(r.content)
    q=json.loads(m.read_bytes())
    assert q['metadata']['license']['id']in ('cc-by','cc-by-4.0')
    assert q['doi']=='10.5281/zenodo.'+str(IDS[g])
    return {f['key']:f for f in q['files']}


def filenames(g):
    suffix={'vr':r'subject_\d+_(PC|VR)\.mat','bi2013':r'subject\d+(_session\d+)?\.zip'}.get(g,r'group_\d+_mat\.zip')
    out=[v for v in sorted(record(g)) if re.fullmatch(suffix,v)]
    assert len(out)==COUNT[g]
    return out


def get(g,item,folder):
    assert item in filenames(g) or item in ('Header.mat','Header.csv')
    meta=record(g)[item]
    path=HOME/g/folder/item
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.part')
    def verify(p):
        assert p.stat().st_size==meta['size'],(p.stat().st_size,meta['size'])
        with open(p,'rb')as f:assert 'md5:'+hashlib.file_digest(f,'md5').hexdigest()==meta['checksum']
        if item.endswith('.zip'):
            with zipfile.ZipFile(p)as z:assert z.testzip()is None
        elif item.endswith('.mat'):assert whosmat(p,appendmat=False)
    if path.is_file():
        verify(path)
        return path
    link=meta['links']['self'];doi=IDS[g]
    assert link.startswith('https://zenodo.org/api/records/')
    errors=[]
    for url in [link,'https://zenodo.org/records/%d/files/%s?download=1'%(doi,item),
                  'https://zenodo.org/records/%d/files/%s'%(doi,item)]:
        try:
            with requests.get(url,timeout=(25,140),stream=True)as r:
                r.raise_for_status()
                with open(tmp,'wb')as f:
                    for chunk in r.iter_content(1024**2):f.write(chunk)
            verify(tmp)
            os.replace(tmp,path)
            return path
        except (requests.RequestException,AssertionError,zipfile.BadZipFile,ValueError) as e:
            errors.append((type(e).__name__,str(e)[:90]))
            tmp.unlink(missing_ok=True)
    raise RuntimeError((g,item,errors))


def obtain(g,j):
    files=filenames(g);m=SIZE[g]
    if j==0:
        records=record(g)
        return [get(g,a,'meta')for a in ['Header.csv','Header.mat'] if a in records]
    L=files[(j-1)*m:j*m]
    assert L
    with ThreadPoolExecutor(min(len(L),2))as p:return list(p.map(lambda name:get(g,name,'%02d'%j),L))


def inspect(g):
    obtain(g,0)
    files=filenames(g)
    sample=files[:2]if g=='vr'else files[:1]
    for filename in sample:
        path=get(g,filename,'01')
        def describe(f,n):
            q=whosmat(f);print(n,q[:8],flush=True)
            if hasattr(f,'seek'):f.seek(0)
            for k,shape,dt in q:
                if len(shape)!=2 or max(shape)<4000:continue
                a=loadmat(f,variable_names=[k])[k]
                if a.shape[0]<a.shape[1]:a=a.T
                print('matrix',a.shape,'time',a[:2,0].tolist(),a[-1,0],flush=True)
                start={'bi2013':17,'vr':17,'bi2014b':65,'bi2015b':65}[g]
                for col in range(start,a.shape[1]):
                    u,v=np.unique(a[:,col],return_counts=True)
                    print('marker',col,len(u),list(zip(u[:32].tolist(),v[:32].tolist()))if len(u)<2000 else '',flush=True)
                if g=='vr':
                    print('first marker samples',a[np.any(a[:,17:]!=0,axis=1)][:6,17:].astype(int).tolist())
        if filename.endswith('.mat'):
            describe(path,filename)
        else:
            with zipfile.ZipFile(path)as z:
                names=[b for b in z.namelist()if not '__MAC'in b and not b.endswith('/')]
                print(g,filename,len(names),names[:16],flush=True)
                sample=[n for n in names if n.lower().endswith('.mat')][:2]
                for n in sample:describe(BytesIO(z.read(n)),n)
                yaml=[n for n in names if n.endswith(('.yml','.yaml'))]
                for n in yaml[:2]:
                    text=z.read(n).decode(errors='ignore').splitlines()
                    print(n,[l.strip()[:100]for l in text if any(t in l.lower()for t in ['adapt','train','onlin','run','type','session','procedure'])][:14])


if __name__=='__main__':
    if sys.argv[1]=='inspect':
        for g in sys.argv[2:]:
            try:inspect(g)
            except Exception as e:print(type(e).__name__,str(e)[:240],flush=True)
    else:
        files=obtain(sys.argv[1],int(sys.argv[2]))
        print('verified',len(files),sum(f.stat().st_size for f in files))
