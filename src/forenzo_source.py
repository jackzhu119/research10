"""Official CC BY 4.0 files from Forenzo and He, doi:10.1184/R1/23677098.v1.
Range reads of original 2D members with ZIP CRC, run identity and event audits.
Local input only. Do not publish raw traces or private paths.
"""
import io,json,zipfile,os,re,sys,time,hashlib,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import requests,h5py
from scipy.signal import resample_poly

class RangeFile(io.RawIOBase):
    def __init__(self,meta):
        self.meta=meta
        self.size=meta['size']
        self.start=-1
        self.data=b''
        self.pos=0
        self.etag=None
        self.down=0
        self.url=meta['download_url']
        assert self.url=='https://ndownloader.figshare.com/files/'+str(meta['id'])
        self.client=requests.Session()
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=max(0,[0,self.pos,self.size][whence]+offset)
        return self.pos
    def retrieve(self,start,end):
        for n in range(4):
            try:
                r=self.client.get(self.url,headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity'},timeout=(20,100))
                if r.status_code==429:
                    time.sleep(max(20,int(r.headers.get('Retry-After','60'))))
                    continue
                if r.status_code!=206:raise ValueError('HTTP '+str(r.status_code))
                expected=f'bytes {start}-{end-1}/{self.size}'
                if r.headers.get('Content-Range')!=expected or len(r.content)!=end-start:raise ValueError('short range')
                if self.etag:assert self.etag==r.headers.get('ETag')
                self.etag=r.headers.get('ETag')
                self.down+=len(r.content)
                return r.content
            except (requests.RequestException,ValueError):
                if n==3:raise
                time.sleep(3*2**n)
        raise ValueError('rate limited')
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        if n<=0 or self.pos>=self.size:return b''
        i=self.pos;j=min(i+n,self.size)
        if not (self.start<=i and j<=self.start+len(self.data)):
            start=min(i,self.size-131072)
            end=min(max(i+131072,j),self.size)
            self.data=b''.join(self.retrieve(a,min(a+96*2**20,end)) for a in range(start,end,96*2**20))
            self.start=start
        self.pos=j
        return self.data[i-self.start:j-self.start]
    def fill_member(self,info):
        begin=info.header_offset
        end=min(self.size,begin+info.compress_size+4096)
        self.data=self.retrieve(begin,end) if end-begin<96*2**20 else b''
        self.start=begin
    def close(self):
        self.client.close()
        super().close()

class RecoverableRangeFile(RangeFile):
    """Retry a remote interruption in place, never an integrity failure."""
    def retrieve(self,start,end):
        for attempt in range(7):
            try:
                return super().retrieve(start,end)
            except (ValueError,requests.RequestException) as exc:
                if isinstance(exc,ValueError) and str(exc) not in ('HTTP 502','HTTP 503','HTTP 504','rate limited'):raise
                if attempt==6:raise
                self.client.close()
                self.client=requests.Session()
                delay=min(120,30*2**attempt)
                print('temporary network error',self.meta['name'],type(exc).__name__,'retry after',delay,flush=True)
                time.sleep(delay)

def sha(b):return hashlib.sha256(b).hexdigest()
def string(x):return ''.join(chr(int(q)) for q in np.asarray(x).ravel()).strip()
def ints(x):
    vals=np.asarray(x).ravel()
    assert np.isfinite(vals).all() and np.array_equal(vals,vals.astype(int))
    return vals.astype(int)
PADS={'C3':'C5 C1 FC3 CP3','C4':'C2 C6 FC4 CP4','P3':'P5 P1 CP3 PO3','P4':'P2 P6 CP4 PO4',
      'PZ':'P1 P2 CPZ POZ','POZ':'PO3 PO4 PZ OZ'}
def extract(raw,key):
    pid,session,task,run=key
    with h5py.File(io.BytesIO(raw),'r') as f:
        e=f['eeg']
        def read(k):return e[k][()].ravel()
        def ref(k):return [f[z][()].ravel() for z in read(k)]
        def num(k):return int(string(read(k))) if e[k].attrs['MATLAB_class']==b'char' else int(read(k).item())
        assert num('subject')==pid and num('session')==session and string(read('axis'))=='2D'
        native_task=string(read('task'))
        assert native_task==task or (pid,session,task,native_task)==(20,3,'MIOSA1','MIOSA')
        native_run=int(string(read('run')).lstrip('R'))
        assert native_run>=1
        assert read('fs').item()==1000
        y,u,r=[ints(read(k)) for k in ['targets','results','outcome']]
        latency=ints([v.item() for v in ref('event/latency')])
        duration=ints([v.item() for v in ref('event/duration')])
        assert set(string(v) for v in ref('event/type'))=={'TrialStart'}
        assert len(y)==len(u)==len(r)==len(latency)==len(duration)>0
        assert np.isin(y,[1,2,3,4]).all() and np.isin(u,range(5)).all()
        assert np.array_equal(r,np.where(u==0,0,np.where(y==u,1,-1)))
        assert (duration>0).all() and (np.diff(latency)>=duration[:-1]).all()
        labels=[string(z).upper() for z in ref('labels')]
        assert len(set(labels))==len(labels)==64
        times=read('times')
        data=e['data'][()]
        assert data.shape==(len(times),68) and np.allclose(np.diff(times),1)
        assert min(latency)>=1 and max(latency+duration-1)<=len(times)
        pick=lambda k:data[:,labels.index(k)]
        x=np.vstack([pick(k)-np.mean([pick(j) for j in v.split()],axis=0) for k,v in PADS.items()]+
                    [pick('FP1')-pick('FP2'),pick('F7')-pick('F8')])
        assert np.isfinite(x).all()
        small=resample_poly(x,1,4,axis=1).astype('float32')
        # One second periodograms at native rate. Windows are event-relative.
        # A post-event second cut short by the native end is missing, never padded.
        powers=np.full((len(y),2,8,3),np.nan)
        taper=np.hanning(1000)
        for j,(s,l) in enumerate(zip(latency-1,duration,strict=True)):
            for k,start in enumerate([s-1000,s]):
                if start<0 or start+1000>s+l:continue
                seg=x[:,start:start+1000]
                spec=abs(np.fft.rfft((seg-seg.mean(axis=1,keepdims=True))*taper,axis=1))**2
                powers[j,k,:]=np.column_stack([spec[:,a:b+1].sum(1) for a,b in [(11,13),(8,30),(18,26)]])
        return dict(Y=y,U=u,result=r,latency=latency,duration=duration,power=powers,
                    lap=small,channels=np.array(list(PADS)+['FP1-FP2','F7-F8']),fs=250,
                    person=pid,session=session,task=task,run=run,native_task=native_task,native_run=native_run,n_samples=len(times))

def run(p):
    path,entry=p
    part=int(entry['name'][7:9])
    d=path/f'P{part:02d}';d.mkdir(exist_ok=True)
    failures=[]
    with RangeFile(entry) as f,zipfile.ZipFile(f) as z:
        members=[x for x in z.infolist() if '_2D_' in x.filename and x.filename.endswith('.mat')]
        print('start',part,len(members),flush=True)
        for info in members:
            name=Path(info.filename).stem
            m=re.fullmatch(r'Subject(\d+)_Session(\d+)_2D_(MI|OSA|MIOSA|MIOSA1|MIOSA2)_R(\d+)',name)
            assert m and int(m[1])==part
            key=part,int(m[2]),m[3],int(m[4])
            out=d/(name+'.npz');receipt=d/(name+'.json')
            if receipt.is_file() and out.is_file():
                prior=json.loads(receipt.read_text())
                assert sha(out.read_bytes())==prior['cache_sha256'] and prior['crc']==info.CRC
                continue
            try:
                staged=path.parent/'inspection'/(name+'.mat')
                if staged.is_file():
                    binary=staged.read_bytes()
                else:
                    f.fill_member(info)
                    binary=z.read(info)
                assert len(binary)==info.file_size and zipfile.crc32(binary)==info.CRC
                record=dict(zip_id=entry['id'],name=info.filename,member_bytes=len(binary),crc=info.CRC,
                            mat_sha256=sha(binary),source_etag=f.etag)
                vals=extract(binary,key)
                record['n']=len(vals['Y'])
                record['native_run']=vals['native_run']
                record['native_task']=vals['native_task']
                tmp=d/(name+'.pending')
                with tmp.open('wb') as fp:np.savez_compressed(fp,**vals)
                tmp.replace(out)
                record['cache_sha256']=sha(out.read_bytes())
                receipt.write_text(json.dumps(record,indent=2))
            except Exception as exc:
                err=dict(name=name,kind=type(exc).__name__,line=traceback.extract_tb(exc.__traceback__)[-1].lineno)
                if isinstance(exc,ValueError):err['detail']=str(exc).split('http')[0][:100]
                print('failed',err,flush=True);failures.append(err)
                if len(failures)>=3:break
        print('end',part,len(failures),f.down,flush=True)
        return failures

if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    meta=json.load(open(sys.argv[1]));path=Path(sys.argv[2]);path.mkdir(exist_ok=True,parents=True)
    assert meta['id']==23677098 and meta['version']==1 and meta['license']['name']=='CC BY 4.0'
    roster=[x for x in meta['files'] if x['name'].endswith('.zip')]
    assert len(roster)==25
    ids=list(map(int,sys.argv[3:])) or list(range(1,26))
    jobs=[(path,f) for f in roster if int(f['name'][7:9]) in ids]
    with ProcessPoolExecutor(max_workers=3) as pool:
        errors=sum(pool.map(run,jobs),[])
    if errors:raise SystemExit(1)
