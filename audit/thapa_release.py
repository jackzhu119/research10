"""Original free-choice archive using bounded reads. No video. Validate all used members."""
import io,zipfile,struct,zlib,hashlib,json,sys,re,time,requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from event_designs import ROOT,HOST,object_row
from external_sources import retrieve,save
from nemar_screen import fetch

SIZE=13591548048
ID='57518986'
URL='https://ndownloader.figshare.com/files/'+ID
REF='10.6084/m9.figshare.28632599.v1'
LIC='CC-BY-4.0'
PREFIX='sourcedata/'
class Tail(io.RawIOBase):
    def __init__(self,folder):
        self.size=SIZE
        self.pos=0
        info=json.loads(fetch('https://api.figshare.com/v2/articles/28632599/versions/1',folder/'ThapaFig.json'))
        f=info['files'][0]
        assert f['download_url']==URL and info['doi']==REF and f['size']==SIZE
        tail=folder/'Thapa.end'
        if not tail.exists():tail.write_bytes(remote(SIZE-1048576,SIZE))
        self.data=tail.read_bytes()
    def tell(self):return self.pos
    def seek(self,pos,whence=0):
        self.pos=pos+[0,self.pos,self.size][whence]
        if not 0<=self.pos<=self.size:raise ValueError
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        j=self.pos+len(self.data)-self.size
        if j<0:raise ValueError('outside central directory')
        b=self.data[j:j+n];self.pos+=len(b);return b

def remote(start,end):
    if not 0<=start<end<=SIZE:raise ValueError('range')
    for j in range(6):
        try:
            with requests.get(URL,stream=True,timeout=(15,100),headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity'})as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{SIZE}':raise ValueError('range not honored')
                b=r.content
                if len(b)!=end-start:raise ValueError('short read')
                return b
        except (requests.RequestException,ValueError):
            if j==5:raise
            time.sleep(2**j)

def compare(frame,name):
    dst=ROOT/'catalog'/name
    if dst.exists():pd.testing.assert_frame_equal(frame,pd.read_csv(dst))
    else:frame.to_csv(dst,index=False)

def plan(base):
    folder=base/'research/kinlit'
    z=zipfile.ZipFile(Tail(folder))
    ds='nm000324';v=pd.read_csv(ROOT/'catalog/kinematic_candidates.csv').set_index('dataset').loc[ds]
    pre=HOST+ds+'/'+v.version+'/'
    buf=fetch(pre+'manifest.json',base/'research/nemar/kinematics'/ds/'manifest.json')
    assert hashlib.sha256(buf).hexdigest()==v.manifest_sha256
    t=[]
    for i in json.loads(buf):
        p=i['path']
        if p.startswith('sourcedata/sub-') and p.endswith(('.eeg','.vmrk','.vhdr','_events.tsv')):
            f=z.getinfo(p[len(PREFIX):])
            assert f.file_size==i['size']
            dataset='Thapa-'+('Native'if p.endswith('.eeg')else'Clock')
            t.append(dict(**object_row(i,pre,dataset,REF,LIC),crc32='%08x'%f.CRC))
        elif p.startswith('sub-') and p.endswith('_events.tsv'):
            t.append(dict(**object_row(i,pre,'Thapa-Clock',REF,LIC),crc32='unavailable'))
    chunks=[]
    for f in z.infolist():
        if not f.filename.endswith('.mat'):continue
        name=f.filename
        assert re.fullmatch(r'derivatives/matfiles/sub-(\d\d)/ses-(\d\d)/sub-\1_ses-\2_task-reachingandgrasping_eeg.mat',name)
        assert f.compress_type==8
        chunks.append(dict(file=name,url=URL,offset=f.header_offset,compressed=f.compress_size,
                 bytes=f.file_size,crc32='%08x'%f.CRC,reference=REF,license=LIC))
    assert len(t)==1200 and len(chunks)==49
    compare(pd.DataFrame(t),'source_Thapa_clock.csv')
    compare(pd.DataFrame(chunks),'source_Thapa_sessions.csv')
    return t,chunks

def meta(arg):
    base,row=arg
    d={k:v for k,v in row.items() if k!='crc32'}
    z=retrieve((base,d))
    path=base/row['dataset']/row['file']
    if row['crc32']!='unavailable':
        assert '%08x'%zlib.crc32(path.read_bytes())==row['crc32']
    return z

def mat(arg):
    folder,name,row=arg
    dest=folder/name/row['file']
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not dest.exists():
        pos=row['offset']
        h=remote(pos,pos+512)
        assert h[:4]==b'PK\x03\x04'
        n,m=struct.unpack_from('<HH',h,26)
        assert h[30:30+n].decode()==row['file']
        pos+=30+n+m
        temp=dest.with_suffix('.partial')
        dc=zlib.decompressobj(-15)
        with temp.open('wb')as f:
            for start in range(pos,pos+row['compressed'],16*2**20):
                buf=remote(start,min(pos+row['compressed'],start+16*2**20))
                f.write(dc.decompress(buf))
                if f.tell()>row['bytes']:raise ValueError('size')
            f.write(dc.flush())
        if not dc.eof or dc.unused_data:raise ValueError('truncated DEFLATE')
        assert temp.stat().st_size==row['bytes']
        verify(temp,row)
        temp.replace(dest)
    return verify(dest,row)

def verify(p,row):
    h=hashlib.sha256();c=0
    with p.open('rb') as f:
        while data:=f.read(2**20):
            c=zlib.crc32(data,c);h.update(data)
    assert p.stat().st_size==row['bytes'] and '%08x'%c==row['crc32']
    return dict(file=row['file'],sha256=h.hexdigest(),bytes=row['bytes'])

def acquire(base,kind,jobs):
    t,chunks=plan(base)
    folder=base/'motion'
    with ThreadPoolExecutor(jobs)as pool:
        if kind=='Clock':
            rows=list(pool.map(meta,[(folder,d)for d in t if d['dataset']=='Thapa-Clock']))
            compare(pd.DataFrame(rows)[['file','sha256','bytes']],'Thapa_clock_hashes.csv')
        else:
            ids=kind.split(',')
            assert all(re.fullmatch(r'\d\d',i)for i in ids)
            selected=[(folder,'Thapa-'+i,r)for i in ids for r in chunks if '/sub-'+i+'/' in r['file']]
            assert selected
            rows=list(pool.map(mat,selected))
    print(kind,len(rows),sum(x['bytes'] for x in rows))

if __name__=='__main__':acquire(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
