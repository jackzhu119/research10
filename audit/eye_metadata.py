"""Read only the public E-Prime text tables from the pinned Eye-BCI release.
Do not extract video, ocular measurements or demographic files.
"""
from concurrent.futures import ThreadPoolExecutor
import struct,sys,re,io,zipfile,time,json,hashlib,zlib
from pathlib import Path
import requests,pandas as pd
from first_order import ROOT,BASE,tab
from keyboard_sources import source_eye

HOME=BASE/'s638checks'
LOGS=BASE/'s638clock'
DOI='10.5281/zenodo.18982867'


def read_at(f,lo,count):
    n=f['size']
    assert 0<=lo<lo+count<=n
    url=f['links']['self']
    assert url==f"https://zenodo.org/api/records/18982867/files/{f['key']}/content"
    for retry in range(27):
        try:
            with requests.get(url,stream=True,timeout=(15,65),
                     headers={'Range':f'bytes={lo}-{lo+count-1}','Accept-Encoding':'identity'})as r:
                if r.status_code==206:
                    if r.headers.get('Content-Range')!=f'bytes {lo}-{lo+count-1}/{n}':
                        raise ArithmeticError('Range mismatch')
                    b=r.content
                    if len(b)==count:return b
                elif r.status_code not in [408,425,429,502,503,504,500]:
                    raise ValueError(f'upstream status {r.status_code}')
                delay=max(int(r.headers['Retry-After'])if r.headers.get('Retry-After','').isdigit()else 0,
                          min(120,5*2**retry))
        except requests.RequestException:delay=min(135,8*2**retry)
        if retry!=26:time.sleep(delay)
    raise IOError('failed byte request')


def release():
    a=json.loads((HOME/'zenodo.json').read_text())
    assert a['doi']==DOI and a['metadata']['license']['id']=='cc-zero'
    items={int(t['key'][1:3]):t for t in a['files']}
    assert len(items)==31 and sorted(items)==list(range(1,32))
    return items


class Tail(io.RawIOBase):
    """Offer absolute offsets so ZIP64 locators are checked against true size."""
    def __init__(self,released,data):
        self.n=released;self.b=data;self.pos=0
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,self.n)[whence]+offset
        if self.pos<0:raise OSError('invalid offset')
        return self.pos
    def read(self,size=-1):
        start=self.pos-self.n+len(self.b)
        if start<0:raise OSError('outside ZIP directory')
        data=self.b[start:]if size<0 else self.b[start:start+size]
        self.pos+=len(data)
        return data


def one(i):
    f=release()[i]
    size=f['size']
    b=read_at(f,size-4096,4096)
    e=zipfile._EndRecData(Tail(size,b))
    if e[1:3]!=[0,0]or e[3]!=e[4]or e[5]>10**6 or e[7]:raise ValueError('directory format')
    if e[6]<size-len(b):b=read_at(f,e[6],size-e[6])
    with zipfile.ZipFile(Tail(size,b))as z:
        members=[m for m in z.infolist()if m.filename.lower().endswith('_eprime.txt')]
    assert 1<=len(members)<=3
    out=[]
    for m in members:
        name=Path(m.filename).name
        r=re.fullmatch(r'P3005L(\d{2})(\d)(?:bis)?_eprime\.txt',name,re.I)
        assert r and int(r[1])==i and m.file_size<3*10**6
        orig=m.header_offset
        path=LOGS/name
        if path.is_file():t=path.read_bytes()
        else:
            local=read_at(f,orig,30)
            assert local.startswith(b'PK\x03\x04')and struct.unpack_from('<H',local,8)[0]==m.compress_type
            n,a=struct.unpack_from('<HH',local,26)
            data=read_at(f,orig+30,n+a+m.compress_size)
            assert data[:n].decode()==m.filename
            raw=data[n+a:]
            if m.compress_type not in (0,8):raise ValueError('unsupported compression')
            t=raw if not m.compress_type else zlib.decompress(raw,-15)
        assert len(t)==m.file_size and zlib.crc32(t)==m.CRC
        path.parent.mkdir(exist_ok=True)
        if not path.exists():path.write_bytes(t)
        out.append(dict(i=i,visit=int(r[2]),origin=f['key'],file=name,offset=orig,bytes=len(t),
                   crc=m.CRC,sha256=hashlib.sha256(t).hexdigest()))
    print('verified metadata',i,len(out),flush=True)
    return out


def run(workers):
    with ThreadPoolExecutor(workers)as p:rows=[v for g in p.map(one,range(1,32))for v in g]
    t=pd.DataFrame(rows)
    info=source_eye()[['i','visit']].drop_duplicates()
    assert len(t)==len(t.merge(info,on=['i','visit'],validate='1:1'))==63
    assert t.sha256.nunique()==63
    t.to_csv(ROOT/'catalog/eye_log_source.csv',index=False)
    print('source CRCs',len(rows),t.bytes.sum())


if __name__=='__main__':
    if sys.argv[1]=='pilot':one(1)
    else:run(int(sys.argv[1]))
