"""S136. Public source members only. Never extract arbitrary source paths.

Dreyer, Roc, Rimbert, Pillette and Lotte. doi:10.5281/zenodo.8089820.
The Zenodo object checksum is metadata. Validate only the two retrieved members.
"""
import json,sys,zipfile,io,struct,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from external_sources import retrieve,ROOT
pins=json.loads((ROOT/'catalog/dreyer_check.json').read_text())

class Archive(io.RawIOBase):
    def __init__(self,info):
        self.pos=0;self.size=info['size'];self.url=info['links']['self'];self.offset=-1;self.buffer=b''
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=max(0,[offset,self.pos+offset,self.size+offset][whence])
        return self.pos
    def read(self,n=-1):
        from requests import get
        begin=self.pos;end=self.size if n<0 else min(self.size,self.pos+n)
        if end<=begin:return b''
        if not (self.offset<=begin and end<=self.offset+len(self.buffer)):
            start=min(begin,self.size-524288);last=min(self.size,max(start+65536,end))-1
            with get(self.url,headers={'Range':f'bytes={start}-{last}','Accept-Encoding':'identity'},timeout=(25,135),stream=True) as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{last}/{self.size}':raise ValueError
                self.buffer=r.content
            if len(self.buffer)!=last-start+1:raise ValueError('Short archive range')
            self.offset=start
        self.pos=end
        return self.buffer[begin-self.offset:end-self.offset]

def originals(target):
    rows=[dict(dataset='Dreyer',file=name,identity='sha256:'+src['osf_sha256'],url=src['archived_osf_url'],bytes=src['bytes'])
        for name,src in pins['osf'].items()]
    with ThreadPoolExecutor(2) as pool:
        for row in pool.map(retrieve,[(target,r) for r in rows]):
            p=target/'Dreyer'/row['file']
            with p.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==pins['osf'][row['file']]['osf_md5']
    record=[]
    with zipfile.ZipFile(Archive(pins['zenodo'])) as z:
        for name in ('A13_R6_onlineT.gdf','A14_R3_onlineT.gdf'):
            key,=[k for k in z.namelist() if k.endswith('/'+name)]
            info=z.getinfo(key);raw=z.read(key)
            assert len(raw)==info.file_size and zipfile.crc32(raw)==info.CRC
            v=dict(key=key,bytes=len(raw),crc=f'{info.CRC:08x}',sha256=hashlib.sha256(raw).hexdigest())
            print(v,raw[:8]);record.append(v)
            dst=target/'Dreyer'/name
            if dst.exists():assert dst.read_bytes()==raw
            else:dst.write_bytes(raw)
    receipts=ROOT/'catalog/dreyer_members.json'
    if receipts.exists():assert json.loads(receipts.read_text())==record
    else:receipts.write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':originals(Path(sys.argv[1]))
