"""Full original ZIP byte ranges with end-to-end publisher digest verification."""
from quiet_zen import ZLIST,M,chunk,directory
from first_order import BASE,ROOT,tab
import zipfile,io,os,hashlib,time,sys,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed

SIZE=24*2**20
PER=32
RAW=BASE/'s608pack'
CHECKS=['2e9168e2fc36d25d576138450e333363','efe7140ca3890be011a54cd24114be06',
        'b85ac32ecf8be018fa82322029305cde','5257af4124d53d8303a18ac81d572019']


def layout(d):
    if d not in (1,2,3,4):raise ValueError('Only EEG archives')
    r=ZLIST[d-1]
    assert r['key'].startswith('d'+str(d)+'_') and r['checksum']=='md5:'+CHECKS[d-1]
    n=r['size']
    return [(RAW/f'd{d}'/f'part{i//PER:02d}'/f'b{i:04d}.bin',a,min(a+SIZE,n))
            for i,a in enumerate(range(0,n,SIZE))]


def acquire(d,workers=5):
    plan=layout(d)
    total=sum(b-a for p,a,b in plan if not p.exists())
    if total+400*2**20>shutil.disk_usage(BASE).free:raise OSError('Not enough temporary RAM')
    r=ZLIST[d-1]
    def task(arg):
        p,a,b=arg
        if not p.exists():
            p.parent.mkdir(exist_ok=True,parents=True)
            f=p.with_suffix('.temp')
            try:
                f.write_bytes(chunk(r,a,b,160))
                f.replace(p)
            finally:f.unlink(missing_ok=True)
        if p.stat().st_size!=b-a:raise ValueError('Bad transmitted size')
        return b-a
    tm=time.monotonic()
    with ThreadPoolExecutor(workers)as ex:
        work=[ex.submit(task,a)for a in plan]
        trans=0;errors=0
        for i,t in enumerate(as_completed(work),1):
            try:trans+=t.result()
            except Exception as e:
                print('failed',work.index(t),type(e).__name__,flush=True)
                errors+=1
            if i%16==0 or i==len(plan):print(d,i,len(plan),trans,round(time.monotonic()-tm),flush=True)
    if errors:raise IOError(f'{errors} missing ranges')
    manifest(d)


class Parts(io.RawIOBase):
    def __init__(self,d):
        super().__init__()
        self.pos=0
        self.plan=layout(d)
        self.size=self.plan[-1][-1]

    def tell(self):return self.pos
    def seekable(self):return True
    def readable(self):return True
    def seek(self,n,whence=0):
        p=n+[0,self.pos,self.size][whence]
        if p<0:raise OSError('Negative offset')
        self.pos=p
        return self.pos

    def read(self,n=-1):
        stop=min(self.size,self.pos+n) if n>=0 else self.size
        z=bytearray()
        while self.pos<stop:
            p,a,b=self.plan[self.pos//SIZE]
            want=min(b,stop)-self.pos
            with p.open('rb')as f:
                f.seek(self.pos-a)
                v=f.read(want)
            if len(v)!=want:raise EOFError('Missing bytes')
            self.pos+=want;z.extend(v)
        return bytes(z)


def manifest(d):
    raw=ZLIST[d-1]
    sha=hashlib.sha256();md=hashlib.md5()
    for p,a,b in layout(d):
        v=p.read_bytes()
        assert len(v)==b-a
        sha.update(v);md.update(v)
    assert md.hexdigest()==CHECKS[d-1]
    with zipfile.ZipFile(Parts(d))as z:
        entries=directory(raw)
        assert [vars0(p) for p in entries]==[vars0(p)for p in z.infolist()]
        assert z.testzip() is None
    rec=dict(release='10.5281/zenodo.15454355',license='CC-BY-4.0',file=raw['key'],members=len(entries),
        original_bytes=raw['size'],sha256=sha.hexdigest(),checks=raw['checksum'],chunks=len(layout(d)),
        gdf=sum(x.filename.endswith('.gdf') for x in entries))
    tab(608,f'zip{d}',[rec]);print('verified',d,rec['gdf'],rec['sha256'],flush=True)


def vars0(v):
    return v.filename,v.header_offset,v.compress_size,v.file_size,v.CRC


if __name__=='__main__':acquire(*map(int,sys.argv[1:]))
