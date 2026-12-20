"""Pinned publisher inputs. CC BY 4.0 Stieger et al. doi:10.6084/m9.figshare.13123148.v1."""
import sys,json,os,csv,hashlib,re
from pathlib import Path
from forenzo_source import RecoverableRangeFile
ROOT=Path(__file__).resolve().parents[1]

def rows():
    with (ROOT/'catalog/stieger_v1.csv').open() as f:
        m={}
        for r in csv.DictReader(f):
            k=tuple(map(int,re.fullmatch('S([0-9]+)_Session_([0-9]+).mat',r['name']).groups()))
            assert len(bytes.fromhex(r['publisher_md5']))==16
            m[k]=dict(id=int(r['id']),name=r['name'],size=int(r['bytes']),trials=int(r['trials']),
                      md5=r['publisher_md5'],trial_sha256=r['trial_sha256'],
                      download_url='https://ndownloader.figshare.com/files/'+r['id'])
        assert len(m)==598
        return m

def download(folder,m):
    folder.mkdir(exist_ok=True,parents=True)
    name=folder/m['name']
    partial=name.with_suffix('.part')
    if not name.exists():
        with RecoverableRangeFile(m) as source,partial.open('wb') as f:
            for i in range(0,m['size'],64*1024**2):
                f.write(source.retrieve(i,min(i+64*1024**2,m['size'])))
        assert partial.stat().st_size==m['size']
        with partial.open('rb') as fh:
            if hashlib.file_digest(fh,'md5').hexdigest()!=m['md5']:
                raise ValueError('publisher checksum mismatch')
        partial.replace(name)
    else:
        assert name.stat().st_size==m['size']
        with name.open('rb') as fh:
            assert hashlib.file_digest(fh,'md5').hexdigest()==m['md5']
    with name.open('rb') as fh:
        sha=hashlib.file_digest(fh,'sha256').hexdigest()
    return name,sha

if __name__=='__main__':
    assert __debug__
    path,h=download(Path(sys.argv[1]),rows()[int(sys.argv[2]),int(sys.argv[3])])
    print(path.name,path.stat().st_size,h)
