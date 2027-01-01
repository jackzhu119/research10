"""Access the original dry-cVEP study in transient memory, verify published size and file digest."""
from pathlib import Path
import os,hashlib,requests,time
P=Path(os.environ['SHM'])/'s772original'
SRC='https://ndownloader.figshare.com/files/7555444'
NAME='dry_cVEP_dataset.rar'
N=1535603000
MD5='f15fdc66b3b38177bfcf1886642e16d7'


def get():
    assert P.resolve().is_relative_to('/dev/shm')
    P.mkdir(exist_ok=True)
    f=P/NAME;tmp=P/(NAME+'.part')
    for k in range(6):
        if f.exists():break
        lo=tmp.stat().st_size if tmp.exists()else 0
        if lo==N:break
        try:
            url=SRC if k%2==0 else 'https://figshare.com/ndownloader/files/7555444'
            with requests.get(url,timeout=(30,180),stream=True,
               headers={'Range':f'bytes={lo}-'}if lo>0 else {})as r:
                r.raise_for_status()
                if r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {lo}-')
                else:lo=0
                print('range',lo,'status',r.status_code,'bytes',r.headers.get('Content-Length'),flush=True)
                with tmp.open('ab'if lo else'wb')as g:
                    for b in r.iter_content(1024*1024):
                        g.write(b)
                        assert g.tell()<=N
                if tmp.stat().st_size==N:break
        except requests.RequestException as exc:
            print(type(exc).__name__,flush=True);time.sleep(12)
    p=f if f.exists()else tmp
    assert p.stat().st_size==N
    with p.open('rb')as g:assert hashlib.file_digest(g,'md5').hexdigest()==MD5
    if p!=f:p.replace(f)
    with f.open('rb')as g:print('verified',N,hashlib.file_digest(g,'sha256').hexdigest(),flush=True)


if __name__=='__main__':get()
