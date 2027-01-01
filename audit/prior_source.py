"""S781 public source checks. Keep the credited release intact and private."""
from first_order import BASE
import requests,json,hashlib,zipfile
from pathlib import PurePosixPath

D=BASE/'s781meta'
RAW=BASE/'s781source'
LINK='https://zenodo.org/api/records/25157115'
IDENT='10.5281/zenodo.25157115'
ARCHIVE='LLM-BCI-Fusion-v1.0.0.zip'
FILE=RAW/ARCHIVE
CHECK='aecc6788385967c867a2d79d8f5f99c4'


def obtain():
    D.mkdir(exist_ok=True)
    if not (D/'record').exists():
        r=requests.get(LINK,timeout=30);r.raise_for_status();(D/'record').write_bytes(r.content)
    z=json.loads((D/'record').read_bytes())
    assert z['doi']==IDENT and z['metadata']['license']['id']=='cc-by-4.0'
    f,=z['files']
    assert f['key']==ARCHIVE and f['checksum']=='md5:'+CHECK and f['size']==26569338
    assert f['links']['self']==LINK+'/files/'+ARCHIVE+'/content'
    RAW.mkdir(exist_ok=True)
    if not FILE.exists():
        for uri in [f['links']['self'],'https://zenodo.org/records/25157115/files/'+ARCHIVE+'?download=1']:
            try:
                r=requests.get(uri,timeout=(15,80));r.raise_for_status()
                if hashlib.md5(r.content).hexdigest()==CHECK:
                    FILE.write_bytes(r.content);break
            except requests.RequestException:continue
    assert FILE.stat().st_size==f['size']
    assert hashlib.md5(FILE.read_bytes()).hexdigest()==CHECK
    with zipfile.ZipFile(FILE)as archive:
        assert all('..'not in PurePosixPath(i).parts and not i.startswith('/')for i in archive.namelist())
        assert sum(i.file_size for i in archive.infolist())<1_000_000_000
        assert archive.testzip()is None
        print('files',len(archive.namelist()),'sha256',hashlib.sha256(FILE.read_bytes()).hexdigest())
        print([i for i in archive.namelist()if '/data/'in i][:12])


if __name__=='__main__':obtain()
