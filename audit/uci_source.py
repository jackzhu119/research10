"""S317. Cache only the UCI originals in volatile staging for private Drive verification."""
from pathlib import Path
import requests
import os,sys,json,zipfile,hashlib
BASE=Path(os.environ.get('SHM','/dev/shm/r10tmp'))
META=BASE/'research/s317uci'
DATA=BASE/'uci-s317'
ROOT=Path(__file__).resolve().parents[1]
NAMES={54:'isolet',128:'japanese+vowels',152:'connectionist+bench+vowel+recognition+deterding+data',195:'spoken+arabic+digit'}
def fetch(i):
    META.mkdir(parents=True,exist_ok=True)
    DATA.mkdir(parents=True,exist_ok=True)
    f=META/f'{i}.json'
    if not f.exists():
        r=requests.get('https://archive.ics.uci.edu/api/dataset',params={'id':i},timeout=40)
        r.raise_for_status();f.write_bytes(r.content)
    d=json.loads(f.read_bytes())['data']
    file=DATA/f'{i}.zip'
    url='https://archive.ics.uci.edu/static/public/'+str(i)+'/'+NAMES[i]+'.zip'
    if not file.exists():
        r=requests.get(url,timeout=90)
        r.raise_for_status()
        if not r.content.startswith(b'PK'):raise ValueError(('not a zip',r.status_code))
        file.write_bytes(r.content)
    with zipfile.ZipFile(file)as z:
        assert z.testzip()is None
        entries=[dict(name=j.filename,size=j.file_size,crc32=f'{j.CRC:08x}')for j in z.infolist()]
        assert len(entries)>0
    obs=dict(id=i,name=d['name'],url=url,doi=d['dataset_doi'],archive_bytes=file.stat().st_size,
         sha256=hashlib.sha256(file.read_bytes()).hexdigest(),entries=entries)
    (DATA/f'{i}.json').write_text(json.dumps(obs,indent=1)+'\n')
    print(i,d['name'],file.stat().st_size,[j['name']for j in entries][:10],flush=True)
def release(i):
    rec=ROOT.parent/'scratch/drive/jobs/UCI-Voice-317.reassembled'
    if not rec.exists():raise FileNotFoundError('Drive receipt required')
    file=DATA/f'{i}.zip'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads((DATA/f'{i}.json').read_text())['sha256']
    return zipfile.ZipFile(file)
if __name__=='__main__':
    for i in NAMES:
        try:fetch(i)
        except Exception as e:print(type(e).__name__,str(e)[:160],flush=True)
