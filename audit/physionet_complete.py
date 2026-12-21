"""S129. Supplement the two unilateral tasks from the complete versioned ZIP."""
from pathlib import Path
from collections import Counter
import requests,sys,csv,hashlib,zipfile,shutil
from physionet_source import digest,SOURCE
URL='https://physionet.org/static/published-projects/eegmmidb/eeg-motor-movementimagery-dataset-1.0.0.zip'
def download(path):
    if path.is_file() and zipfile.is_zipfile(path):return
    tmp=path.with_suffix('.partial')
    for attempt in range(5):
        n=tmp.stat().st_size if tmp.exists() else 0
        try:
            with requests.get(URL,stream=True,headers={'Range':f'bytes={n}-'} if n else {},timeout=(20,100)) as r:
                r.raise_for_status()
                if r.status_code==206:
                    if not r.headers.get('content-range','').startswith(f'bytes {n}-'):raise ValueError('Bad content range')
                else:n=0
                with tmp.open('ab' if n else 'wb') as g:
                    for b in r.iter_content(1<<20):g.write(b)
            if not zipfile.is_zipfile(tmp):raise IOError('Incomplete ZIP')
            tmp.replace(path);return
        except requests.RequestException:
            if attempt>=4:raise
    raise IOError('Incomplete ZIP')
def run(base,originals,archive,dest):
    with (originals/'SHA256SUMS.txt').open('rb') as g:
        assert hashlib.file_digest(g,'sha256').hexdigest()==SOURCE['SHA256SUMS.txt']
    ledger={k:h for h,k in (r.split() for r in (originals/'SHA256SUMS.txt').read_text().splitlines() if r.strip())}
    base.mkdir(exist_ok=True,parents=True)
    dest.mkdir(exist_ok=True,parents=True)
    download(archive)
    rec=[];count=Counter();size=0;seen=set()
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            if m.is_dir():continue
            key='/'.join(m.filename.split('/')[-2:])
            if not key.endswith(('.edf','.edf.event')):continue
            assert key in ledger and key not in seen
            seen.add(key)
            f=Path(key);b=z.read(m);h=digest(b)
            assert h==ledger[key]
            size+=len(b);k=int(f.name[5:7])
            if k in (3,4,7,8,11,12):
                assert h==digest((originals/f.name).read_bytes())
                count['unilateral']+=1
            else:
                (base/f.name).write_bytes(b)
                rec.append(dict(source=key,sha256=h,bytes=len(b)))
                count['baseline' if k<=2 else 'bilateral']+=1
    assert count=={'unilateral':1308,'baseline':436,'bilateral':1308},count
    assert seen=={k for k in ledger if k.endswith(('.edf','.edf.event'))}
    with (dest/'source.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rec[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(sorted(rec,key=lambda x:x['source']))
    with archive.open('rb') as g:
        h=hashlib.file_digest(g,'sha256').hexdigest()
    (dest/'archive.sha256').write_text(h+'  '+URL+'\n')
    print(count,size,archive.stat().st_size,h)
if __name__=='__main__':run(*map(Path,sys.argv[1:5]))
