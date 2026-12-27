"""S505. Fetch the paired EDF exports of the same collection for alignment only."""
from concurrent.futures import ThreadPoolExecutor
from language_acquire import rows,ID
from first_order import BASE,tab
from external_sources import retrieve
import hashlib,json

EDF=BASE/'s505source'


def get():
    files=[q for q in rows(ID)if q['file'].endswith('_eeg.edf')]
    assert len(files)==105 and all(q['identity'].startswith('sha256:')for q in files)
    out=[]
    with ThreadPoolExecutor(4)as p:
        for q in p.map(retrieve,[(EDF,r)for r in files]):
            out.append(q)
            if len(out)%20==0:print(len(out),flush=True)
    assert len({q['sha256']for q in out})==len(out)
    d=EDF/'manifest.ndjson'
    d.write_text('\n'.join(json.dumps(q,sort_keys=True)for q in out)+'\n')
    tab(505,'source',[dict(release=ID,files=len(out),bytes=sum(q['bytes']for q in out),
                            sha256=hashlib.sha256(d.read_bytes()).hexdigest())])


if __name__=='__main__':get()
