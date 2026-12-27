"""Restore OpenNeuro ds005028 BCI2000 sources via the immutable on005028 release."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,re,sys
from first_order import BASE,tab
from public_spellers import rows,EXTRA
from external_sources import retrieve
from appliance_source import readgit

ID='on005028'
HOME=BASE/'s502source'


def plan():
    HOME.mkdir(exist_ok=True)
    items=rows(ID)
    sel=[q for q in items if q['file']in ('README.md','dataset_description.json','CHANGES')]
    if not (HOME/(ID+'-commit.txt')).exists():readgit(HOME/ID,ID,EXTRA[ID],sel)
    for q in sel:
        b=(HOME/ID/q['file']).read_bytes()
        if q['identity']!='gitblob:'+hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest():
            raise ValueError('changed author metadata')
    assert 'CC0' in (HOME/ID/'README.md').read_text()
    files=[q for q in items if q['file'].endswith('_eeg.dat')]
    assert len(files)==105 and all(q['identity'].startswith('sha256:')for q in files)
    return files


def get():
    files=plan()
    rows=[]
    with ThreadPoolExecutor(4)as p:
        for a in p.map(retrieve,[(HOME,r)for r in files]):
            rows.append(a)
            if len(rows)%20==0:print('verified',len(rows),flush=True)
    d=HOME/'manifest.ndjson'
    d.write_text('\n'.join(json.dumps(z,sort_keys=True)for z in rows)+'\n')
    tab(502,'source',[dict(dataset=ID,version=EXTRA[ID],doi='10.82901/nemar.'+ID,
        tag_commit=(HOME/(ID+'-commit.txt')).read_text().strip(),files=len(rows),
        unique=len({q['sha256']for q in rows}),bytes=sum(q['bytes']for q in rows),
        sha256=hashlib.sha256(d.read_bytes()).hexdigest())])
    print('complete',len(rows))


if __name__=='__main__':get()
