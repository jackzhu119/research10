"""S516. Acquire all CC0 BCI-FIT electrophysiology objects from a fixed public manifest."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
from first_order import BASE,tab
from clinical_sources import rows
from external_sources import retrieve,checked

SOURCE=BASE/'s516source'
ID='on007720'


def objects():
    files=rows(ID)
    wanted=[v for v in files if v['file'].endswith(('_eeg.eeg','_eeg.vhdr','_eeg.vmrk'))]
    if not len(wanted)==371*3 or not all(a['identity'].startswith('sha256:')for a in wanted):
        raise ValueError('unexpected object identity')
    for ext in ['.eeg','.vhdr','.vmrk']:
        assert sum(x['file'].endswith(ext)for x in wanted)==371
    return wanted


def task(a):
    root=SOURCE
    return retrieve((root,a))


def get():
    out=[]
    with ThreadPoolExecutor(6)as pool:
        for a in pool.map(task,objects()):
            out.append(a)
            if len(out)%100==0:print(len(out),flush=True)
    for r in out:
        assert checked(SOURCE/ID/r['file'],r)==r['sha256']
    ledger=SOURCE/'manifest.ndjson'
    ledger.write_text('\n'.join(json.dumps(v,sort_keys=True)for v in out)+'\n')
    records=[]
    for ext in ('.eeg','.vhdr','.vmrk'):
        h=[v for v in out if v['file'].endswith(ext)]
        records.append(dict(study=ID,extension=ext,files=len(h),unique=len(set(v['sha256']for v in h)),
                size=sum(v['bytes']for v in h),sha256=sha256(''.join(v['sha256']for v in h).encode()).hexdigest()))
    tab(516,'release',records)
    print(records,flush=True)


if __name__=='__main__':get()
