"""Independent P300 source check: Mendeley 10.17632/vyczny2r4w.1, NEMAR v1.0.7.
No user data in requests. All raw source material held privately.
"""
import concurrent.futures as cf
from pathlib import Path
import sys,os,io,json,re,time,hashlib
from functools import lru_cache
import requests
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
D=BASE/'s658source'
SOURCE='https://data.nemar.org/nm000569/v1.0.7/'
PUB='https://data.mendeley.com/public-api/datasets/vyczny2r4w/'
URL={'mendeley_files.json':PUB+'files?folder_id=root&version=1',
     'mendeley_page.html':'https://data.mendeley.com/datasets/vyczny2r4w/1',
     'mendeley_info.json':'https://data.mendeley.com/public-api/datasets/vyczny2r4w?version=1',
     'moabb.py':'https://raw.githubusercontent.com/NeuroTechX/moabb/develop/moabb/datasets/yagan2023.py'}


@lru_cache(None)
def manifest():
    a=json.loads((D/'manifest.json').read_text())
    b={t['path']:t for t in a}
    assert len(b)==len(a)==1185
    return b


def fetch(rel):
    is_pub=rel in URL
    url=URL[rel]if is_pub else SOURCE+rel
    dest=D/rel if is_pub else D/'nm'/rel
    assert '..'not in rel and not rel.startswith('/')
    for it in range(3):
        try:
            if dest.is_file():b=dest.read_bytes()
            else:
                r=requests.get(url,timeout=(15,75),headers={'Accept':'application/json'}if rel.startswith('mendeley_')and rel.endswith('.json')else {})
                if is_pub and r.status_code in (404,403):return rel,r.status_code
                r.raise_for_status()
                b=r.content
            if not is_pub:
                x=manifest()[rel]
                assert url==x['bytes_url']and len(b)==x['size'],(len(b),x)
                s=x['checksum_algorithm']
                if s=='git':val=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
                else:val=hashlib.new(s,b).hexdigest()
                assert val==x['checksum']
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True,parents=True)
                dest.write_bytes(b)
            return rel,len(b)
        except Exception as e:
            if it==2:raise
            time.sleep(2*(1+it))


def pilot():
    files=['README.md','dataset_description.json']+[q for q in manifest()if re.search(r'sub-1_ses-0_task-p300_run-0_.*\.(tsv|json)$',q)]
    with cf.ThreadPoolExecutor(4)as pool:
        for r in pool.map(fetch,files+list(URL)):print(r,flush=True)


if __name__=='__main__':pilot()
