"""Check public release records and license before acquiring any new raw data."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,requests,hashlib
from first_order import BASE,ROOT
from nemar_screen import CATALOG,HOST
from impact_search import D

EXTRA={'rest.json':'https://api.datacite.org/dois/10.12751/g-node.r1qcqe',
       'gap.json':'https://api.datacite.org/dois/10.5281/zenodo.25149256',
       'bci.json':'https://api.datacite.org/dois/10.82901/nemar.nm000569',
       'bci_meta.json':CATALOG+'/nm000569',
       'trial3.html':'https://www.bbci.de/competition/iii/results/index.html',
       'graz_sol.zip':'https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip',
       'graz_sol2.zip':'https://www.bbci.de/competition/iv/results/ds2b/true_labels.zip'}


def one(job):
    k,u=job
    f=D/k
    if not f.exists():
        r=requests.get(u,timeout=40)
        if not r.ok:return k,r.status_code
        f.write_bytes(r.content)
    return k,len(f.read_bytes())


if __name__=='__main__':
    with ThreadPoolExecutor(4)as pool:
        for row in pool.map(one,EXTRA.items()):print(row,flush=True)
    for key in ('bci.json','rest.json'):
        x=json.loads((D/key).read_text())['data']['attributes']
        print(key,x['url'],x.get('version'),[(r.get('relationType'),r.get('relatedIdentifier'))for r in x['relatedIdentifiers']][:5])
