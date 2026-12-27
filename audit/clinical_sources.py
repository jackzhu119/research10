"""S515. Catalogue snapshots and reviewer-verifiable access paths, no publication of EEG rows."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from hashlib import sha256
import re,json,sys
import pandas as pd
from first_order import BASE,ROOT,tab
from nemar_screen import fetch,CATALOG,HOST
from appliance_source import readgit,gitid
from external_sources import retrieve

DIR=BASE/'s515catalog'
META=BASE/'s515meta'
REVIEW={
'on007720':('v1.0.0','new ALS acquisition, primary'),
'on003190':('v1.0.2','same author group and sample size as nm000262, assess overlap'),
'nm001810':('v1.0.2','shares author group with nm001791, assess overlap'),
'nm001449':('v1.0.7','same Guttmann-Flury cohort and task as a previous inventory, no independent count'),
'nm000210':('v1.0.3','virtual joint attention, related task but no keyboard request'),
'nm000201':('v1.1.0','mobile ERP experiment outside copy-spelling validation'),
'nm000203':('v1.0.0','auditory oddball, no copy-spelling request'),
'nm000205':('v1.0.4','collaborative RSVP, separate testing design'),
'nm001642':('v1.0.0','single participant, no independent between-user estimate')}
SELECT=['on007720','on003190','nm001810']
QUERY=r'P[- ]?300|BCI.*ERP|P3[- ]?BCI|ERP.*BCI|\bspeller|spelling|rapid serial visual|RSVP|communication.*interface|keyboard|copy[- ]task|virtual typing'


def catalog():
    where=DIR
    u=[]
    while True:
        n=len(u)
        b=json.loads(fetch(CATALOG+f'?limit=100&offset={n}',where/f'cat-{n}.json'))
        assert b['offset']==n and b['datasets']
        u+=b['datasets']
        if len(u)>=b['total_count']:break
    assert len(u)==len({a['dataset_id']for a in u})
    all_d={a['dataset_id']:a for a in u}
    m=[]
    for k,(v,note)in REVIEW.items():
        a=all_d[k]
        data=fetch(f'{HOST}{k}/{v}/manifest.json',DIR/f'{k}-manifest.json')
        rows=json.loads(data)
        m.append(dict(id=k,tag=v,name=a['name'],doi=a['doi'],origin=a.get('source_id'),reported_license=a['license'],
            registry_people=a['subject_count'],review=note,entries=len(rows),events=sum(q['path'].endswith('_events.tsv')for q in rows),
            binary=sum(q['path'].endswith(('.eeg','.bdf'))for q in rows),bytes=sum(q['size']for q in rows),
            sha256=sha256(data).hexdigest(),source=f'{HOST}{k}/{v}/manifest.json'))
    tab(515,'query',[dict(registered=len(u),title_hits=sum(bool(re.search(QUERY,t['name']or '',re.I))for t in u),
                      manual=len(m),read_metadata=len(SELECT),api=CATALOG)])
    tab(515,'access',m)
    return m


def rows(k):
    v=REVIEW[k][0]
    f=DIR/f'{k}-manifest.json'
    published=pd.read_csv(ROOT/'results/S515/access.csv').set_index('id')
    if sha256(f.read_bytes()).hexdigest()!=published.loc[k,'sha256']:raise ValueError('different release')
    out=[]
    for a in json.loads(f.read_bytes()):
        name=a['path']
        if Path(name).is_absolute()or '..'in Path(name).parts:raise ValueError('path')
        uri=a['bytes_url']
        if not uri.startswith(HOST+k+'/'+v+'/'):raise ValueError('source')
        alg={'git':'gitblob','md5':'md5','sha256':'sha256'}[a['checksum_algorithm']]
        out.append(dict(dataset=k,file=name,url=uri,identity=alg+':'+a['checksum'],bytes=int(a['size'])))
    assert len(out)==len(set(a['file']for a in out))
    return out


def info(k):
    tasks=rows(k)
    source=[a for a in tasks if a['identity'].startswith('gitblob:')and
        (a['file']in ('README.md','README','LICENSE','CHANGES','dataset_description.json')or
         a['file'].endswith(('_events.tsv','_channels.tsv','_events.json','_eeg.json','.vmrk')))]
    META.mkdir(exist_ok=True)
    readgit(META/k,k,REVIEW[k][0],source)
    f=META/(k+'-commit.txt')
    for q in source:
        b=(META/k/q['file']).read_bytes()
        if 'gitblob:'+gitid(b)!=q['identity']:raise ValueError('metadata integrity')
    e=[r for r in source if r['file'].endswith('_events.tsv')]
    assert len(e)==sum(a['file'].endswith('_events.tsv')for a in tasks)
    desc=json.loads((META/k/'dataset_description.json').read_bytes())
    return dict(id=k,tag_commit=f.read_text().strip(),bids_license=desc.get('License'),bids_doi=desc.get('DatasetDOI'),
       files=len(source),events=len(e),bytes=sum(a['bytes']for a in source),
       marker_digest=sha256(''.join(r['sha256']for r in e).encode()).hexdigest())


def run():
    print('review',len(catalog()),flush=True)
    with ThreadPoolExecutor(3)as p:meta=list(p.map(info,SELECT))
    tab(515,'metadata',meta)
    for h in meta:print(h['id'],h['bids_license'],h['bids_doi'],h['events'],h['bytes'])


if __name__=='__main__':run()
