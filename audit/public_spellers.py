"""S483. Public source ledger for external P300 studies. Data stay on private Drive."""
from pathlib import Path
import json,sys,re,hashlib,concurrent.futures,os
from nemar_screen import fetch,CATALOG,HOST
from appliance_source import readgit
from external_sources import checked
from first_order import BASE,tab
from rotation_decomposition import save

FOLDER=BASE/'s483source'
PINS={'nm001791':'v1.0.3','nm001156':'v1.0.7','nm000262':'v1.0.2','nm000272':'v1.1.0','nm001783':'v1.1.1'}
SKIP={'nm000259':'Speier already in S380','nm001192':'S282 metadata, auditory','on005028':'No event TSV, requires BCI2000 source conversion'}
EXTRA={'nm000259':'v1.1.0','nm001192':'v1.0.2','on005028':'v1.0.0'}


def scan():
    n=0;count=None
    while count is None or n<count:
        page=json.loads(fetch(CATALOG+f'?limit=100&offset={n}',FOLDER/f'nemar{n}.json'))
        assert n==page['offset']and len(page['datasets'])
        n+=len(page['datasets'])
        count=page['total_count']
    for g,v in {**PINS,**EXTRA}.items():fetch(HOST+g+'/'+v+'/manifest.json',FOLDER/g/'manifest.json')


def rows(g):
    version=(PINS|EXTRA)[g]
    data=json.loads((FOLDER/g/'manifest.json').read_text())
    values=[]
    for s in data:
        p=s['path']
        if Path(p).is_absolute()or '..'in Path(p).parts:raise ValueError('path traversal')
        base=HOST+g+'/'+version+'/'
        if not s.get('bytes_url','').startswith(base):raise ValueError('different source')
        alg={'git':'gitblob','sha256':'sha256'}[s['checksum_algorithm']]
        values.append(dict(dataset=g,file=p,bytes=int(s['size']),url=s['bytes_url'],
                           identity=alg+':'+s['checksum']))
    assert len(values)==len(set(q['file']for q in values))
    return values


def metadata(g):
    selected=[]
    for r in rows(g):
        p=r['file']
        if not r['identity'].startswith('gitblob:'):continue
        if p in ('dataset_description.json','README.md','LICENSE','CHANGES','participants.tsv',
                 'participants.json','sourcedata/sourcedata_provenance.json')or (
                p.endswith(('_eeg.json','_events.tsv','_events.json','_channels.tsv','_eeg.vhdr','_eeg.vmrk')) and
                (p.startswith('sub-')or '/'not in p)):
            selected.append(r)
    readgit(FOLDER/g,g,PINS[g],selected)
    return selected


def receipt(g):
    v=metadata(g)
    events=[x for x in v if x['file'].endswith('_events.tsv')]
    previous=FOLDER/(g+'-commit.txt')
    if not re.fullmatch(r'[0-9a-f]{40}',previous.read_text().strip()):raise ValueError('release pin')
    label=json.loads((FOLDER/g/'dataset_description.json').read_text())
    return dict(dataset=g,version=PINS[g],doi='10.82901/nemar.'+g,
         commit=previous.read_text().strip(),title=label['Name'].replace('\n',' '),
         license=label.get('License','see release'),files=len(v),bytes=sum(k['bytes']for k in v),
         events=len(events),event_subjects=len(set(r['file'].split('/')[0]for r in events)),
         manifest=hashlib.sha256((FOLDER/g/'manifest.json').read_bytes()).hexdigest(),
         data_pin=hashlib.sha256('\n'.join(r['sha256']for r in v).encode()).hexdigest())


if __name__=='__main__':
    if 'scan'in sys.argv:scan()
    info=[]
    with concurrent.futures.ThreadPoolExecutor(3)as pool:
        handles=[pool.submit(receipt,g)for g in PINS]
        for h in handles:
            r=h.result()
            print(r['dataset'],r['event_subjects'],r['events'],r['bytes'],flush=True)
            info.append(r)
    tab(483,'releases',info)
