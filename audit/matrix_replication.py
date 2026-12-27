"""S564. Release-level screening and frozen acquisition inventory."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import pandas as pd
from first_order import BASE, ROOT, tab
from nemar_screen import fetch, HOST
from appliance_source import readgit, gitid
from external_sources import retrieve

PATH = BASE/'s564catalog'
META = BASE/'s564meta'
VERSIONS = {'nm000323': 'v1.0.5', 'on006593': 'v1.0.0'}


def objects(dataset, verify=True):
    uri = HOST+dataset+'/'+VERSIONS[dataset]+'/'
    raw = fetch(uri+'manifest.json', PATH/(dataset+'-manifest.json'))
    if verify:
        d = pd.read_csv(ROOT/'results/S564/access.csv').set_index('dataset')
        assert d.loc[dataset, 'sha256'] == sha256(raw).hexdigest()
    out = []
    for row in json.loads(raw):
        f = row['path']
        if Path(f).is_absolute() or '..' in Path(f).parts or not row['bytes_url'].startswith(uri):
            raise ValueError("release path")
        alg = {'git':'gitblob','md5':'md5','sha256':'sha256'}[row['checksum_algorithm']]
        out.append(dict(dataset=dataset, file=f, url=row['bytes_url'],
                        identity=alg+':'+row['checksum'], bytes=row['size']))
    assert len(out) == len(set(a['file'] for a in out))
    return out


def read(dataset):
    v = VERSIONS[dataset]
    rows = objects(dataset, False)
    meta = [r for r in rows if r['file'] in ('dataset_description.json','README','README.md','LICENSE','CHANGES')
        or r['file'].endswith(('_events.tsv','_channels.tsv','_eeg.json','_events.json')) and '/et/' not in r['file']]
    git = [r for r in meta if r['identity'].startswith('gitblob:')]
    META.mkdir(exist_ok=True)
    readgit(META/dataset, dataset, v, git)
    for r in meta:
        if r['identity'].startswith('gitblob:'):
            assert 'gitblob:'+gitid((META/dataset/r['file']).read_bytes()) == r['identity']
        else:
            r.update(retrieve((META,r)))
    events = [r for r in meta if r['file'].endswith('_events.tsv')]
    desc = json.loads((META/dataset/'dataset_description.json').read_bytes())
    return dict(dataset=dataset, version=v, title=desc['Name'], license=desc.get('License'),
                doi=desc.get('DatasetDOI'), objects=len(rows), metadata=len(meta),
                events=len(events), binaries=sum(r['file'].endswith(('.eeg','.bdf')) for r in rows),
                binary_bytes=sum(r['bytes'] for r in rows if r['file'].endswith(('.eeg','.bdf'))),
                commit=(META/(dataset+'-commit.txt')).read_text().strip(),
                markers=sha256(''.join(r['sha256'] for r in events).encode()).hexdigest(),
                sha256=sha256((PATH/(dataset+'-manifest.json')).read_bytes()).hexdigest(),
                url=HOST+dataset+'/'+v+'/manifest.json')


if __name__ == '__main__':
    with ThreadPoolExecutor(2) as p:
        info = list(p.map(read, VERSIONS))
    tab(564,'access',info)
    print(pd.DataFrame(info)[['dataset','license','events','binary_bytes']].to_string(index=False))
