"""Pin BIDS orders and metadata, separate reference and untouched event arrays."""
from pathlib import Path
from tempfile import TemporaryDirectory
import concurrent.futures, hashlib, json, re, sys, zipfile
import pandas as pd
from appliance_source import readgit,gitid
from nemar_screen import ROOT,HOST

def pin(raw):return hashlib.sha256(raw).hexdigest()
def is_event(p):
    return p.startswith("sub-") and p.endswith('_events.tsv')

def selected(p):
    if '/' not in p and p.lower().startswith(('readme','changes','license','dataset_description.')):
        return True
    return is_event(p) or p.endswith(('_events.json','_eeg.json','_meg.json','_channels.tsv')) and (
            p.startswith("sub-") or '/' not in p)

def participants(rows):
    subj=sorted({p.split('/')[0]for p in rows if is_event(p)})
    return {s:'ref' if j<len(subj)*2//3 else 'rep' for j,s in enumerate(subj)}

def plan(base):
    return pd.read_csv(ROOT/'catalog/replay_candidates.csv',keep_default_na=False).to_dict('records')

def manifest(base,r):
    ident=r['dataset'];v=r['version']
    m=(base/'research/s282cat'/ident/'manifest.json').read_bytes()
    assert pin(m)==r['sha256']
    return json.loads(m)

def archive(base,r):
    ident=r['dataset'];v=r['version']
    rows=manifest(base,r)
    keep=[]
    for u in rows:
        p=u['path']
        if not selected(p):continue
        assert not Path(p).is_absolute() and '..' not in Path(p).parts and u['bytes_url']==HOST+ident+'/'+v+'/'+p
        assert u['checksum_algorithm']=='git'
        keep.append(dict(file=p,url=u['bytes_url'],bytes=u['size'],identity='gitblob:'+u['checksum']))
    out=base/'s282meta'
    out.mkdir(exist_ok=True,parents=True)
    q=out/(ident+'.zip')
    split=participants([x['file']for x in keep])
    if not q.exists():
        with TemporaryDirectory(dir=base)as tmp:
            tmp=Path(tmp)
            dest=tmp/ident;dest.mkdir()
            readgit(dest,ident,v,keep)
            sha=(tmp/(ident+'-commit.txt')).read_text().strip()
            assert re.fullmatch('[0-9a-f]{40}',sha)
            f=zipfile.ZipFile(q.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED)
            def add(p,data):
                z=zipfile.ZipInfo(p)
                f.writestr(z,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
            with f:
                add('release-git.txt',sha+'\n')
                add('released.json',json.dumps(keep,sort_keys=True,separators=(',',':')))
                for x in keep:add(x['file'],(dest/x['file']).read_bytes())
            q.with_suffix('.part').rename(q)
    with zipfile.ZipFile(q) as z:
        sha=z.read('release-git.txt').decode().strip()
        records=json.loads(z.read('released.json'))
        assert len(z.namelist())==2+len(records)==2+len(keep)
        for x,y in zip(keep,records):
            p=x['file']
            b=z.read(p)
            assert x['identity']=='gitblob:'+gitid(b) and x['bytes']==len(b)
            assert {**x,'sha256':pin(b)}==y
    ev=[x for x in keep if is_event(x['file'])]
    assert len(ev)==r['events']and sum(x['bytes']for x in ev)==r['event_bytes']
    result=dict(dataset=ident,version=v,concept=r['descriptor'],release_commit=sha,
        files=len(keep),bytes=sum(x['bytes']for x in keep),events=len(ev),recorded_subjects=len(split),
        ref=sum(x=='ref'for x in split.values()),rep=sum(x=='rep'for x in split.values()),release_pin=pin(q.read_bytes()))
    print(ident,len(ev),len(split),flush=True)
    return result

def events(base,ident,scope='ref'):
    assert scope in ('ref','rep')
    with zipfile.ZipFile(base/'s282meta'/(ident+'.zip'))as z:
        files=sorted([p for p in z.namelist()if is_event(p)])
        split=participants(files)
        for p in files:
            if split[p.split('/')[0]]==scope:yield p,z.read(p)

if __name__=='__main__':
    base=Path(sys.argv[1])
    with concurrent.futures.ThreadPoolExecutor(3)as pool:
        table=list(pool.map(lambda r:archive(base,r),plan(base)))
    pd.DataFrame(table).to_csv(ROOT/'catalog/replay_acquisition.csv',index=False)
