"""S277. Dual-identity acquisition of Lee et al. source and matched release tables."""
from pathlib import Path
import sys,hashlib,json,subprocess,tarfile,tempfile,requests,time,threading,os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from external_sources import ROOT,checked
from nemar_screen import HOST,fetch
DOI='10.3389/fnhum.2024.1320457'
STUDIES={'BS':('BluetoothSpeaker',204,'v1.0.4'),'DL':('Doorlock',208,'v1.0.4'),
      'EL':('ElectricLight',223,'v1.1.0'),'AC':('AirConditioner',222,'v1.0.4'),'TV':('TV',213,'v1.0.4')}
PUB=ROOT/'catalog/source_Appliance.csv'
TREE='656b4eba6bc4cb53eecd58420eebd94acd81c866'
def gitid(data):
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
def metadata(r):
    p=r['path']
    return p in {'README.md','CHANGES','dataset_description.json','task-p300_events.json',
        'sourcedata/README.md','sourcedata/sourcedata_provenance.json'} or p.startswith('code/') or (
        p.startswith('sub-') and p.endswith(('_channels.tsv','_eeg.json','_events.tsv','_events.json','_eeg.vmrk','_eeg.vhdr'))) or (
        p.startswith('sourcedata/') and p.endswith('_scans.tsv'))

def readgit(base,dataset,version,meta):
    """Read only selected regular blobs in a short-lived public tag clone."""
    chosen={r['file']:r for r in meta}
    if len(chosen)!=len(meta):raise ValueError
    need=[(base/r['file'],r)for r in meta if not (base/r['file']).exists()]
    if need:
        with tempfile.TemporaryDirectory(dir=base.parent)as tmp:
            subprocess.run(['git','clone','-q','--depth=1','--no-checkout','--single-branch','--branch',version,
                f'https://github.com/nemarDatasets/{dataset}.git',tmp],check=True)
            head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=tmp).decode().strip()
            (base.parent/(dataset+'-commit.txt')).write_text(head+'\n')
            with subprocess.Popen(['git','archive','--format=tar','HEAD'],cwd=tmp,stdout=subprocess.PIPE)as run:
                with tarfile.open(mode='r|',fileobj=run.stdout)as archive:
                    for e in archive:
                        if e.name not in chosen or not e.isfile():continue
                        f=base/e.name
                        b=archive.extractfile(e).read()
                        if chosen[e.name]['identity']=='gitblob:'+gitid(b):
                            f.parent.mkdir(parents=True,exist_ok=True)
                            f.write_bytes(b)
                run.stdout.read()
                if run.wait():raise ValueError('git archive')
    for row in meta:
        f=base/row['file']
        if not f.exists():fetch(row['url'],f)
        row['sha256']=checked(f,row)

def catalog(base):
    d=base/'research/s277'
    folder=base/'s277meta';folder.mkdir(exist_ok=True)
    gh=d/'github.json'
    if not gh.exists():fetch('https://api.github.com/repos/jml226/Home-Appliance-Control-Dataset/git/trees/'+TREE+'?recursive=1',gh)
    h=json.loads(gh.read_bytes())
    assert not h['truncated']and h['sha']==TREE
    tree={v['path']:v for v in h['tree']if v['type']=='blob'}
    assert tree['README.md']['sha']=='6c7bacca1831d6cc6d058bf240a5c72dfd1bebf2'
    allrows=[];report=[];origin=set()
    for key,(name,id,ver)in STUDIES.items():
        tag=f'nm{id:06}';url=HOST+tag+'/'+ver+'/'
        f=d/tag/'manifest.json'
        items=json.loads(fetch(url+'manifest.json',f))
        rows=[];meta=[]
        for v in items:
            path=v['path']
            raw=path.startswith('sourcedata/')and path.endswith('.mat')
            if not raw and not metadata(v):continue
            assert v['bytes_url']==url+path and not Path(path).is_absolute() and '..'not in Path(path).parts
            alg={'git':'gitblob','sha256':'sha256'}[v['checksum_algorithm']]
            u=dict(dataset='Appliance-'+key,file=path,bytes=int(v['size']),identity=alg+':'+v['checksum'],url=v['bytes_url'])
            if raw:
                s=name+'/'+path.split('/',1)[1]
                assert tree[s]['size']==u['bytes'] and alg=='sha256'
                rows.append(dict(**u,repository=s,author_blob=tree[s]['sha'],reference=DOI,license='CC-BY-4.0'))
                origin.add(s)
            else:meta.append(u)
        dest=folder/tag;dest.mkdir(exist_ok=True)
        readgit(dest,tag,ver,meta)
        m=json.loads((dest/'dataset_description.json').read_bytes())
        assert m['DatasetDOI']=='10.82901/nemar.'+tag and 'v'+m['Version']==ver and m['License']=='CC-BY-4.0'
        assert any(x.get('DOI')==DOI for x in m['SourceDatasets'])
        p=json.loads((dest/'sourcedata/sourcedata_provenance.json').read_bytes())
        s={'sourcedata/'+u['file']:u for u in p['files']}
        assert len(s)==len(p['files'])
        assert all('sha256:'+s[v['file']]['sha256']==v['identity'] and s[v['file']]['bytes']==v['bytes']for v in rows)
        tabs=pd.DataFrame(meta).sort_values('file')
        g=folder/(tag+'.csv');tabs.to_csv(g,index=False)
        report.append(dict(cohort=key,nemar=tag,version=ver,records=len(rows),size=sum(v['bytes']for v in rows),
                           raw_paths=len(s),metadata=len(meta),events=tabs.file.str.endswith('_events.tsv').sum(),
                           release_commit=(folder/(tag+'-commit.txt')).read_text().strip(),
                           manifest_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                           metadata_sha256=hashlib.sha256(g.read_bytes()).hexdigest()))
        allrows+=rows;print(key,len(rows),len(meta),flush=True)
    assert origin=={k for k in tree if k.endswith('.mat')}and len(origin)==len(allrows)==4354
    pd.DataFrame(allrows).to_csv(PUB,index=False)
    pd.DataFrame(report).to_csv(ROOT/'catalog/appliance_sources.csv',index=False)

LOCAL=threading.local()
def retrieve(job):
    base,row=job
    dest=base/'ms'/row['dataset']/row['file']
    if not dest.exists():
        if not hasattr(LOCAL,'client'):LOCAL.client=requests.Session()
        dest.parent.mkdir(parents=True,exist_ok=True)
        urls=[row['url'],'https://raw.githubusercontent.com/jml226/Home-Appliance-Control-Dataset/main/'+row['repository']]
        for i in range(8):
            try:
                with LOCAL.client.get(urls[i%2],headers={'Accept-Encoding':'identity'},timeout=(18,120))as r:
                    r.raise_for_status()
                    b=r.content
                if len(b)!=row['bytes'] or 'sha256:'+hashlib.sha256(b).hexdigest()!=row['identity']:
                    raise ValueError('source SHA')
                assert gitid(b)==row['author_blob']
                tmp=dest.with_suffix('.part');tmp.write_bytes(b);tmp.replace(dest)
                break
            except (ValueError,requests.RequestException):
                if i==7:raise IOError('unavailable or wrong digest '+row['file'])from None
                time.sleep(min(2**(i+1),60))
    assert gitid(dest.read_bytes())==row['author_blob']
    assert 'sha256:'+checked(dest,row)==row['identity']
    return row['bytes']
def raw(base,groups,workers):
    q=pd.read_csv(PUB)
    with ThreadPoolExecutor(workers)as pool:
        for cohort in groups:
            r=q[q.dataset=='Appliance-'+cohort].to_dict('records')
            assert r and len({v['file']for v in r})==len(r)
            sizes=list(pool.map(retrieve,[(base,row)for row in r]))
            print(cohort,len(sizes),sum(sizes),'source and archive identities verified',flush=True)
if __name__=='__main__':
    if sys.argv[2]=='plan':catalog(Path(sys.argv[1]))
    else:raw(Path(sys.argv[1]),sys.argv[2].split(','),int(sys.argv[3]))
