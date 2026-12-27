"""S495-496. Restore author prompts, public source files, and related setup documentation."""
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,re,sys
from first_order import BASE,tab
from public_spellers import rows
from external_sources import retrieve
from nemar_screen import fetch

FOLDER=BASE/'s496source'
K='nm001156'
P='nm001783'


def getdocs():
    for z,k in [(30084,'0146282'),(838543,'0181584')]:
        s=json.loads(fetch(f'https://zenodo.org/api/records/{z}',FOLDER/f'{z}.json'))
        if s['doi']!=f'10.5281/zenodo.{z}':raise ValueError('original DOI')
        for a in s['files']:
            if a['key'].lower().endswith(('.pdf','.txt')):
                retrieve((FOLDER,dict(file=a['key'],url=a['links']['self'],dataset=str(z),
                    bytes=a['size'],identity=a['checksum'])))
        url='https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.'+k+'&type=manuscript'
        fetch(url,FOLDER/(k+'.xml'))
    url='https://journals.plos.org/plosone/article/figure/image?size=large&id=10.1371/journal.pone.0146282.g001'
    fetch(url,FOLDER/'design.png')
    tab(495,'publisher',[dict(file=f.name,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
           for f in sorted(FOLDER.rglob('*'))if f.is_file() and f.suffix in ('.json','.png','.xml','.txt','.pdf')
             and not f.name.endswith('_eeg.json')])


def waitlist():
    data=json.loads((FOLDER/'30084.json').read_text())
    if data['metadata']['license']['id']!='cc-zero':raise ValueError('release terms')
    v=[]
    for a in data['files']:
        k=a['key']
        if not k.endswith('.set'):continue
        if not re.fullmatch(r'Subject\d{2}[-_][sS]ession0[1-4].set',k):raise ValueError('archive naming')
        link=a['links']['self']
        if link!='https://zenodo.org/api/records/30084/files/'+k+'/content':raise ValueError('source')
        v.append(dict(dataset='30084',file=k,url=link,bytes=a['size'],identity=a['checksum']))
    if len(v)!=39:raise ValueError('number of raw sessions')
    u=[x for x in rows(P)if '_task-copyspelling_' in x['file']and x['file'].endswith('_eeg.eeg')]
    if not len(u)==18 or not all(x['identity'].startswith('sha256:')for x in u):raise ValueError('copy-spelling sources')
    return u+v


def go():
    getdocs()
    pool=waitlist()
    out=[]
    with ThreadPoolExecutor(4)as p:
        for item in p.map(retrieve,[(FOLDER,r)for r in pool]):
            out.append(item)
            if len(out)%10==0:print('checked',len(out),flush=True)
    assert len({x['sha256']for x in out})==len(out)
    # A combined digest pins all recording hashes without individual rows in public tables.
    audits=[]
    for key in (P,'30084'):
        files=[q for q in out if q['dataset']==key]
        dig=hashlib.sha256('\n'.join(q['sha256']for q in sorted(files,key=lambda t:t['file'])).encode()).hexdigest()
        audits.append(dict(source=key,files=len(files),total_bytes=sum(q['bytes']for q in files),sha256_of_hashes=dig))
    (FOLDER/'recordings.ndjson').write_text('\n'.join(json.dumps(x,sort_keys=True)for x in out)+'\n')
    tab(496,'signals',audits)
    print(audits)


if __name__=='__main__':go()
