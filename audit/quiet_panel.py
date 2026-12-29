"""S608. Check eligibility of repeated hand imagery studies using source metadata only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests, re, json, hashlib, time, os
from first_order import BASE,ROOT
from urllib.parse import urlencode
M=BASE/'s608meta'
M.mkdir(exist_ok=True)
def grab(item):
    name,url=item
    f=M/name
    f.parent.mkdir(exist_ok=True,parents=True)
    if not f.exists():
        for t in range(3):
            try:
                with requests.get(url,timeout=(12,48))as r:
                    if r.status_code in (400,401,403,404,410,451):return (name,r.status_code)
                    r.raise_for_status()
                    if len(r.content)>38000000:raise ValueError('too large for a metadata request')
                    if name.endswith('.json'):r.json()
                    f.write_bytes(r.content)
                    break
            except Exception as e:
                if t==2:return (name,type(e).__name__)
                time.sleep(1+t)
    return (name,len(f.read_bytes()))

def batch(items):
    with ThreadPoolExecutor(5)as ex:
        for name,res in ex.map(grab,items):print(name,res,flush=True)

def epmc(name,q):
    return (name+'.json','https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+
           urlencode(dict(query=q,format='json',pageSize=200,resultType='core')))

def initial():
    ds=['10.12751/g-node.r1qcqe','10.5522/04/33353229','10.5281/zenodo.15454355',
         '10.6084/m9.figshare.14602872.v2','10.6084/m9.figshare.30509165.v11','10.6084/m9.figshare.34516350',
         '10.5281/zenodo.18988317','10.25452/figshare.plus.22671172.v5']
    jobs=[('dc'+d.split('/')[-1]+'.json','https://api.datacite.org/dois/'+d)for d in ds]
    jobs+=[('nm'+str(i)+'.json',f'https://api.nemar.org/datasets/nm{i:06}')for i in [166,177,227,237,246,271,291,309,318,327,335,339,348]]
    jobs+=[('fig'+str(i)+'.json',f'https://api.figshare.com/v2/articles/{i}')for i in [33353229,14602872,30509165,34516350]]
    jobs+=[('ze'+str(i)+'.json',f'https://zenodo.org/api/records/{i}')for i in [15454355,18988317]]
    jobs+=[epmc('explicit','(DOI:"10.3389/fnhum.2021.701091" OR DOI:"10.1038/s41597-025-04826-y" OR DOI:"10.1093/pnasnexus/pgae076" OR DOI:"10.1038/s41597-021-00883-1" OR DOI:"10.1038/s41597-025-04861-9")'),
           epmc('long','(TITLE_ABS:"motor imagery" AND (TITLE_ABS:EEG OR TITLE_ABS:brain-computer) AND (TITLE_ABS:"dataset" OR TITLE_ABS:"data set") AND (TITLE_ABS:multi-session OR TITLE_ABS:"multi-day" OR TITLE_ABS:longitudinal OR TITLE_ABS:days OR TITLE_ABS:"resting state" OR TITLE_ABS:"resting-state" OR TITLE_ABS:"repeated sessions"))'),
           epmc('open','(TITLE:"motor imagery" AND (TITLE:"dataset" OR TITLE:"data set" OR TITLE:"database") AND (TITLE_ABS:EEG OR TITLE_ABS:brain-computer))'),
           epmc('both','(TITLE_ABS:"motor imagery" AND ABSTRACT:"resting" AND (TITLE_ABS:"BCI" OR TITLE_ABS:"brain-computer") AND OPEN_ACCESS:Y)')]
    batch(jobs)
if __name__=='__main__':initial()

def detailed():
    ids=['11978869','11930978','10903645','8414415','8016873','13864673','13424360','13820785','9436944','13737117','13458765','12144169','12209182','10811218','11388714']
    jobs=[('p'+s+'.xml',f'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC{s}/fullTextXML') for s in ids]
    jobs+=[('gin.html','https://doi.gin.g-node.org/10.12751/g-node.r1qcqe'),
           epmc('tess','(AUTH:"Alawieh H" AND TITLE_ABS:"brain" AND (TITLE_ABS:"imagery" OR TITLE_ABS:"stimulation"))'),
           epmc('stroke','TITLE_ABS:"continuous motor imagery" AND TITLE_ABS:"resting" AND TITLE_ABS:"stroke"')]
    for i in [166,335,327,227]:
        q=json.loads((M/f'nm{i}.json').read_text())['dataset']
        prefix=f"https://data.nemar.org/{q['dataset_id']}/{q['latest_version']}/"
        jobs+=[(f'm{i}.json',prefix+'manifest.json'),(f'r{i}.md',prefix+'README.md')]
    batch(jobs)

def headers():
    data=json.loads((M/'ze15454355.json').read_text())
    def info(f):
        r=[]
        for u in [f['links']['self'],f['links']['self'].replace('/api/records/','/records/').removesuffix('/content')]:
            try:
                a=f['size']-65536
                with requests.get(u,headers={'Accept-Encoding':'identity','Range':f'bytes={a}-{a+65535}'},stream=True,timeout=(12,40))as z:
                    h=z.headers
                    r.append([z.status_code,h.get('Content-Length'),h.get('Content-Range')])
                    if z.status_code==206 and h.get('Content-Range')==f"bytes {a}-{a+65535}/{f['size']}":
                        (M/(f['key']+'.tail')).write_bytes(z.content);break
            except requests.RequestException as e:r.append(type(e).__name__)
        print(f['key'],r,flush=True)
    with ThreadPoolExecutor(3)as ex:list(ex.map(info,[f for f in data['files']if f['key'][:2]!='d5']))
