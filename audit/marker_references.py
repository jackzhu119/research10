"""S434. Read public methods/metadata. Keep results private, publish only citations."""
from pathlib import Path
import re,sys,hashlib,json
from concurrent.futures import ThreadPoolExecutor
import requests
from first_order import BASE

ARTICLES={'bi2012':'02126068','bi2014':'02171575','bi2015':'02172347'}
ROOT=BASE/'s434lit'


def fetch(job):
    name,url=job
    path=ROOT/name
    try:
        if path.exists():b=path.read_bytes()
        else:
            r=requests.get(url,timeout=(12,35))
            r.raise_for_status()
            b=r.content
            if b'captcha'in b[:8000].lower()or b'Anubis'in b[:16000] or b'you are a bot'in b[:16000]:
                return name,'challenge'
            if b.startswith(b'%PDF')or b[:1]in (b'{',b'[')or b.startswith(b'<?xml'):
                path.write_bytes(b)
            else:
                return name,'unverified',len(b)
        if b[:1]==b'{':
            d=json.loads(b)
            return name,'json',len(b),str(d.get('title',''))[:90],str(d.get('response',{}).get('numFound',''))
        return name,'pdf' if b.startswith(b'%PDF') else 'other',len(b)
    except requests.RequestException as e:return name,'network',str(e)[:95]


def sources():
    jobs={}
    for key,h in ARTICLES.items():
        jobs[key+'_hal']='https://hal.science/hal-'+h+'/document'
        jobs[key+'_old']='https://hal.archives-ouvertes.fr/hal-'+h+'/document'
        jobs[key+'_info']='https://api.archives-ouvertes.fr/search/?q=halId_s:hal-'+h+'&fl=title_s,uri_s,fileMain_s,docid,doiId_s,abstract_s&wt=json'
        jobs[key+'_open']='https://api.openalex.org/works?search=brain%20invaders%20'+key[2:]+'%20dataset&per_page=10'
    jobs.update(bi12paper='https://arxiv.org/pdf/1905.05182',thesis='https://essay.utwente.nl/63413/1/MasterThesisGFPvanVeen.pdf')
    return jobs


def collect(jobs):
    ROOT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3)as t:
        for row in t.map(fetch,jobs.items()):print(row,flush=True)
    (ROOT/'urls.json').write_text(json.dumps(jobs,indent=2))


if __name__=='__main__':collect(sources())
