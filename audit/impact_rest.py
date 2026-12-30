"""Eligibility of additional quiet-to-command external recording sources."""
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as ET
from pathlib import Path
import requests,hashlib,pandas as pd
from first_order import BASE,ROOT

D=BASE/'impact_search'/'rest'
P={'multimodal':'PMC13820785','netbci':'PMC13864673','five':'PMC9436944','smr':'PMC8016873',
   'shu':'PMC11930978'}


def fetch(item):
    k,key=item
    url='https://www.ebi.ac.uk/europepmc/webservices/rest/'+key+'/fullTextXML'
    p=D/(k+'.xml')
    pub='https://pmc-oa-opendata.s3.amazonaws.com/'
    for url in [pub+key+'.1/'+key+'.1.xml',pub+key+'.2/'+key+'.2.xml',url]:
        try:
            if not p.exists():
                r=requests.get(url,timeout=40);r.raise_for_status()
                ET.fromstring(r.content)
                p.write_bytes(r.content)
            b=p.read_bytes()
            t=ET.fromstring(b)
            doi=next((a.text for a in t.findall('.//article-meta/article-id')if a.get('pub-id-type')=='doi'),None)
            name=''.join(t.find('.//article-title').itertext())
            lines=[''.join(x.itertext())for x in t.iter()if x.tag in ('p','td','title','ext-link')]
            (D/(k+'.txt')).write_text('\n'.join(lines))
            return dict(source=k,id=key,doi=doi,title=name,url=url,sha256=hashlib.sha256(b).hexdigest(),status='read')
        except Exception as e:note=type(e).__name__+str(getattr(getattr(e,'response',None),'status_code',''))
    return dict(source=k,id=key,status=note)


if __name__=='__main__':
    D.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3)as ex:t=pd.DataFrame(list(ex.map(fetch,P.items())))
    t.to_csv(ROOT/'catalog/impact_rest.csv',index=False)
    print(t.reindex(columns=['source','status','doi']))
