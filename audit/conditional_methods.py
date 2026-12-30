"""Open-access methods in the S731 comparison."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import xml.etree.ElementTree as ET
import requests,pandas as pd
from first_order import ROOT,BASE
D=BASE/'s731prior'


def retrieve(key):
    path=D/(key+'.xml')
    url='https://www.ebi.ac.uk/europepmc/webservices/rest/'+key+'/fullTextXML'
    if not path.exists():
        for link in [f'https://pmc-oa-opendata.s3.amazonaws.com/{key}.{i}/{key}.{i}.xml'for i in (1,2)]+[url]:
            try:
                r=requests.get(link,timeout=(20,45))
                if r.status_code!=200:continue
                root=ET.fromstring(r.content)
                if root.find('.//body') is None:continue
                path.write_bytes(r.content)
                path.with_suffix('.origin').write_text(link)
                break
            except (requests.RequestException,ET.ParseError):pass
        else:return dict(pmc=key,url=url,status='not_available')
    url=path.with_suffix('.origin').read_text()
    x=path.read_bytes()
    root=ET.fromstring(x)
    doi=root.find('.//article-id[@pub-id-type="doi"]').text
    refs=pd.read_csv(D/'documents.csv')
    assert doi.lower() in set(refs[refs.pmc==key].doi)
    return dict(pmc=key,url=url,status=200,sha256=hashlib.sha256(x).hexdigest(),doi=doi.lower())


def sections(key):
    root=ET.parse(D/(key+'.xml'))
    for i,p in enumerate(root.findall('.//body//p')):
        yield i,' '.join(''.join(p.itertext()).split())


if __name__=='__main__':
    keys=['PMC6021230','PMC12662204','PMC11810053','PMC3652769']
    with ThreadPoolExecutor(3)as t:
        df=pd.DataFrame(t.map(retrieve,keys))
    df.to_csv(ROOT/'catalog/conditional_methods.csv',index=False)
    print(df[['pmc','status']].to_string(index=False))
