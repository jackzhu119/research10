"""Check public DOI metadata and methods for the external RSVP validation."""
import time
import requests
from xml.etree import ElementTree as ET
from first_order import BASE,tab
from hashlib import sha256

DOI='10.3389/fnins.2020.579469'
FOLDER=BASE/'s538source'


def get(where,url,xml=False):
    FOLDER.mkdir(parents=True,exist_ok=True)
    f=FOLDER/where
    if f.is_file():return f.read_bytes()
    for attempt in range(15):
        try:
            r=requests.get(url,timeout=(10,25))
            r.raise_for_status()
            if xml:ET.fromstring(r.content)
            else:r.json()
            f.write_bytes(r.content)
            return r.content
        except Exception:
            if attempt==14:raise
            time.sleep(min(150,2**attempt*7))


def run():
    import json
    api='https://www.ebi.ac.uk/europepmc/webservices/rest/'
    q=get('metadata.json',api+'search?query=DOI:'+DOI+'&format=json')
    a=json.loads(q)['resultList']['result'][0]
    assert a['doi']==DOI and a['isOpenAccess']=='Y'
    print(a['pmcid'],a['title'],flush=True)
    url=api+a['pmcid']+'/fullTextXML'
    x=get('methods.xml',url,True)
    doc=ET.fromstring(x)
    assert DOI in [r.text for r in doc.findall('.//article-id')]
    publisher='https://www.frontiersin.org/journals/neuroscience/articles/'+DOI+'/xml'
    alt=get('publisher.xml',publisher,True)
    other=ET.fromstring(alt)
    assert DOI in [r.text for r in other.findall('.//article-id')]
    rec=other.find('.//license').attrib
    terms=['Each trial contained 100 images','first and last 1 s','at least 500 ms','nine images with the highest scores']
    for edition in [doc,other]:
        content=' '.join(''.join(r.itertext())for r in edition.findall('.//body//p'))
        for term in terms:assert term in content
    tab('538','source',[dict(doi=DOI,pmcid=a['pmcid'],access=url,article_sha256=sha256(x).hexdigest(),
                        metadata_sha256=sha256(q).hexdigest(),publisher=publisher,second_sha256=sha256(alt).hexdigest(),
                        published_constraints=len(terms),license=rec.get('{http://www.w3.org/1999/xlink}href'))])
    for element in doc.findall('.//body//p'):
        t=''.join(element.itertext())
        if any(s in t.lower()for s in ['within each','14 sequences','100 images','100 stimuli','interval between','separated','seven pairs','target images were','seven groups','four target','each sequence']):
            print(t[:1150],flush=True)


if __name__=='__main__':run()
