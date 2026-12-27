"""Public documentation for the Simoes et al. BCIAUT-P300 dataset."""
import json
import requests
from xml.etree import ElementTree as ET
import zheng_reference as req
from first_order import BASE,tab
from hashlib import sha256

DOI='10.3389/fnins.2020.568104'
FOLDER=BASE/'s550meta'
req.FOLDER=FOLDER


def resolve():
    api='https://www.ebi.ac.uk/europepmc/webservices/rest/'
    q=req.get('metadata.json',api+'search?query=DOI:'+DOI+'&format=json')
    a=json.loads(q)['resultList']['result'][0]
    assert a['doi']==DOI and a['isOpenAccess']=='Y'
    print(a['pmcid'],a['title'],flush=True)
    url=api+a['pmcid']+'/fullTextXML'
    x=req.get('methods.xml',url,True)
    doc=ET.fromstring(x)
    assert DOI in [r.text for r in doc.findall('.//article-id')]
    publisher='https://www.frontiersin.org/journals/neuroscience/articles/'+DOI+'/xml'
    alt=req.get('publisher.xml',publisher,True)
    other=ET.fromstring(alt)
    assert DOI in [r.text for r in other.findall('.//article-id')]
    rec=other.find('.//license').attrib
    return dict(doi=DOI,pmcid=a['pmcid'],access=url,article_sha256=sha256(x).hexdigest(),
                 metadata_sha256=sha256(q).hexdigest(),publisher=publisher,second_sha256=sha256(alt).hexdigest(),
                 license=rec.get('{http://www.w3.org/1999/xlink}href'))


def zenodo():
    FOLDER.mkdir(parents=True,exist_ok=True)
    urls=['https://zenodo.org/api/records/19005186','https://zenodo.org/records/19005186/export/json']
    for url in urls:
        try:
            r=requests.get(url,timeout=30)
            r.raise_for_status()
            data=r.json()
            assert str(data['id'])=='19005186'
            (FOLDER/'release.json').write_bytes(r.content)
            print(data['metadata'].get('title'),data['metadata'].get('rights'),data.get('doi'),flush=True)
            a=data['files'];print(len(a),str(a)[:480],flush=True)
            return
        except Exception as exc:
            print(type(exc).__name__,str(exc)[:60],flush=True)


if __name__=='__main__':
    zenodo()
    print(resolve())
