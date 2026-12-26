"""Targeted open full-text checks only. Keep raw sources in private archive."""
from pathlib import Path
import time,sys,json,re,hashlib
from xml.etree import ElementTree as et
import pandas as pd
import requests,subprocess
ROOT=Path(__file__).resolve().parents[1]
PMC=['PMC7909723','PMC3319551']
ARXIV=['0802.1383v1','0912.4872v1','2401.15461v3','2509.14764v2','2504.17724v1']
def atom(x):
    return re.sub(r'\s+',' ',' '.join(x.itertext())).strip()
def get(url,path):
    if not path.exists():
        r=requests.get(url,timeout=(15,45))
        r.raise_for_status()
        path.write_bytes(r.content)
    return path.read_bytes()
def pmc(key,d):
    choices=[f'https://www.ebi.ac.uk/europepmc/webservices/rest/{key}/fullTextXML',
          f'https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_xml/{key}/unicode']
    for j,url in enumerate(choices):
        f=d/f'{key}-{j}.xml'
        try:
            content=get(url,f);y=et.fromstring(content)
            rows=y.findall('.//body//p')if j==0 else y.findall('.//passage/text')
            if len(rows)<12:continue
            (d/(key+'.txt')).write_text('\n'.join(atom(u)for u in rows))
            return url,content
        except (requests.RequestException,et.ParseError):continue
    return '',None
def run(base):
    d=base/'research/s287texts';d.mkdir(exist_ok=True,parents=True)
    rows=[]
    for ident in PMC+ARXIV:
        if ident in PMC:url,x=pmc(ident,d)
        else:
            url='https://arxiv.org/pdf/'+ident
            pdf=d/(ident+'.pdf');out=d/(ident+'.txt')
            try:
                x=get(url,pdf)
                if not x.startswith(b'%PDF'):raise ValueError()
                subprocess.run(['pdftotext',str(pdf),str(out)],check=True)
            except (requests.RequestException,ValueError,subprocess.CalledProcessError):
                x=None
            time.sleep(3.2)
        rows.append(dict(identifier=ident,url=url,retrieved=x is not None,bytes=len(x)if x else 0,
                         sha256=hashlib.sha256(x).hexdigest()if x else ''))
    pd.DataFrame(rows).to_csv(ROOT/'catalog/response_readings.csv',index=False)
    print([(a['identifier'],a['bytes'])for a in rows])
if __name__=='__main__':run(Path(sys.argv[1]))
