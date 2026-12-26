"""S345. Public supplements and trial tables, code-independent checksums."""
from measure_source import BASE,ROOT
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests,json,hashlib,io,tarfile,sys,base64,gzip,zipfile
import xml.etree.ElementTree as ET
import pandas as pd
import re

d=BASE/'research/s345links';m=BASE/'research/s345cat';out=BASE/'s345source'
def pin(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def source(k,f,url,license):
    return dict(group=k,file=f.name,bytes=f.stat().st_size,sha256=pin(f),url=url,license=license)
def sro():
    out.mkdir(exist_ok=True)
    catalog=json.loads((m/'IanEisenberg.json').read_bytes())
    repo='IanEisenberg/Self_Regulation_Ontology';ref=catalog['sha']
    assert ref=='4e6e837fb5aaca87ed5914fd9be251156f43eec9'
    v=[]
    for group in ['Complete','Retest']:
        path='Data/'+group+'_02-16-2019/Individual_Measures/stroop.csv.gz'
        a,=[r for r in catalog['tree']if r['path']==path]
        url='https://raw.githubusercontent.com/'+repo+'/'+ref+'/'+path
        tmp=BASE/('sro-'+group+'.b64')
        f=out/('sro-'+group+'.csv.gz')
        data=base64.b64decode(tmp.read_bytes())if tmp.is_file()else f.read_bytes()if f.exists()else requests.get(url,timeout=60).content
        assert len(data)==a['size']
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==a['sha']
        f.write_bytes(data)
        if tmp.exists():tmp.unlink()
        t=pd.read_csv(f,low_memory=False)
        print(group,len(t),list(t.columns)[:65])
        v.append(source('SRO',f,url,'CC BY 4.0'))
    return v

def plos():
    out.mkdir(exist_ok=True)
    a=ET.fromstring((d/'PMC4207697.xml').read_bytes())
    def get(row):
        name=row.attrib['{http://www.w3.org/1999/xlink}href']
        assert name.endswith('.csv')and '/'not in name
        url='https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.'+name[:-4]
        f=out/name
        if not f.exists():
            try:
                r=requests.get(url,timeout=55)
                if r.status_code==200 and b'<html' not in r.content[:1000] and len(r.content)>50:f.write_bytes(r.content)
                else:print(name,'unavailable',r.status_code)
            except requests.RequestException as e:print(name,type(e).__name__)
        if f.exists():
            print(name,f.stat().st_size,f.read_bytes().splitlines()[0][:170])
            return source('Duthoo',f,url,'CC BY')
    rows=list({u.attrib['{http://www.w3.org/1999/xlink}href']:u for u in a.findall('.//supplementary-material/media') if u.attrib['{http://www.w3.org/1999/xlink}href'].endswith('.csv')}.values())
    with ThreadPoolExecutor(3)as pool:v=list(pool.map(get,rows))
    return [q for q in v if q]
def metadata():
    u={'psych_archives':'https://api.datacite.org/dois/10.23668/psycharchives.21818',
       'psych_resource':'https://doi.org/10.23668/psycharchives.21818',
       'replication':'https://api.crossref.org/works/10.1098/rsos.191353',
       'replication_data':'https://api.figshare.com/v2/articles?resource_doi=10.1098%2Frsos.191353',
       'evidence':'https://api.osf.io/v2/nodes/f8w5c/files/osfstorage/'}
    def check(p):
        k,v=p;f=m/(k+'.dat')
        try:
            r=requests.get(v,timeout=40);print(k,r.status_code,r.url[:150],len(r.content))
            if r.ok:f.write_bytes(r.content)
        except requests.RequestException as e:print(k,type(e).__name__)
    with ThreadPoolExecutor(3)as ex:list(ex.map(check,u.items()))
if __name__=='__main__':
    for key in sys.argv[1:]:
        x=globals()[key]()
        if x:pd.DataFrame(x).to_csv(ROOT/f'catalog/behavior_{key}.csv',index=False)
