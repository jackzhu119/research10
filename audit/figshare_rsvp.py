"""Public source metadata for Won et al. (2022), verification and range reads."""
import io,json,requests,zipfile,re,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
from first_order import BASE,tab
from nemar_screen import fetch
from overlap_candidates import get as earlier

HERE=BASE/'s526public'
DOI='10.6084/m9.figshare.c.5769449.v1'
ROOT='https://api.figshare.com/v2/'
LINKS={'item':'https://api.figshare.com/v2/articles/17701079',
'code':'https://raw.githubusercontent.com/Kyungho-Won/EEG-dataset-for-RSVP-P300-speller/main/README.md',
'code2':'https://raw.githubusercontent.com/Kyungho-Won/EEG-dataset-for-RSVP-P300-speller/master/README.md',
'citation':'https://api.crossref.org/works/10.1038/s41597-022-01509-w',
'release':'https://api.datacite.org/dois/10.6084/m9.figshare.17701079.v1',
'europe':'https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1038/s41597-022-01509-w&format=json',
'collection':ROOT+'collections/5769449','members':ROOT+'collections/5769449/articles?page_size=100',
'article':'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9270361/fullTextXML'}


def items():
    collection=json.loads((HERE/'collection.meta').read_bytes())
    assert collection['doi']==DOI
    members=json.loads((HERE/'members.meta').read_bytes())
    assert len(members)==57
    rows={}
    for v in members:
        a=json.loads((HERE/'members'/f"{v['id']}.json").read_bytes())
        assert a['license']['name']=='CC0' and a['version']==1
        assert len(a['files'])==1 and a['id']==v['id']
        f=a['files'][0]
        assert f['name']not in rows and f['download_url']=='https://ndownloader.figshare.com/files/'+str(f['id'])
        assert f['supplied_md5']==f['computed_md5']
        rows[f['name']]=dict(**f,reference=a['doi'])
    return rows


def get():
    for key,url in LINKS.items():fetch(url,HERE/(key+'.meta'))
    a=json.loads((HERE/'members.meta').read_bytes())
    def detail(x):
        fetch(ROOT+f"articles/{x['id']}/versions/1",HERE/'members'/f"{x['id']}.json")
    with ThreadPoolExecutor(5)as pool:list(pool.map(detail,a))


def read_part(f,start,stop):
    if not 0<=start<stop<=f['size']:raise ValueError('invalid byte range')
    for j in range(5):
        try:
            u=f['download_url']if j%2==0 else f['download_url'].replace('ndownloader.figshare.com','figshare.com/ndownloader')
            with requests.get(u,headers={'Range':f'bytes={start}-{stop-1}','Accept-Encoding':'identity'},stream=True,
                              timeout=(12,75))as r:
                if r.status_code!=206 or r.headers.get('content-range')!=f"bytes {start}-{stop-1}/{f['size']}":
                    raise ValueError(f"range response {r.status_code} {r.headers.get('content-range')}")
                b=r.content
                if len(b)!=stop-start:raise ValueError('wrong range size')
                return b
        except (requests.RequestException,ValueError):
            if j==4:raise
            time.sleep(2**j)


class Partial(io.RawIOBase):
    """Small zip reader using verified public 206 byte ranges; no extraction to disk."""
    def __init__(self,source):
        self.at=0;self.f=source;self.total=source['size']
        self.tail=read_part(source,max(0,self.total-2097152),self.total)
        self.chunk=None
    def tell(self):return self.at
    def seekable(self):return True
    def readable(self):return True
    def seek(self,p,w=0):
        self.at=p+[0,self.at,self.total][w]
        return self.at
    def read(self,size=-1):
        a=self.at
        b=self.total if size<0 else min(self.total,a+size)
        if b<=a:return b''
        if a>=self.total-len(self.tail):data=self.tail[a-self.total+len(self.tail):b-self.total+len(self.tail)]
        elif self.chunk and self.chunk[0]<=a and b<=self.chunk[0]+len(self.chunk[1]):
            s,v=self.chunk;data=v[a-s:b-s]
        else:
            r=min(self.total,max(a+65536,b))
            sample=read_part(self.f,a,r)
            self.chunk=(a,sample);data=sample[:b-a]
        self.at=b;return data


def run():
    get()
    a=items()
    assert sum(t.endswith('.mat')for t in a)==55
    src=a['Won2022_BIDS.zip']
    stream=Partial(src)
    with zipfile.ZipFile(stream)as f:
        z=f.infolist()
        print(len(z),z[0].filename,z[-1].filename,flush=True)
        members=[dict(path=x.filename,offset=x.header_offset,raw=x.file_size,
                  packed=x.compress_size,crc=x.CRC,method=x.compress_type)for x in z]
    manifest=json.dumps(members,ensure_ascii=True,sort_keys=True).encode()
    (HERE/'zip.json').write_bytes(manifest)
    r=[x for x in z if 'rsvp'in x.filename.lower()and not x.is_dir()]
    print('RSVP:',len(r),sum(x.compress_size for x in r),[(x.filename,x.compress_size)for x in r[:9]])
    print('Subjects',sum(re.match('s[0-9][0-9].mat$',k)!=None for k in a))
    tab(526,'collection',[dict(doi=DOI,license='CC0',items=len(a),participant_files=55,
              biosignal_container=src['reference'],bids_size=src['size'],members=len(z),
              public_crc_manifest=sha256(manifest).hexdigest(),rsvp_members=len(r),
              article='10.1038/s41597-022-01509-w',validation='10.82901/nemar.nm001642')])


if __name__=='__main__':run()
