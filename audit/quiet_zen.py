"""Read only the required directories and public metadata, check zip offsets."""
from quiet_panel import M,json,Path,requests,ThreadPoolExecutor,batch,time
import struct
import io
import zipfile
ZLIST=sorted(json.loads((M/'ze15454355.json').read_text())['files'],key=lambda x:x['key'])
def chunk(f,a,b,timeout=80):
    if not b>a>=0 or b>f['size']:raise ValueError('Range')
    for t in range(5):
        try:
            u=f['links']['self']
            if t%2:u=u.replace('/api/records/','/records/').removesuffix('/content')
            with requests.get(u,headers={'Accept-Encoding':'identity','Range':f'bytes={a}-{b-1}'},stream=True,timeout=(14,timeout))as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get('Content-Range')!=f"bytes {a}-{b-1}/{f['size']}":raise ValueError('Inconsistent Content-Range')
                v=r.content
                if len(v)!=b-a:raise ValueError('Short response')
                return v
        except (requests.RequestException,ValueError):
            if t==4:raise
            time.sleep(2**t)
def directory(f):
    n=f['size'];local=M/(f['key']+'.dir')
    if not local.exists():
        t=(M/(f['key']+'.tail')).read_bytes()
        s=t.rfind(b'PK\x05\x06')
        _,a,b,c,d,size,start,note=struct.unpack_from('<4s4H2IH',t,s)
        assert len(t)==s+22+note and a==b==0
        if start==0xffffffff:
            j=t.rfind(b'PK\x06\x06',0,s)
            assert j>=0
            size,start=struct.unpack_from('<QQ',t,j+40)
        local.write_bytes(chunk(f,start,n))
    # Present file offsets in the complete archive for ZIP64 checks.
    v=local.read_bytes()
    class End(io.BytesIO):
        def tell(self):return super().tell()+n-len(v)
        def seek(self,p,whence=0):
            super().seek(p-(n-len(v)) if whence==0 else p,whence)
            return self.tell()
    with zipfile.ZipFile(End(v))as z:
        a=z.infolist()
    assert all(0<=e.header_offset<n and '..' not in Path(e.filename).parts for e in a)
    return a

def gin():
    home='https://gin.g-node.org/Z123_/Stroke_Control_Rest_MI_EEG_Dataset'
    jobs=[('p12184508.xml','https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12184508/fullTextXML'),
          ('ginfront.html',home),('ginreadme.md',home+'/raw/master/README.md'),('ginreadme',home+'/raw/master/README'),
          ('ginfiles.json','https://gin.g-node.org/api/v1/repos/Z123_/Stroke_Control_Rest_MI_EEG_Dataset/contents/'),
          ('gindesc.json',home+'/raw/master/dataset_description.json')]
    batch(jobs)
    with ThreadPoolExecutor(3)as ex:print([len(v) for v in ex.map(directory,ZLIST[:4])])
