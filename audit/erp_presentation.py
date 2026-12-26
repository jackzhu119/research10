"""S289. Inspect official public ERP CORE presentation scripts as text only.
Attribution: ERP CORE by Emily S. Kappenman and Steven J. Luck, CC BY-SA 4.0.
No scripts are executed or distributed here. No media files are required.
"""
import hashlib,sys,zipfile,io,requests,json
from urllib.parse import quote
from pathlib import Path
SHA='c18b43d70d791ca914d90410afe4ff06d6f7f429'
NAME='other/Experiment Control Files/ERP CORE (Version 11.20.18).pak'
URL='https://raw.githubusercontent.com/lucklab/ERP_CORE/'+SHA+'/'+quote(NAME)
class Reader(io.BufferedIOBase):
    def __init__(self,url,size):
        self.url=url;self.size=size;self.p=0;self.cache={};self.session=requests.Session()
    def seekable(self):return True
    def seek(self,offset,whence=0):
        target=(0,self.p,self.size)[whence]+offset
        if target<0:raise IOError('negative offset')
        self.p=target;return target
    def tell(self):return self.p
    def read(self,n=-1):
        if n<0:n=self.size-self.p
        end=min(self.size,self.p+n)
        if self.p>=end:return b''
        if end-self.p>4*2**20:raise ValueError('expected small source read')
        for (i,j),buf in self.cache.items():
            if i<=self.p and end<=j:
                b=buf[self.p-i:end-i];self.p=end
                return b
        # Combine small successive local-header reads without fetching media bodies.
        start=self.p
        if self.size-end<200:end2=self.size;start=max(0,end2-262144)
        else:end2=end
        with self.session.get(self.url,headers={'Range':f'bytes={start}-{end2-1}','Accept-Encoding':'identity'},stream=True,timeout=60)as r:
            r.raise_for_status()
            if r.status_code!=206 or r.headers['Content-Range']!=f'bytes {start}-{end2-1}/{self.size}':raise IOError('range mismatch')
            self.cache[start,end2]=r.content
            assert len(r.content)==end2-start
        return self.read(n)
def source(base):
    d=base/'research/s289source';d.mkdir(exist_ok=True,parents=True)
    tree=d/'github.json'
    if not tree.exists():
        r=requests.get('https://api.github.com/repos/lucklab/ERP_CORE/git/trees/'+SHA+'?recursive=1',timeout=30)
        r.raise_for_status();tree.write_bytes(r.content)
    t=json.loads(tree.read_bytes());assert t['sha']==SHA
    a=next(v for v in t['tree']if v['path']==NAME)
    return d,zipfile.ZipFile(Reader(URL,a['size']))
if __name__=='__main__':
    d,z=source(Path(sys.argv[1]))
    info=[(f.filename,f.file_size,f.flag_bits&1)for f in z.infolist()]
    (d/'contents.json').write_text(json.dumps(info))
    print(len(info),info[:4])
    print([v for v in info if 'P3'in v[0]or'oddball'in v[0].lower()][:15])
    r=requests.get('https://api.osf.io/v2/nodes/47uf2/files/osfstorage/?page[size]=100',timeout=30)
    if r.ok:
        (d/'osfcontrol.json').write_bytes(r.content)
        for v in r.json()['data']:print(v['attributes']['name'],v['attributes'].get('size'),v['attributes']['kind'])
    for f in z.infolist():
        if '/Active Visual Oddball P3/' in f.filename and f.filename.endswith(('.sce','.exp')):
            assert not(f.flag_bits&1)and f.file_size<50000
            b=z.read(f)
            assert len(b)==f.file_size
            path=d/('P3'+Path(f.filename).suffix)
            path.write_bytes(b);print(path.name,hashlib.sha256(b).hexdigest())

def confirm(base,online=True):
    """Reconcile OSF 47uf2 version 1 and the pinned GitHub control sources.
    A stored default need not be an acquisition-specific override.
    """
    import re,csv
    d=base/'research/s289source'
    stored=json.loads((d/'contents.json').read_bytes())
    release=json.loads((d/'osfcontrol.json').read_bytes())['data']
    entry=next(v for v in release if v['attributes']['name']==Path(NAME).name)
    assert entry['attributes']['current_version']==1
    out=[]
    if online:
        pack=zipfile.ZipFile(Reader(entry['links']['download'],entry['attributes']['size']))
    for f,n,locked in stored:
        if not (f.endswith('/Library/lib_utilities.pcl')or('/Active Visual Oddball P3/'in f and f.endswith(('.sce','.exp')))):continue
        p=d/('lib_utilities.pcl'if f.endswith('.pcl')else 'P3'+Path(f).suffix)
        assert n==p.stat().st_size and not locked
        if online:assert p.read_bytes()==pack.read(f)
        else:assert 'matches the three' in (d/'osf_verified.txt').read_text()
        out.append(dict(archive_version='11.20.18',name=Path(f).name,bytes=n,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                        github_commit=SHA,osf_project='47uf2',osf_file='uwsh9',osf_version=1,matching=1))
    assert len(out)==3
    text=(d/'P3.exp').read_text()
    vals={int(r):v for v,r in re.findall(r'<val>\s*<dat>\s*<val>([^<]*)</val>\s*</dat>\s*<id>(\d+)</id>',text)}
    names={int(r):v for r,v in re.findall(r'<parm>\s*<id>(\d+)</id>\s*<set>\s*<desc>.*?</desc>\s*<edit>\d+</edit>\s*<name>([^<]+)</name>',text,re.S)}
    conditions={10:'1,2,3,4,5',11:'1',12:'8',13:'32',18:'0',24:'10'}
    assert all(vals[i]==v for i,v in conditions.items())
    assert names[18]=='Randomize Non-Target Stimuli'
    scenario=(d/'P3.sce').read_text();sub=(d/'lib_utilities.pcl').read_text()
    assert all(p in scenario for p in ['if ( random_ntar )','random_exclude( 1, max_stim, target_number )',
        'trial_order.append( ntar_stim )','trial_order.shuffle()','block_order.shuffle()'])
    assert all(p in sub for p in ['random( first, last - 1 )','rval >= exclude','rval + 1'])
    for name,rows in [('sources',out),('saved_parameters',[dict(parameter=names[i],index=i,saved=v)for i,v in conditions.items()])]:
        with (Path(__file__).resolve().parents[1]/f'results/S289/{name}.csv').open('w')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':confirm(Path(sys.argv[1]))
