"""Resolve official public OSF project records cited by the original articles."""
from measure_source import BASE,ROOT
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re,json,requests,hashlib,pandas as pd
from lxml import etree
D=BASE/'research/osf_sources'
def get(q):
    name,url=q;dst=D/(name+'.dat')
    try:
        if not dst.exists():
            v=requests.get(url,timeout=38)
            if v.status_code!=200:return dict(key=name,status=v.status_code)
            if not v.content or len(v.content)>8*1024**2:return dict(key=name,status='size')
            dst.write_bytes(v.content)
        s=dst.read_bytes()
        try:t=json.loads(s)
        except Exception:t=None
        return dict(key=name,status=200,bytes=len(s),sha256=hashlib.sha256(s).hexdigest(),json=t is not None)
    except requests.RequestException as e:return dict(key=name,status=type(e).__name__)
def run():
    D.mkdir(exist_ok=True)
    r=etree.parse(str(BASE/'research/cycle_refs/PMC8074887.xml'))
    for u in r.xpath('//body//p|//back//p'):
        s=' '.join(u.itertext())
        if 'osf.io'in s:print(s[:250])
    urls={}
    for node in ['z27sn','2v39r','6bd43','zkm2a']:
        for key,ext in [('node',''),('files','files/osfstorage/'),('children','children/')]:
            urls[node+'_'+key]=f'https://api.osf.io/v2/nodes/{node}/'+ext
    urls.update(z27sn_meta='https://api.datacite.org/dois/10.17605/OSF.IO/Z27SN',
       z27sn_site='https://osf.io/z27sn/',weiss='https://api.github.com/repos/mjaquiery/Weissman-replication/git/trees/master?recursive=1',
       z27sn_list='https://files.osf.io/v1/resources/z27sn/providers/osfstorage/')
    with ThreadPoolExecutor(3)as pool:
        a=pd.DataFrame(list(pool.map(get,urls.items())))
    a['url']=a.key.map(urls);a.to_csv(D/'index.csv',index=False)
    print(a[['key','status']].to_string(index=False))
    for f in D.glob('*_files.dat'):
        t=json.loads(f.read_bytes())
        print(f.stem,[(x['type'],x['attributes'].get('kind'),x['attributes'].get('name','')[:70])for x in t['data']][:14])
if __name__=='__main__':run()

def author_sources():
    """Recover the archived JS for inspection, without executing any of it."""
    info=json.loads((D/'weiss.dat').read_bytes())
    assert info['sha']=='61c6cf01e64c64c473691029793bfef0a48c6114'
    for stem in ['config','core','misc']:
        name=stem+'.js';obj,=[o for o in info['tree']if o['path']=='archive/src/'+name]
        dest=D/name
        if not dest.exists():
            x=requests.get('https://raw.githubusercontent.com/mjaquiery/Weissman-replication/'+
                  info['sha']+'/'+obj['path'],timeout=45)
            x.raise_for_status();b=x.content
        else:b=dest.read_bytes()
        assert len(b)==obj['size'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==obj['sha']
        if not dest.exists():dest.write_bytes(b)
