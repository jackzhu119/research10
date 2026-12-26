"""BNCI Horizon 2020 public-release discovery and immutable materialization."""
from pathlib import Path
import os,sys,re,hashlib,time,requests,concurrent.futures,subprocess
import pandas as pd
HOST='https://bnci-horizon-2020.eu'
ROOT=Path(__file__).resolve().parents[1]
GROUPS=('008-2014','009-2014','003-2015')
DIR='research/s292sources'
def entries(d):
    s=(d/'bnci-index.html').read_text()
    rows=[]
    for k in GROUPS:
        a=next(t for t in s.split('<h3 ')if '('+k+')'in t)
        title=re.search(r'card-title">(.+?)</h3>',a)[1].strip()
        license=re.search('creativecommons.org/licenses/([^"]+)',a)[1]
        for t in re.findall(r'href="(/database/data-sets/'+k+r'/[^"]+(?:\.mat|\.pdf))"',a):
            rows.append(dict(cohort=k,title=title,license=license,name=Path(t).name,url=HOST+t))
    assert len(set(z['url']for z in rows))==len(rows)>10
    return pd.DataFrame(rows)
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(rec,f):
    url=rec['url']
    assert url.startswith(HOST+'/database/data-sets/')
    f.parent.mkdir(parents=True,exist_ok=True)
    if not f.exists():
        w=f.with_suffix('.part')
        for i in range(8):
            try:
                with requests.get(url,stream=True,timeout=(25,95))as r:
                    r.raise_for_status()
                    assert r.url.startswith(('https://lampx.tugraz.at/','https://bnci-horizon-2020.eu/'))
                    with w.open('wb')as z:
                        for s in r.iter_content(1024*1024):z.write(s)
                    expected=r.headers.get('content-length')
                    if expected and not r.headers.get('content-encoding'):assert w.stat().st_size==int(expected)
                with w.open('rb')as g:head=g.read(80)
                if f.suffix=='.mat':assert head.startswith(b'MATLAB')
                else:assert head.startswith(b'%PDF')
                w.rename(f);break
            except Exception:
                if w.exists():w.unlink()
                if i==7:raise
                time.sleep(min(3*(2**i),45))
    return dict(**rec,bytes=f.stat().st_size,sha256=sha(f))
def discover(base):
    d=base/DIR
    t=entries(d)
    t.to_csv(ROOT/'catalog/bnci_panels.csv',index=False)
    print(t.groupby(['cohort','title','license']).size().to_string(),flush=True)
    docs=[]
    for row in t[t.name.str.endswith('.pdf')].to_dict('records'):
        f=d/(row['cohort']+'.pdf')
        docs.append(fetch(row,f))
        subprocess.run(['pdftotext','-layout',f,f.with_suffix('.txt')],check=True)
    pd.DataFrame(docs).to_csv(ROOT/'catalog/bnci_docs.csv',index=False)
def pick(base,k,lo,hi):
    u=entries(base/DIR)
    t=u[(u.cohort==k)&u.name.str.endswith('.mat')].iloc[lo:hi].copy()
    work=base/f'panel-{k}-{lo:02}-{hi:02}'
    assert len(t)>0 and len(t.name.unique())==len(t)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3)as pool:
        q=list(pool.map(lambda rec:fetch(rec,work/rec['name']),t.to_dict('records')))
    h=pd.DataFrame(q)
    assert h.sha256.nunique()==len(q)
    h.to_csv(work/'manifest.csv',index=False)
    print(k,lo,hi,len(h),h.bytes.sum(),flush=True)
if __name__=='__main__':
    if sys.argv[2]=='discover':discover(Path(sys.argv[1]))
    else:pick(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
