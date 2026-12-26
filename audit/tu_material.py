"""Physical stimulus feasibility receipts from TU Berlin. Inspect markers before signal use."""
import requests,sys,hashlib,re,time,os
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as io
from panel_bnci import DIR,ROOT,sha
COHORTS={'Center':'008-2015','AMUSE':'009-2015','RSVP':'010-2015','PASS':'012-2015'}
def inventory(base):
    s=(base/DIR/'bnci-index.html').read_text()
    rows=[]
    for tag,k in COHORTS.items():
        v=next(r for r in s.split('<h3 ')[1:] if f'({k})'in r)
        spec=re.search('creativecommons.org/licenses/([^"]+)',v)[1]
        urls=re.findall(r'href="(http://doc\.ml\.tu-berlin\.de/bbci/[^"]+\.mat)"',v)
        for i,u in enumerate(urls):
            rows.append(dict(cohort=k,tag=tag,index=i,url=u.replace('http:','https:'),license=spec))
    assert len(rows)==len(set(z['url']for z in rows))==58
    return pd.DataFrame(rows)

def fetch(base,tag,i):
    q=inventory(base)
    row=q[(q.tag==tag)&(q['index']==i)].to_dict('records')[0]
    dest=base/f'tu-{tag}-{i:02}'
    dest.mkdir(exist_ok=True)
    rec=dest/'receipt.csv'
    f=dest/'record.mat'
    if f.exists() and rec.exists():
        z=pd.read_csv(rec).iloc[0]
        if z.bytes!=f.stat().st_size or z.sha256!=sha(f)or z.url!=row['url']:raise ValueError('recovery')
        return f
    url=row['url'];p=f.with_suffix('.partial')
    for retry in range(10):
        try:
            with requests.get(url,stream=True,timeout=(30,135))as r:
                r.raise_for_status()
                if not r.url.startswith('https://doc.ml.tu-berlin.de/'):raise ValueError('unexpected host')
                length=int(r.headers.get('Content-Length',0))
                if length>0 and os.statvfs(dest).f_bavail*os.statvfs(dest).f_frsize<length+160000000:
                    raise MemoryError('insufficient temporary space')
                if p.exists():p.unlink()
                with p.open('xb')as w:
                    for b in r.iter_content(1024*1024):w.write(b)
            if length and p.stat().st_size!=length:raise ValueError('partial')
            fields=io.whosmat(p)
            p.rename(f)
            pd.DataFrame([dict(**row,bytes=f.stat().st_size,sha256=sha(f),fields=str(fields))]).to_csv(rec,index=False)
            return f
        except MemoryError:raise
        except Exception:
            if retry==9:raise
            time.sleep(min(50,3*2**retry))
def layout(z,depth=0):
    if depth>4:return '...'
    if isinstance(z,dict):return {k:layout(v,depth+1)for k,v in z.items()if not k.startswith('_')}
    if isinstance(z,list):return ['list',len(z),layout(z[0],depth+1)]if z else ['empty']
    if isinstance(z,np.ndarray)and z.dtype==object and z.size>0:return [z.shape,layout(z.flat[0],depth+1)]
    return (np.shape(z),str(np.asarray(z).dtype))
def inspect(f):
    fields=io.whosmat(f)
    print(f.parent.name,f.stat().st_size,fields[:12],flush=True)
    names=[k for k,s,t in fields if k.lower().startswith(('mrk','bbci_mrk','info','nfo','events','mnt','marker'))]
    if names:
        z=io.loadmat(f,variable_names=names,simplify_cells=True)
        print(str(layout(z))[:2200],flush=True)
if __name__=='__main__':
    base=Path(sys.argv[1])
    if sys.argv[2]=='plan':
        a=inventory(base)
        a.groupby(['cohort','tag','license']).url.agg(records='size',source_sha256=lambda u:hashlib.sha256('\n'.join(u).encode()).hexdigest()).to_csv(ROOT/'catalog/tu_candidates.csv')
    else:inspect(fetch(base,sys.argv[2],int(sys.argv[3])))
