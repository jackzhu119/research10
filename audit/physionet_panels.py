"""S754. Retrieve pinned public recording bytes in volatile storage.
Refer to Mainsah et al., PhysioNet bigP3BCI v1.0.0 (CC BY 4.0).
No raw waveform or single-visit output is written to a versioned directory.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import os,sys,requests,pandas as pd,time
from first_order import BASE,ROOT
from erp_controls import BIG,ORIGINS,sha

NEW='HJI'
EXIST='LAO'
COUNT=dict(H=372,J=502,I=265,L=330,A=390,O=347)
RAW=BASE/'s754source'
META=BASE/'s754manual'
PARTS=36


def manual():
    if not BASE.resolve().is_relative_to(Path('/dev/shm')):raise ValueError('Use temporary memory for bigP3 staging')
    META.mkdir(exist_ok=True)
    known=pd.read_csv(ROOT/'catalog/registered_controls.csv').set_index('key')
    for k in ['bigp3sha','bigp3r','bigmanual','biglic']:
        f=META/k
        if not f.exists():
            r=requests.get(ORIGINS[k],timeout=120)
            r.raise_for_status()
            assert sha(r.content)==known.loc[k].sha256
            f.write_bytes(r.content)
        assert sha(f.read_bytes())==known.loc[k].sha256


def manifest(g):
    assert g in COUNT
    manual()
    d=[]
    for s in (META/'bigp3sha').read_text().splitlines():
        h,p=s.strip().split(None,1)
        if p.endswith('.edf')and p.startswith(f'bigP3BCI-data/Study{g}/'):
            assert '..'not in p and p.isascii()
            _,study,i,v,b,c,file=p.split('/')
            d.append(dict(path=p,sha256=h,panel=g,person=int(i.split('_')[-1]),session=int(v[2:]),
                          phase=b,condition=c))
    assert len(d)==COUNT[g]
    return sorted(d,key=lambda s:s['path'])


def jobs(g,b):
    d=manifest(g)
    assert type(b)is int and b>0
    t=d[(b-1)*PARTS:b*PARTS]
    assert t
    for j,a in enumerate(t):
        a.update(index=(b-1)*PARTS+j,group=f'{g}{b:02d}')
    return t


def path(a):
    return RAW/a['group']/a['path']


def request(a,retain=True):
    p=path(a)
    if p.exists():
        b=p.read_bytes()
    else:
        for j in range(5):
            try:
                r=requests.get(BIG+a['path'],timeout=(20,90))
                r.raise_for_status()
                b=r.content
                if sha(b)!=a['sha256']:raise ValueError('Unexpected source digest')
                break
            except (requests.RequestException,ValueError):
                if j==4:raise
                time.sleep([2,5,10,30][j])
        if retain:
            p.parent.mkdir(exist_ok=True,parents=True)
            p.with_suffix('.temporary').write_bytes(b)
            p.with_suffix('.temporary').replace(p)
    assert sha(b)==a['sha256']and b[:8].strip()==b'0'
    return b


def pull(g,b,workers):
    assert g in NEW
    records=jobs(g,b)
    with ThreadPoolExecutor(workers)as pool:
        lengths=list(pool.map(lambda a:len(request(a)),records))
    print(g,b,len(lengths),sum(lengths),flush=True)


if __name__=='__main__':
    group,start,end,workers=sys.argv[1:]
    for k in range(int(start),int(end)+1):pull(group,k,int(workers))
