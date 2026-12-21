"""S119. Public-only re-extraction. Run with PYTHONPATH=src from the checkout.
The first run fetches up to 376.9 GB, in bounded parallelism and temporary
folders. A preexisting original may be supplied via --raw, and is never removed.
"""
import argparse,os
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import pandas as pd
from precision_stieger import originals
from public_files import ROOT,rows

def table():
    pilot=pd.read_csv(ROOT/'results/S118/sample.csv').set_index('source')
    q=[dict(person=p,visit=v,source=m['name'],sample=pilot.at[m['name'],'sample'] if m['name'] in pilot.index else 'remaining',
       misses=pilot.at[m['name'],'misses'] if m['name'] in pilot.index else 0) for (p,v),m in sorted(rows().items())]
    t=pd.DataFrame(q)
    assert t.source.is_unique and len(t)==598 and t['sample'].eq('remaining').sum()==505
    return t

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cache',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('--tmp',type=Path,default=None)
    ap.add_argument('--raw',type=Path,default=Path('raw'))
    ap.add_argument('--workers',type=int,choices=range(1,4),default=1)
    ap.add_argument('--file',nargs='+',help='Optional exact original basenames, e.g. S1_Session_1.mat')
    a=ap.parse_args()
    t=table()
    if a.file:
        if set(a.file)-set(t.source):ap.error('Unrecognized file')
        t=t[t.source.isin(a.file)]
    a.dest.mkdir(exist_ok=True,parents=True)
    originals(t,a.raw,a.cache,a.tmp,a.workers,a.dest)
