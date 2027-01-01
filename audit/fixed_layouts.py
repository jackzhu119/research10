"""S758. Constant-layout support contrasts on disjoint Train and Test files."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from layout_equal import (BASE,ROOT,tab,sequence,LAYOUTS,roster,signal,verify,both,
                          forecast,audit,name,seal)
from panel_clock import frame

OUT=BASE/'s758pred'
PAIRS={'L':[('CB','RC'),('CBCol','CB')],'A':[('CB','RC'),('RD','CB')]}
CAPS={'L':[82,124],'A':[115,116]}


def worker(job):
    g,i,t=job
    assert len(set(a['sha256']for z in t.values()for a in z))==sum(map(len,t.values()))
    r={c:[signal(a,True)for a in t['Train',c]]for c in LAYOUTS[g]}
    heads=both(r)
    result=[]
    for c in LAYOUTS[g]:
        for a in t['Test',c]:
            h=signal(a,False)
            clock=h['times']
            assert (clock['first'].values[1:]-clock['last'].values[:-1]>=205).all()
            v=forecast(a,h,heads,OUT)
            result.append(v)
    return result


def main(g):
    verify(g)
    with ProcessPoolExecutor(3)as pool:
        r=[item for file in pool.map(worker,roster(g)) for item in file]
    x=pd.DataFrame(r)
    limit=x.groupby('condition').shortest.min()
    actual=[min(limit[left],limit[right])for left,right in PAIRS[g]]
    assert actual==CAPS[g]
    audit(758,g,r,OUT,'Test')


if __name__=='__main__':main(sys.argv[1])
