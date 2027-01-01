"""Private staging of Study F and N calibration recordings from PhysioNet."""
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
import posterior_edf as source
from first_order import BASE,ROOT,tab
from typing_packets import digest

CAL=BASE/'s785calibration'


def keys(g):
    source.manual()
    dd=[]
    for v in (source.META/'bigp3sha').read_text().splitlines():
        h,p=v.strip().split(None,1)
        if p.startswith(f'bigP3BCI-data/Study{g}/')and '/Train/'in p and p.endswith('.edf'):
            assert '..'not in p
            dd.append((p,h))
    assert len(dd)==len(set(dd))=={'F':90,'N':80}[g]
    return sorted(dd)


def native(g):
    k=[a for a in source.manifest()if '/Study'+g+'/'in a[0]]
    assert len(k)==(180 if g=='F'else 80)
    return k


def get(g):
    source.RAW=CAL
    with ThreadPoolExecutor(4)as pool:
        sizes=list(pool.map(source.acquire,keys(g)))
    d=digest([CAL/p for p,h in keys(g)])
    assert d['size']==sum(sizes)
    tab(785 if g=='F'else 786,'calibration',[d])
    print(g,d,flush=True)


if __name__=='__main__':
    for g in 'FN':get(g)
