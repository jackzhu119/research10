"""S288: version-pinned single-visit P3 recordings. Private buffers only."""
import sys
from pathlib import Path
import pandas as pd
from oddball_design import CORE,VIS,selected
from replay_inputs import members,download,ROOT,pin

DATA=(CORE,VIS)
def aux(k,p):
    if p.startswith('code/')and p.endswith('.txt'):return True
    return p.startswith('sub-') and selected(k,p) and p.endswith(('_channels.tsv','_eeg.json'))
def raw(k,p):
    return p.startswith('sub-') and selected(k,p) and p.endswith(('_eeg.set','_eeg.fdt'))
def part(base,k,n):
    assert k in DATA
    # Common upper bound by input identity, independent of ERP values and inclusion.
    records=members(base,k,raw)
    folders=sorted(set(a['file'].split('/')[0]for a in records))
    assert len(folders)==(40 if k==CORE else 286)
    sz=20 if k==CORE else 35
    batch=folders[(n-1)*sz:n*sz]
    assert len(batch)>0
    out=[w for w in records if w['file'].split('/')[0]in batch]
    assert len(out)==len(batch)*(2 if k==CORE else 1)
    return out

def meta(base):
    a=[x for k in DATA for x in members(base,k,aux)]
    d=download(base/'s288meta',a,4)
    assert len(d)==656
    for q in (base/'s288meta').glob('*/code/*.txt'):
        print(q.name,q.read_text(errors='replace')[:330])
def plan(base):
    rows=[]
    for k,n in [(CORE,2),(VIS,9)]:
        for i in range(1,n+1):
            items=part(base,k,i)
            rows.append(dict(dataset=k,batch=i,n=len(items),size=sum(w['size']for w in items),
                        sha_sequence=pin(''.join(w['checksum']for w in items).encode())))
    t=pd.DataFrame(rows)
    assert t['size'].max()<1500*10**6
    t.to_csv(ROOT/'catalog/oddball_raw_plan.csv',index=False);print(t[['dataset','batch','n','size']])
def get(base,k,n,workers=4):
    rows=part(base,k,n)
    d=download(base/f'wave-{k}-{n:02}',rows,workers)
    if d.sha256.duplicated().any():print('duplicate file hashes',d.sha256.duplicated().sum())

if __name__=='__main__':
    b=Path(sys.argv[1])
    if sys.argv[2]=='meta':plan(b);meta(b)
    else:get(b,sys.argv[2],int(sys.argv[3]))
