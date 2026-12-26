"""S330. Native waveforms, original test runs only for THINGS-EEG2."""
from random_metadata import make,KEYS,ROOT
from replay_inputs import download
import sys,os,requests,time
from pathlib import Path
import pandas as pd
import re
N={'nm000232':10,'nm000263':5,'on004252':16,'on007964':19}
def pick(k,p):
    if k=='nm000232':return p.startswith('sourcedata/')and p.endswith('_task-test_eeg.eeg')
    if k=='nm000263':return p.startswith('sourcedata/')and p.endswith('.mat')
    return p.startswith('sub-')and p.endswith('_eeg.eeg')
def groups(b,k):
    a=make(b,k,pick)
    if k=='nm000263':a.sort(key=lambda q:int(re.search(r'/S([0-9]+)\.mat',q['file'])[1]))
    width={'nm000232':4,'nm000263':2}.get(k,1)
    assert len(a)==N[k]*width
    for i in range(N[k]):
        t=a[width*i:width*(i+1)]
        if k=='nm000232':assert all(q['file'].startswith(f'sourcedata/sub-{i+1:02}/')for q in t)
        yield i+1,t
def part(b,k,j):return dict(groups(b,k))[j]
def name(k,j):return f's330-{k}-{j:02}'
def plan(b):
    data=[]
    for k in KEYS:
        for j,t in groups(b,k):
            assert all(x['method']=='sha256'for x in t)
            import hashlib
            data.append(dict(dataset=k,batch=j,files=len(t),bytes=sum(u['size']for u in t),
             combined=hashlib.sha256(''.join(x['checksum']for x in t).encode()).hexdigest()))
    a=pd.DataFrame(data)
    print(a.groupby('dataset').agg(files=('files','sum'),total=('bytes','sum'),maximum=('bytes','max')))
    a.to_csv(ROOT/'catalog/random_order_raw.csv',index=False)
def retrieve(b,k,j):
    t=part(b,k,j);d=b/name(k,j)
    for i in range(16):
        try:
            q=download(d,t,workers=3);break
        except (IOError,requests.RequestException)as e:
            if i==15 or ('interrupted'not in str(e)and not isinstance(e,requests.RequestException)):raise
            time.sleep(min(450,30*2**min(i,4)))
    assert q.sha256.nunique()==len(q)and q.sha256.eq(q.checksum).all()
if __name__=='__main__':
    b=Path(sys.argv[1])
    if sys.argv[2]=='plan':plan(b)
    else:retrieve(b,sys.argv[2],int(sys.argv[3]))

