"""S330. Pin candidate native headers, display orders and experiment metadata."""
from pathlib import Path
import re,sys,json
from collections import Counter
import pandas as pd
from replay_inputs import download
from random_sources import sha,HOST,ROOT,manifest

KEYS=('nm000232','nm000263','on004252','on007964')
def meta(k,p):
    if '/'not in p and p.lower().startswith(('readme','license','task-','dataset_description','changes')):return True
    if k=='nm000232' and '_task-test'not in p:return False
    if p.startswith('sub-'):return p.endswith(('_channels.tsv','_events.tsv','_eeg.json','_events.json','.vmrk','.vhdr'))
    return p.startswith('sourcedata/') and p.endswith(('_beh.mat','.vmrk','.vhdr','.yaml'))
def make(b,k,pick):
    r=pd.read_csv(ROOT/'catalog/random_order_candidates.csv').set_index('dataset').loc[k]
    assert sha((b/'research/s330cat'/k/'manifest.json').read_bytes())==r.sha256
    a=[]
    for x in manifest(b,k):
        p=x['path']
        if not pick(k,p):continue
        assert x['bytes_url']==HOST+k+'/'+r.version+'/'+p and '..'not in Path(p).parts and not Path(p).is_absolute()
        assert x['checksum_algorithm']in ('git','md5','sha256')
        a.append(dict(dataset=k,file=p,url=x['bytes_url'],size=x['size'],method=x['checksum_algorithm'],checksum=x['checksum']))
    if not a:raise ValueError(k)
    return sorted(a,key=lambda q:q['file'])
def grab(b):
    folder=b/'s330meta'
    a=[q for k in KEYS for q in make(b,k,meta)]
    assert max(q['size']for q in a)<20*1024**2
    stats=[]
    for k,v in download(folder,a,workers=5).groupby('dataset'):
        stats.append(dict(dataset=k,files=len(v),bytes=v['size'].sum(),distinct=v.sha256.nunique(),
                       composite=sha(''.join(v.sha256).encode())))
        print(k,len(v),v['size'].sum(),flush=True)
    pd.DataFrame(stats).to_csv(ROOT/'catalog/random_order_metadata.csv',index=False)
if __name__=='__main__':grab(Path(sys.argv[1]))

