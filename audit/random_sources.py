"""S330. Catalog and pin event tables before testing any external response."""
import os,sys,io,hashlib,json,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
import pandas as pd
from nemar_screen import HOST,fetch,ROOT
from appliance_source import gitid
TARGET=('nm000263','on004252','on007964','on003825','on003885','on003887','on005087','nm000232',
        'nm000128','nm000126','nm000130','on004745','nm000125','nm000121')
def manifest(b,k):
    p=b/'research/s330cat'/k/'manifest.json'
    return json.loads(p.read_bytes())
def sha(v):return hashlib.sha256(v).hexdigest()
def lookup(b):
    index={r['dataset_id']:r for p in (b/'research/s282cat').glob('page-*.json') for r in json.loads(p.read_bytes())['datasets']}
    def one(k):
        a=index[k];v=a['latest_version']
        d=b/'research/s330cat'/k
        z=dict(dataset=k,version=v,license=a['license'],doi=a['concept_doi'],subjects=a['subject_count'],name=a['name'])
        try:
            x=fetch(HOST+k+'/'+v+'/manifest.json',d/'manifest.json')
            r=json.loads(x)
            e=[q for q in r if q['path'].startswith('sub-') and q['path'].endswith('_events.tsv')]
            bfiles=[q for q in r if q['path'].startswith('sub-')and q['path'].endswith(('.eeg','.set','.fdt','.bdf','.edf','.fif','.cnt'))]
            z.update(sha256=sha(x),entries=len(r),events=len(e),event_bytes=sum(t['size']for t in e),
                wave_files=len(bfiles),wave_bytes=sum(t['size']for t in bfiles),
                largest=max((t['size']for t in bfiles),default=0),max_table=max((t['size']for t in e),default=0))
            if not e:return z
            y=sorted(e,key=lambda t:t['path'])[0]
            assert y['bytes_url']==HOST+k+'/'+v+'/'+y['path']
            if y['size']>10000000:return z
            raw=fetch(y['bytes_url'],d/'example.tsv')
            assert y['size']==len(raw)and (gitid(raw)if y['checksum_algorithm']=='git'else sha(raw))==y['checksum']
            df=pd.read_csv(io.BytesIO(raw),sep='\t',low_memory=False)
            z.update(example_sha256=sha(raw),example_count=len(df),design='|'.join(f'{c}={df[c].nunique()}'for c in df.columns[2:14]))
        except Exception as ex:z['issue']=type(ex).__name__
        return z
    with ThreadPoolExecutor(max_workers=3)as t:v=pd.DataFrame(t.map(one,TARGET))
    v.to_csv(ROOT/'catalog/random_order_candidates.csv',index=False)
    print(v[['dataset','events','wave_files','wave_bytes','largest','example_count','design']].to_string(index=False))
if __name__=='__main__':lookup(Path(sys.argv[1]))
