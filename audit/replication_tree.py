"""List public data components from two registered reports and pin release records."""
from replication_links import D,ROOT,BASE,get
from concurrent.futures import ThreadPoolExecutor
import json,requests,re,hashlib
from urllib.parse import urlparse
import pandas as pd
STUDIES={'z27sn':{'9knds':'Data','9nx8f':'Analysis'},
         '6bd43':{'dnh7u':'Processed data','c9vmx':'Raw','kyz8b':'Analysis'}}
def rec(node,url,tag):
    assert urlparse(url).hostname=='api.osf.io'
    assert re.fullmatch(r'[A-Za-z0-9_-]+',tag)
    log=get((tag,url))
    if log['status']!=200:
        print(node,tag,log['status']);return
    info=json.loads((D/(tag+'.dat')).read_bytes())
    for u in info['data']:
        a=u['attributes']
        uid=u['id']
        if a['kind']=='folder':
            nxt=u['relationships']['files']['links']['related']['href']
            yield from rec(node,nxt,node+'_folder_'+uid)
        else:
            yield dict(node=node,uid=uid,name=a['name'],folder=a['materialized_path'],date=a['date_modified'],
                size=a.get('size'),sha256=a.get('extra',{}).get('hashes',{}).get('sha256'),
                public_url=u['links']['download'])
    if info['links'].get('next'):yield from rec(node,info['links']['next'],tag+'_more')
def one(node):return list(rec(node,f'https://api.osf.io/v2/nodes/{node}/files/osfstorage/',node+'_files'))
def tree():
    nodes=[]
    for name,v in STUDIES.items():
        kids=json.loads((D/f'{name}_children.dat').read_bytes())['data']
        for node,title in v.items():
            ref,=[k for k in kids if k['id']==node]
            assert ref['attributes']['title']==title and ref['attributes']['public']
            nodes.append(node)
    with ThreadPoolExecutor(3)as pool:rows=sum(pool.map(one,nodes),[])
    a=pd.DataFrame(rows);assert not a.empty and a.uid.is_unique
    a.to_csv(D/'files.csv',index=False)
    for key,t in a.groupby('node'):
        print(key,len(t),t['size'].sum(),t.sha256.notna().sum())
        print([(q.name[:80],q.size)for q in t.sort_values('size',ascending=False).itertuples()][:7])
if __name__=='__main__':tree()
