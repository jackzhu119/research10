"""Resolve release inventory separately from participant/electrode analysis."""
import requests,sys,hashlib,concurrent.futures
from pathlib import Path
import pandas as pd
from tu_material import inventory,ROOT
def check(rec):
    url=rec['url']
    out=dict(tag=rec['tag'],release_index=rec['index'],url_sha=hashlib.sha256(url.encode()).hexdigest())
    try:
        with requests.get(url,timeout=(20,50),stream=True)as r:
            return dict(**out,http=r.status_code,bytes=int(r.headers.get('Content-Length',0)),
                header_mat=next(r.iter_content(12),b'').startswith(b'MATLAB'))
    except Exception as e:return dict(**out,http=0,bytes=0,header_mat=False)
def run(base):
    a=inventory(base)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3)as pool:t=pd.DataFrame(pool.map(check,a.to_dict('records')))
    t.to_csv(ROOT/'catalog/tu_access.csv',index=False)
    print(t.groupby(['tag','http','header_mat']).bytes.agg(['size','sum','max']).to_string())
    print(t[~t.header_mat][['tag','release_index','http']].to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
