"""S337. Read source archives without installing or executing package code."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,re,tarfile,requests,io
import pandas as pd
from measure_source import BASE,ROOT
PACK={'languageR':'1.6','afex':'1.5-1','mousetrap':'3.2.3','LMERConvenienceFunctions':'3.2'}
DST=BASE/'s337source'
def get(path,url):
    if path.exists():return
    r=requests.get(url,timeout=80)
    r.raise_for_status();path.write_bytes(r.content)
def load(k):
    name=f'{k}_{PACK[k]}.tar.gz';dest=DST/name
    for stem in ['https://cran.r-project.org/src/contrib/','https://cloud.r-project.org/src/contrib/',
                 'https://cran.r-project.org/src/contrib/Archive/'+k+'/','https://cran.rstudio.com/src/contrib/']:
        try:get(dest,stem+name);break
        except requests.RequestException:pass
    else:raise FileNotFoundError(k)
    with tarfile.open(dest)as t:
        def read(path):return t.extractfile(k+'/'+path).read()
        desc=read('DESCRIPTION').decode('utf8',errors='replace')
        version=re.search(r'(?m)^Version: (.*)$',desc)[1]
        assert version==PACK[k]
        n=0
        if k+'/MD5'in t.getnames():
            for row in read('MD5').decode().splitlines():
                h,p=row.split(maxsplit=1);p=p.removeprefix("*")
                assert hashlib.md5(read(p)).hexdigest()==h
                n+=1
        paths=[p for p in t.getnames()if '/data/'in p and p.lower().endswith(('.rda','.rdata','.rds'))]
        print(k,len(paths),[p.split('/')[-1]for p in paths][:80],flush=True)
        return dict(package=k,version=version,url=stem+name,bytes=dest.stat().st_size,
              sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),inner=n,archives=len(paths),
              license=re.search('(?m)^License: (.*)$',desc)[1])
def run():
    DST.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3)as ex:t=list(ex.map(load,PACK))
    pd.DataFrame(t).to_csv(ROOT/'catalog/behavior_sources.csv',index=False)
    print(pd.DataFrame(t)[['package','version','bytes','inner','archives']])
if __name__=='__main__':run()
