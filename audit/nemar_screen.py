"""S151+ discovery via NEMAR public catalog. No user or EEG identifiers in query."""
from pathlib import Path
import sys,json,requests,re,time
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
CATALOG='https://api.nemar.org/datasets'
HOST='https://data.nemar.org/'
PAT=r'motor[ -]?(imager|execution|movement)|imagined (hand|limb|movements?)|movement imag|imaginary movements?|fist(s)?\b|sensorimotor rhythm|hand movement|finger tapping|upper.limb|foot movement|repetitive (motor|movement)|lower.limb|motor task|grasping|MI.BCI|EEGMMIDB|BCI Competition|motor intention|motor control|motor attempt'
def fetch(url,f):
    f.parent.mkdir(parents=True,exist_ok=True)
    if not f.exists():
        for j in range(4):
            try:
                r=requests.get(url,timeout=(12,50));r.raise_for_status()
                f.write_bytes(r.content);break
            except requests.RequestException:
                if j==3:raise
                time.sleep(2**j)
    return f.read_bytes()

def collect(folder):
    d=[];n=0;size=None
    while size is None or n<size:
        a=json.loads(fetch(CATALOG+f'?limit=100&offset={n}',folder/f'cat-{n}.json'))
        if size is None:size=a['total_count']
        assert a['total_count']==size and n==a['offset'] and len(a['datasets'])>0
        d+=a['datasets'];n=len(d)
    table=pd.DataFrame(d);u=table.drop_duplicates('dataset_id')
    text=u.name.fillna('')+' '+u.description.fillna('')+' '+u.tasks.astype(str)
    select=text.str.contains(PAT,case=False,regex=True)
    v=u[select].copy()
    v.to_json(folder/'motor.json',orient='records')
    out=v[['dataset_id','concept_doi','name','license','subject_count','n_channels','file_size_bytes','data_complete']].sort_values('dataset_id')
    out.to_csv(ROOT/'catalog/nemar_candidates.csv',index=False)
    print(len(table),len(u),len(v))
    pd.DataFrame([dict(total=size,unique=len(u),matched=len(out))]).to_csv(ROOT/'catalog/nemar_counts.csv',index=False)
if __name__=='__main__':collect(Path(sys.argv[1]))
