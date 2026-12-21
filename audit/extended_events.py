"""Discovery only. The first one or two distinct task records per archive."""
from pathlib import Path
import json,re,io,hashlib,sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from nemar_screen import HOST,ROOT,fetch

CHOSEN=[113,115,137,138,140,141,142,143,144,145,148,149,151,152,156,158,160,167,171,173,230,233,
        237,267,271,290,292,293,296,297,298,299,302,304,305,306,309,311,312,314,318,320,322,324,
        327,328,329,330,335,1097,1514,1650,1660]
IDS=['nm%06d'%n for n in CHOSEN]+['on003810','on005342','on005963']
def verified(item,p):
    z=fetch(item['bytes_url'],p/item['path'])
    assert len(z)==item['size']
    key=(hashlib.sha1(b'blob '+str(len(z)).encode()+b'\0'+z) if item['checksum_algorithm']=='git'
          else hashlib.sha256(z))
    if key.hexdigest()!=item['checksum']:raise ValueError('Invalid event hash')
    return z

def details(z):
    t=pd.read_csv(io.BytesIO(z),sep='\t',encoding='utf-8-sig')
    if 'trial_type' not in t:return dict(outcome='no_trial_type')
    y=t.trial_type.fillna('missing').astype(str)
    edges=y.str.contains('boundary|EDGE',case=False)
    x=t[~edges];names=y[~edges]
    u,i=np.unique(names,return_inverse=True);k=len(u);n=len(i)
    if k>24 or k<2 or n<2*k:return dict(outcome='unresolved',classes=k,n=n,removed=edges.sum())
    h=n//k
    m=(np.sort(i[:h*k].reshape(h,k),axis=1)==np.arange(k)).all(1)
    return dict(outcome='screened',classes=k,n=n,removed=edges.sum(),gap=x.onset.diff().min(),
           median=x.onset.diff().median(),repeats=(np.diff(i)==0).sum(),groups=h,exact=m.sum(),
           rate=m.mean(),types='|'.join(u)[:140])

def study(job):
    base,ds=job;folder=base/ds
    record=dict(dataset=ds)
    try:
        info=json.loads(fetch(HOST+ds+'/',folder/'root.json'));v=info['versions'][0]
        rows=json.loads(fetch(HOST+v['manifest_url'].lstrip('/'),folder/'manifest.json'))
        record['version']=v['version']
        f=[x for x in rows if x['path'].startswith('sub-') and '/eeg/' in x['path'] and x['path'].endswith('_events.tsv')]
        record['tables']=len(f)
        if not f:return [dict(**record,outcome='no_event_files')]
        selected={}
        for item in f:
            if not 0<item['size']<2**21:continue
            j=re.search('_task-([^_]+)',item['path'])
            if not j or j[1].lower() in ('rest','resting','calibration','baseline'):continue
            selected.setdefault(j[1],item)
            if len(selected)>=2:break
        if not selected:return [dict(**record,outcome='no_small_task_table')]
        return [dict(**record,task=task,source=item['path'],digest=item['checksum'],
                     **details(verified(item,folder))) for task,item in selected.items()]
    except Exception as error:
        return [dict(**record,outcome='error_'+type(error).__name__)]
def run(base):
    v=pd.read_csv(ROOT/'catalog/nemar_candidates.csv').set_index('dataset_id')
    assert set(IDS)<=set(v.index)
    with ThreadPoolExecutor(4) as ex:rows=[a for b in ex.map(study,[(base,x) for x in IDS]) for a in b]
    t=pd.DataFrame(rows)
    t.to_csv(ROOT/'catalog/extended_events.csv',index=False)
    print(len(IDS),t.outcome.value_counts().to_dict())
    view=t[t.outcome=='screened'].sort_values(['rate','n'],ascending=False)
    print(view[['dataset','task','n','classes','repeats','removed','gap','groups','exact','rate']].round(3).head(20).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
