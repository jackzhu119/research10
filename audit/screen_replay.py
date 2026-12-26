"""Metadata-only search for independent, trial-resolved recognition experiments."""
from pathlib import Path
import csv,sys,hashlib,re,json,time
import pandas as pd
from nemar_screen import CATALOG,fetch,ROOT

RX=r'(\bERP[ -]?CORE\b|speller|oddball|steady[ -]?state visual|SSVEP|visual evoked|sustained attention|rapid serial visual|(\bRSVP\b)|sequence learning|sequence memory|pattern repetition|serial reaction|statistical learning|brain invaders|P300|row.column|face recognition|N170|\bN400\b|mismatch negativity|error negativity|response conflict|\bP3b\b|imagined speech)'
def explore(base):
    base.mkdir(exist_ok=True,parents=True)
    rows=[];n=0
    while True:
        z=json.loads(fetch(CATALOG+f'?limit=100&offset={n}',base/f'page-{n}.json'))
        assert z['offset']==n and z['datasets']
        rows.extend(z['datasets'])
        n=len(rows)
        if n>=z['total_count']:break
    table=pd.DataFrame(rows).drop_duplicates('dataset_id')
    def hit(row):
        return bool(re.search(RX,' '.join(str(row.get(k,''))for k in ('name','tasks','description')),re.I))
    mask=table.apply(hit,axis=1)
    sel=table.loc[mask,['dataset_id','concept_doi','name','license','subject_count','file_size_bytes','data_complete']].sort_values('dataset_id')
    sel.to_csv(ROOT/'catalog/replay_search.csv',index=False)
    (base/'search.json').write_text(json.dumps(dict(rows=n,distinct=len(table),matched=len(sel),search=RX),indent=1))
    print(n,len(table),len(sel))
if __name__=='__main__':explore(Path(sys.argv[1]))

TARGET=['nm000132','nm000127','nm000136','nm000195','nm000199','nm000202','nm000215','nm000217',
        'nm000244','nm001192','on003061','on003620','on004018','on004574','on005429','on006466',
        'on006480','on007056','on007069','on004816','on004817','on000117']

def manifests(base):
    import concurrent.futures
    from nemar_screen import HOST
    idx={u['dataset_id']:u for f in base.glob('page-*.json')for u in json.loads(f.read_bytes())['datasets']}
    def get(k):
        if k not in idx:return dict(dataset=k,stage='absent')
        a=idx[k];v=a['latest_version']
        try:
            blob=fetch(HOST+k+'/'+v+'/manifest.json',base/k/'manifest.json')
            rows=json.loads(blob)
            assert all('path'in r for r in rows)
            p=[r for r in rows if r['path'].endswith('_events.tsv')and r['path'].startswith('sub-')]
            return dict(dataset=k,stage='manifest',version=v,subjects=a['subject_count'],license=a['license'],
             descriptor=a['concept_doi'],source=a['source_id'],sha256=hashlib.sha256(blob).hexdigest(),
             records=len(rows),events=len(p),event_bytes=sum(r['size']for r in p),
             tasks='|'.join(sorted({r['path'].split('_task-')[-1].split('_')[0] for r in p if '_task-'in r['path']})))
        except Exception as err:
            return dict(dataset=k,stage=str(err)[:120])
    with concurrent.futures.ThreadPoolExecutor(4)as pool:
        r=list(pool.map(get,TARGET))
    df=pd.DataFrame(r)
    df.to_csv(ROOT/'catalog/replay_candidates.csv',index=False)
    print(df[['dataset','stage','version','events','tasks']].to_string(index=False))
