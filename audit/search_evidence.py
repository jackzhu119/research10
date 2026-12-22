"""S197. Targeted prior results for the mathematical audit."""
import sys,json
from pathlib import Path
import pandas as pd
from search_history import ax
from search_schedule import search
C=['Keith Ball logarithmically concave functions sections convex sets radial integral norm theorem','Ball theorem convex body radial integral log concave function p norm convexity proof Busemann',
'sequential randomization inference testing betting e-values randomized trials treatment allocation adaptive conditional covariates propensity without replacement',
'sequential nonparametric martingale rank tests conditional independence e-values betting ranks sequential ranks',
'test martingale uniform mixture betting without replacement unknown proportion permutation testing safe anytime valid']
A=['(all:"Ball" AND (all:"Ball bodies" OR all:"Ball\'s theorem" OR all:"radial mean bodies") AND all:"log-concave")',
'(all:"randomization" OR all:"permutation" OR all:"rank-based") AND (all:"betting" OR all:"e-values" OR all:"anytime-valid")',
'all:"sequential" AND (all:"ranks" OR all:"ranks of" OR all:"without replacement") AND (all:"betting" OR all:"martingale" OR all:"e-process")',
'(all:"e-process" OR all:"test martingale") AND (all:"nuisance" OR all:"composite null" OR all:"randomization inference")']
def run(dst):
    root=Path(__file__).resolve().parents[1]
    dst.mkdir(parents=True,exist_ok=True)
    rows=[];record=[]
    for j,q in enumerate(C+A):
        engine='crossref' if j<len(C) else 'arxiv'
        try:
            r=search((j,engine,q,dst)) if engine=='crossref' else ax(j,q,dst)
            rows.extend(r);n=len(r)
        except Exception as e:n=type(e).__name__
        record.append(dict(engine=engine,query=q,results=n))
    t=pd.DataFrame(rows).drop_duplicates('title').reset_index(drop=True)
    t.to_csv(dst/'detailed.csv',index_label='id')
    t.drop(columns='abstract').to_csv(root/'catalog/evidence_search.csv',index_label='id')
    (root/'protocols/search9.json').write_text(json.dumps(dict(date_utc='2026-12-22',queries=record,
        purpose='Targeted mathematical precedents. No attribution of priority based on search absence.',
        limits=dict(crossref=30,arxiv=55),raw=len(rows),unique=len(t)),indent=1)+'\n')
    print(len(rows),len(t),[v['results'] for v in record])
if __name__=='__main__':run(Path(sys.argv[1]))
