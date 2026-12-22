"""S275. Targeted prior results for the mathematical audit."""
import sys,json
from pathlib import Path
import pandas as pd
from search_history import ax
from search_schedule import search
C=['Anytime valid testing of exchangeability using martingales e processes universal inference',
   'testing group invariance exchangeability with e values conditional randomization tests orbit permutation e-values evidence',
   'admissibility anytime valid e processes test martingales optimal composite hypothesis maximality admissible e-values',
   'early stopping permutation tests without replacement e-values betting unknown finite population running intersection',
   'off-line and on-line exchangeability testing backward induction test martingale e-process finite categorical',
   'probabilistic record linkage tracking posterior data association permutation permanent bipartite matching marginals matrix distribution',
   'dynamic programming matrix permanent all minors adjoints forward backward algorithm assignment exact marginals posterior sampling permutations']
A=['(all:"exchangeability" OR all:"group invariance") AND (all:"e-process" OR all:"e-values" OR all:"test martingale" OR all:"e-processes")',
   '(all:"admissibility" OR all:"admissible" OR all:"maximal") AND (all:"e-process" OR all:"always-valid" OR all:"anytime-valid")',
   '(all:"permutation test" OR all:"rank test" OR all:"randomization test") AND (all:"e-value" OR all:"anytime" OR all:"optional stopping")',
   '(all:"finite population" OR all:"without replacement" OR all:"martingale closure") AND (all:"e-process" OR all:"test martingale")',
   '(all:"matrix permanent" OR all:"computing permanents") AND (all:"assignment" OR all:"marginals" OR all:"permutation inference")',
   '(all:"exchangeability" OR all:"invariance") AND (all:"test supermartingale" OR all:"conformal test martingales" OR all:"backward induction")']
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
    t.drop(columns='abstract').to_csv(root/'catalog/orbit_search.csv',index_label='id')
    (root/'protocols/search17.json').write_text(json.dumps(dict(date_utc='2026-12-22',queries=record,
        purpose='Targeted mathematical precedents. No attribution of priority based on search absence.',
        limits=dict(crossref=30,arxiv=55),raw=len(rows),unique=len(t)),indent=1)+'\n')
    print(len(rows),len(t),[v['results'] for v in record])
if __name__=='__main__':run(Path(sys.argv[1]))
