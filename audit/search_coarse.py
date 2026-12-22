"""S204. Targeted prior results for the mathematical audit."""
import sys,json
from pathlib import Path
import pandas as pd
from search_schedule import search
C=['Comparison of experiments Blackwell equivalent comparisons binary experiment conditional Bayes risk ROC', 'Blackwell minimum experiment convex order binary likelihood ratio ROC Zonotope lattice information measure', 'Principal partition decomposition of bipartite matching problems ratios balanced flow parametric max flow lexicographic optimal base polymatroid Fujishige', 'Fulkerson equitable bipartite network decompositions ratio network flow balanced server loads decomposition density', 'ratio balanced flows fair division bipartite graphs market clearing Darboux principal sequence network', 'log loss adversarial classification optimal transport least favorable distributions adversarial surrogate risk game Frank Niles Weed', 'adversarial classification optimal transport minimizing Bayes risk logistic loss abstention privacy graph entropy', 'graph entropy conditional entropy bipartite graph perfect graph minimum vertex cover Korner weighted decomposition', 'conditional graph entropy bipartite graph algorithm Körner Simonyi merging local ratio entropy', 'minimum mutual information max entropy conditional unknown joint distribution labels coarsened data transportation polytope', 'Strassen theorem adversarial risk optimal transport robust classification binary least favorable distributions Bayes', 'minimum entropy coupling minimum information experiment shared information redundancy union information Blackwell', 'statistical decision garbling cost sensitive privacy utility tradeoff ROC curve hypothesis testing hockey stick divergence']
E=[]
def run(dst):
    root=Path(__file__).resolve().parents[1]
    dst.mkdir(parents=True,exist_ok=True)
    rows=[];record=[]
    for j,q in enumerate(C+E):
        engine='crossref' if j<len(C) else 'epmc'
        try:
            r=search((j,engine,q,dst))
            rows.extend(r);n=len(r)
        except Exception as e:n=type(e).__name__
        record.append(dict(engine=engine,query=q,results=n))
    t=pd.DataFrame(rows).query("title!=''").drop_duplicates('title').reset_index(drop=True)
    t.to_csv(dst/'detailed.csv',index_label='id')
    t.drop(columns='abstract').to_csv(root/'catalog/coarsening_search.csv',index_label='id')
    (root/'protocols/search11.json').write_text(json.dumps(dict(date_utc='2026-12-22',queries=record,
        purpose='Targeted mathematical precedents. No attribution of priority based on search absence.',
        limits=dict(crossref=30,epmc=100),raw=len(rows),unique=len(t)),indent=1)+'\n')
    print(len(rows),len(t),[v['results'] for v in record])
if __name__=='__main__':run(Path(sys.argv[1]))
