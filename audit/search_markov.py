"""S237+S238. Targeted literature, citations verified separately."""
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from search_history import ax
from search_schedule import search
E=['TITLE_ABS:(("free choice" OR "freely chosen" OR "free will") AND (choice OR movement) AND (prediction OR decoding) AND (history OR repetition OR sequence OR confound OR bias))',
'TITLE_ABS:(("self-selected" OR "self-paced" OR "free choice" OR "random generation") AND ("previous choices" OR "repetition avoidance" OR "recency" OR "choice history" OR "Markov chain"))',
'TITLE_ABS:(("human random number generation" OR "random sequence generation" OR "random number generation task") AND ("memory" OR "model" OR "repeat" OR "lag"))',
'TITLE_ABS:(("Markov surrogates" OR "Whittle" OR "Eulerian trails") AND (surrogate OR "Markov chains" OR "neural data" OR "permutation test"))',
'TITLE_ABS:(("reaching and grasping" OR "target selection" OR "reaching movement") AND (EEG OR EOG) AND ("self-selected" OR "freely chosen" OR "self-paced" OR "free choice"))']
C=['Markov chains exact significance test for Markov order Pethel Hahs transition counts Whittle formula',
'Whittle frequency totals Markov chains Euler paths transition matrix counts Diaconis Freedman exchangeability',
'Markov type class enumeration exact counting sampling Eulerian graphs higher order constraints Kandel shuffle sequences',
'sequential independence test transition matrix nuisance martingale discrete Markov exchangeability e-values predictable covariate betting conditional randomization',
'finite sample directed information sequential independence test martingale side information Markov permutations transition counts EEG history',
'predict voluntary decisions free will choice history decoding biases fMRI serial dependence previous choice confound',
'prediction of human random generation symbolic sequences turn choices recency last use rank inhibition working memory',
'move to front transform data compression rank recency stack distance permutation random sequence model choices',
'Markovian permutation tests exact conditional randomization inference temporal observations time series adaptive carryover sequential',
'randomized trials betting test martingale partial exchangeability Markov order heldout scores e-process transition probabilities']
A=['(all:"Markov exchangeability" OR all:"Markov type" OR all:"Markov order") AND (all:"test martingale" OR all:"e-process" OR all:"conditional test" OR all:"exact test" OR all:"Whittle")',
'(all:"e-process" OR all:"test martingales" OR all:"e-values") AND (all:"side information" OR all:"Markovian" OR all:"Markov chains" OR all:"partial exchangeability")',
'(all:"testing" AND (all:"Markov order" OR all:"Markov exchangeability" OR all:"Markov surrogates"))',
'(all:"free will" OR all:"voluntary decisions") AND (all:"choice history" OR all:"previous choice" OR all:"decoding")']
def run(base):
    root=Path(__file__).resolve().parents[1]
    base.mkdir(exist_ok=True,parents=True)
    jobs=[(e,q) for e,a in [('epmc',E),('crossref',C),('arxiv',A)] for q in a]
    def call(j):
        e,q=jobs[j]
        try:r=ax(j,q,base) if e=='arxiv' else search((j,e,q,base));return r,len(r)
        except Exception as exc:return [],type(exc).__name__
    with ThreadPoolExecutor(2) as pool:res=list(pool.map(call,range(len(E)+len(C))))
    res.extend(call(j) for j in range(len(res),len(jobs)))
    t=pd.DataFrame([r for u,n in res for r in u]);t=t[t.title!=''].copy()
    s=t.drop_duplicates('title',keep='first').copy()
    s=s[(s.doi=='')|(~s.duplicated('doi'))].reset_index(drop=True)
    s.to_csv(base/'detailed.csv',index_label='id')
    s.drop(columns='abstract').to_csv(root/'catalog/markov_search.csv',index_label='id')
    (root/'protocols/search13.json').write_text(json.dumps(dict(date_utc='2026-12-22',
        purpose='Focused prior evidence and counterexamples, without priority or completeness claims',
        queries=[dict(engine=e,text=q,returned=h[1]) for (e,q),h in zip(jobs,res)],
        limits=dict(arxiv=55,epmc=100,crossref=30),key='first exact title, then lowercase DOI when available',
        raw=len(t),unique=len(s)),indent=1)+'\n')
    print(len(t),len(s),[i for rows,i in res])
if __name__=='__main__':run(Path(sys.argv[1]))
