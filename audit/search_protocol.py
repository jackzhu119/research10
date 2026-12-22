"""Focused public database queries for measurement and sequential design effects."""
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from search_history import ax
from search_schedule import search

E=['TITLE_ABS:("OpenViBE" AND ("motor imagery" OR "Graz")) AND ("randomized order" OR "class order" OR "order effects" OR "stimulation order")',
'TITLE_ABS:(("brain-computer interface" OR "motor imagery") AND ("information transfer rate" OR "mutual information" OR "information rate") AND (assumptions OR dependence OR bias OR sequential OR validity OR metrics OR conditional))',
'TITLE_ABS:(("BCI Competition" OR "MOABB" OR "EEG benchmark") AND ("label leakage" OR "data leakage" OR "trial order" OR "confounding" OR "sequence" OR "temporal dependency"))',
'TITLE_ABS:(EEG AND ("time confound" OR "design confound" OR "fixed order" OR "temporal leakage" OR "temporal confound" OR "sequence effects") AND (classifier OR decoding OR stimuli OR classification))',
'TITLE_ABS:(("directed information" OR "information decomposition" OR "information dynamics" OR "causal conditioning") AND ("feedback" OR "history" OR "neural decoding" OR "brain-computer interface"))',
'TITLE_ABS:("permuted block" OR "restricted randomization" OR "randomization inference") AND TITLE_ABS:("imbalance" OR "predictability" OR "selection bias" OR "guessing")']
C=['BCI competition IV dataset 2a fixed sequence class order motor imagery labels EEG leakage identical trial order cue order',
'OpenViBE Graz MI BCI motor imagery randomization trial sequence bias left right alternating cue script',
'brain computer interface EEG information transfer rate independence assumption Markov source dependence consecutive selections language prediction',
'brain computer interface evaluation mutual information transfer rates stimulus class prior distribution word prediction language sequential',
'brain computer interface motor imagery dataset trial sequence confound stimulus randomization block EEG labels time leakage benchmark',
'directed information chain rule causal conditioning feedback communication Bayesian prediction Massey log loss mutual information',
'conditional mutual information value of side information log loss prediction Kelly directed information causal sequential data',
'permutation mixing Bernoulli Laplace model random transpositions finite number of swaps colors urns',
'BCI Graz motor imagery pre-stimulus decoding history trial-to-trial dependence temporal bias pseudo-random sequence',
'brain computer interface user intent prediction prior probabilities expected mutual information gain evaluation statistical dependencies',
'randomization tests matched blocks carryover sequence design sequential betting e-values treatment propensity adaptive',
'brain computer interface decoded movement cursor target information rate performance measures target probability information throughput closed loop']
A=['(all:"brain computer interface" OR all:"motor imagery") AND (all:"trial order" OR all:"data leakage" OR all:"sequence bias" OR all:"temporal confounds" OR all:"randomization")',
'(all:"directed information" AND (all:"log loss" OR all:"sequential prediction" OR all:"causal conditioning"))',
'(all:"brain computer interface" AND (all:"information rate" OR all:"information transfer rate") AND (all:"language model" OR all:"assumptions" OR all:"dependencies"))']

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
    s.drop(columns='abstract').to_csv(root/'catalog/protocol_search.csv',index_label='id')
    (root/'protocols/search8.json').write_text(json.dumps(dict(date_utc='2026-12-22',
        purpose='Focused prior evidence and counterexamples, without priority or completeness claims',
        queries=[dict(engine=e,text=q,returned=h[1]) for (e,q),h in zip(jobs,res)],
        limits=dict(arxiv=55,epmc=100,crossref=30),key='first exact title, then lowercase DOI when available',
        raw=len(t),unique=len(s)),indent=1)+'\n')
    print(len(t),len(s),[i for rows,i in res])
if __name__=='__main__':run(Path(sys.argv[1]))
