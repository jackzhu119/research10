"""S289-90 design disclosure, hidden matching and random graph antecedents."""
from pathlib import Path
import sys,json
import pandas as pd
from search_history import ax
from search_schedule import search
from nemar_screen import ROOT
E=[
 'TITLE_ABS:("oddball" OR "ERP CORE" OR "P300 speller") AND TITLE_ABS:("predictability" OR "stimulus frequencies" OR "stimulus sequence" OR "non-target probability" OR "target probability" OR "stimulus probability" OR "sequence effects")',
 'TITLE_ABS:("categorical oddball" OR "visual oddball" OR "auditory oddball" OR "P300 speller") AND TITLE_ABS:("confound" OR "equiprobable" OR "counterbalanced" OR "fixed count" OR "same stimuli") AND TITLE_ABS:(ERP OR P300 OR P3 OR EEG)',
 'TITLE_ABS:("allocation concealment" OR "permuted block randomization" OR "blocked randomization") AND TITLE_ABS:("prediction" OR "predictability" OR "concealment" OR "guessing")',
 'TITLE_ABS:("ERP CORE" OR "PURSUE") AND TITLE_ABS:("P3b" OR "P300" OR "ERP CORE" OR "event-related potentials")',
 'TITLE_ABS:("brain-computer interface" OR "electroencephalography") AND TITLE_ABS:("stimulus frequency" OR "number of presentations" OR "stimulus sequence") AND TITLE_ABS:("information leakage" OR "target detection" OR "non-target stimuli")']
C=[
 'planted matching unweighted graph recovery random bipartite exact recovery perfect matching threshold partial entropy',
 'planted matching random bipartite graph acyclic directed cycles unique perfect matching threshold exact recovery',
 'random digraph acyclic probability cycle Poisson convergence sparse random directed graph subcritical',
 'random directed graph independent outdegree acyclic simple cycles probability no cycles inclusion exclusion labeled sinks',
 'partial recovery planted perfect matching sparse random graph conditional entropy alternating cycles bipartite',
 'entropy number perfect matchings permanent Bregman bound matching privacy assignment anonymity attacking graph',
 'assignment disclosure allocation concealment balanced randomization selection bias identifiability predictability block constraints',
 'oddball P300 randomization pseudorandomization predictability confounds sequence repetition constraint trial decoding',
 'ERP CORE P3 Kappenman letter probabilities experimental design visual oddball frequency target non-target trial assignment',
 'inference of hidden target assignment using stimulus frequency counts P300 speller information leakage presentation order',
 'conditional law perfect matchings permutation exponential family margins independence likelihood weighted graph',
 'anonymity matching constraints entropy degree disclosure contingency tables']
A=[
 '(ti:"planted matching" OR abs:"planted matching") AND (all:"exact recovery" OR all:"partial recovery" OR all:"perfect matchings" OR all:"threshold")',
 '(ti:"random digraph" OR ti:"random directed graph" OR ti:"acyclic digraphs") AND (all:"acyclic" OR all:"cycles" OR all:"subcritical")',
 '(all:"unique perfect matching" OR all:"alternating cycles") AND (all:"random graph" OR all:"bipartite" OR all:"acyclic")',
 '(all:"random digraph" OR all:"directed random graph") AND (all:"outdegree" OR all:"out-degree" OR all:"given degrees")',
 '(all:"oddball" OR all:"P300 speller") AND (all:"stimulus probability" OR all:"leakage" OR all:"predictable" OR all:"data leakage")',
 '(all:"blocked randomization" OR all:"permuted blocks") AND (all:"selection bias" OR all:"predictability" OR all:"allocation concealment")']
def run(dst):
    dst.mkdir(exist_ok=True,parents=True)
    jobs=[(s,q)for s,a in zip(['epmc','crossref','arxiv'],[E,C,A])for q in a]
    out=[];counts=[]
    recent=0
    for i,(s,q)in enumerate(jobs):
        try:
            r=ax(i,q,dst)if s=='arxiv'else search((i,s,q,dst))
            out.extend(r)
            counts.append(dict(service=s,query=q,n=len(r)))
            recent=0
        except Exception as ex:
            recent+=1
            counts.append(dict(service=s,query=q,n=0,error=type(ex).__name__))
            if recent>=3:raise
    a=pd.DataFrame(out)
    a['key']=a.doi.mask(a.doi=='',a.title.str.lower().str.strip('.'))
    a=a[a.title!=''].drop_duplicates('key').reset_index(drop=True)
    a.to_csv(dst/'full.csv',index_label='id')
    a.drop(columns=['key','abstract']).to_csv(ROOT/'catalog/matching_search.csv',index_label='id')
    meta=dict(date_utc='2026-12-26',purpose='Targeted prior-art check. No inference of absence or priority.',
            limits=dict(epmc=100,crossref=30,arxiv=55),counts=counts,raw=len(out),unique=len(a))
    (ROOT/'protocols/search21.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(len(out),len(a),[v['n']for v in counts])
if __name__=='__main__':run(Path(sys.argv[1]))
