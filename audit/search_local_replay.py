"""S282+ Methodological and domain prior-art search. Retain IDs and titles."""
from pathlib import Path
import pandas as pd
import sys,json,re,time,hashlib,requests
from search_schedule import search
from search_history import ax
from nemar_screen import ROOT

E=[
 'DOI:(10.1371/journal.pone.0175856 OR 10.1038/s41597-025-06032-2 OR 10.1016/j.neuroimage.2018.12.046 OR 10.1016/j.neuroimage.2020.117465)',
 'TITLE_ABS:("P300 speller" OR "matrix speller" OR "visual speller") AND TITLE_ABS:("codebook" OR "grouping" OR "label proportions" OR "flashing sequence" OR "memory" OR "repeated sequence" OR "ordering" OR "pseudorandom")',
 'TITLE_ABS:(EEG OR BCI OR "brain-computer interface") AND TITLE_ABS:("temporal leakage" OR "data leakage" OR "spurious decoding" OR "confounding" OR "temporal confounds") AND TITLE_ABS:(stimulus OR design OR trial OR order OR blocks)',
 'TITLE_ABS:(EEG OR MEG) AND TITLE_ABS:("identical sequences" OR "repeated stimulus" OR "identical stimulus" OR "same sequence") AND TITLE_ABS:("task relevance" OR decoding OR attention OR classification)',
 'TITLE_ABS:("inter-subject correlation" OR "intersubject correlation" OR "stimulus identification" OR "template matching") AND TITLE_ABS:(EEG AND (attention OR visual OR audiovisual)) AND TITLE_ABS:(identification OR prediction OR decoding OR repeated)',
]
C=[
 'Testing invariance permutation groups anytime valid e processes support orbit conditional expectation stabilizer sharp lower envelope',
 'anytime valid testing exchangeability non exchangeability pair betting local permutations e value test group invariance swap martingale',
 'repeated measures permutation inference block design exchangeability blocks within trial pseudoreplication decoding EEG causal groups',
 'conditional logistic regression retrospective rank likelihood arbitrary position nuisance stratification permanent permutation invariance',
 'multi-affine optimization positive ratios polytope robust vertex property nonnegative multilinear invariant permutation orbit',
 'EEG RSVP selective attention Grootswagers repeated streams cross decoding objects letters target prioritisation task relevant',
 'Hübner Kindermans learning label proportions speller mixture expectation maximization P300 fixed sequence supervised stimulus order',
 'Brain Invaders 2012 2015b cooperative competitive shared stimulus phase pairing multi user simultaneous dataset P300',
 'identifying repeated sequences event-related evoked potential EEG across sessions repetitions sequence alignment latency-free decoding',
 'conditional permutation test distribution shift bias blocked designs nonexchangeable partial exchangeability group e value stopping'
]
A=[
 '(all:"e-process" OR all:"e-value" OR all:"anytime-valid" OR all:"test martingale") AND (all:"invariance" OR all:"orbit" OR all:"stabilizer")',
 '(all:"testing exchangeability" OR all:"testing permutation invariance") AND (all:"sequential" OR all:"betting" OR all:"anytime")',
 '(all:"e-processes" OR all:"e-values") AND (all:"conditional expectation" OR all:"pointwise optimality" OR all:"admissibility" OR all:"filtration")',
 '(all:"EEG" OR all:"brain-computer interface") AND (all:"temporal confound" OR all:"data leakage" OR all:"trial order" OR all:"stimulus order")',
 '(all:"multi-affine" OR all:"multiaffine") AND (all:"vertices" OR all:"minimum" OR all:"ratio")',
 '(all:"conditional likelihood" OR all:"conditioning on ranks" OR all:"rank likelihood") AND (all:"matching" OR all:"permanent" OR all:"permutations")'
]
def run(dst):
    dst.mkdir(exist_ok=True,parents=True)
    jobs=[(s,q)for s,a in zip(['epmc','crossref','arxiv'],[E,C,A])for q in a]
    out=[];counts=[]
    for i,(s,q)in enumerate(jobs):
        try:
            r=ax(i,q,dst)if s=='arxiv'else search((i,s,q,dst))
            out.extend(r)
            counts.append(dict(service=s,query=q,n=len(r)))
        except Exception as e:counts.append(dict(service=s,query=q,n=0,error=type(e).__name__))
    a=pd.DataFrame(out)
    a['key']=a.doi.mask(a.doi=='',a.title.str.lower().str.strip('.'))
    a=a[a.title!=''].drop_duplicates('key').reset_index(drop=True)
    a.to_csv(dst/'full.csv',index_label='id')
    a.drop(columns=['key','abstract']).to_csv(ROOT/'catalog/local_replay_search.csv',index_label='id')
    meta=dict(date_utc='2026-12-26',purpose='Targeted prior-art check. No inference of absence or priority.',
            limits=dict(epmc=100,crossref=30,arxiv=55),counts=counts,raw=len(out),unique=len(a))
    (ROOT/'protocols/search18.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(len(out),len(a),[v['n']for v in counts])
if __name__=='__main__':run(Path(sys.argv[1]))
