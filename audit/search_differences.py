"""Targeted antecedents for S283-286. Save IDs, author-supplied record titles and queries."""
from pathlib import Path
import sys
import pandas as pd
import json, time
from search_history import ax
from search_schedule import search
from nemar_screen import ROOT
E=[
'TITLE_ABS:(P300 OR speller) AND TITLE_ABS:("stimulus code" OR "error correcting" OR "error-correcting" OR "separable codes" OR "superimposed codes" OR "stimulus matrix" OR "coding scheme" OR "target-to-target interval") AND TITLE_ABS:(BCI OR "brain-computer" OR speller)',
'TITLE_ABS:(ERP OR EEG OR BCI) AND TITLE_ABS:("difference wave" OR "pairwise subtraction" OR "contrastive decoding" OR "difference classifier" OR "pairwise difference") AND TITLE_ABS:(classifier OR classification OR decoding OR "signal detection")',
'TITLE_ABS:(EEG OR ERP OR MEG) AND TITLE_ABS:("attentional selection" OR "attention decoding" OR "selective attention") AND TITLE_ABS:("overlapping images" OR "superimposed" OR "two-back" OR "2-back" OR "object-based" OR RSVP)',
'TITLE_ABS:(EEG OR MEG) AND TITLE_ABS:("attention decoding" OR "task decoding" OR "decoding attention") AND TITLE_ABS:("stimulus-independent" OR "identical stimuli" OR "same stimulus" OR "same stimuli" OR "stimulus invariant" OR "paired" OR "difference signal")',
'TITLE_ABS:("repeated stimuli" OR "repeated trials" OR "stimulus repetitions") AND TITLE_ABS:(EEG OR ERP OR electrocorticography OR "electroencephalography") AND TITLE_ABS:("task relevance" OR "selective attention")',
'TITLE_ABS:("permutation" OR "exchangeability" OR "reverse information projection") AND TITLE_ABS:("e-process" OR "e-values" OR "test martingale" OR "betting" OR "anytime valid")',
'DOI:(10.51628/001c.19129 OR 10.1109/MCI.2018.2807039)'
]
C=[
 'binary Sidon sets distinct sums uniquely decodable codes synchronous adder channel error correcting superimposed code',
 'difference of binary codewords linear nuisance subspace additive multiple access channel signature code separable detectable matrix',
 'error correcting output codes P300 BCI optimal sequence flashing grouping overlap visual evoked potential ensemble',
 'classification attentional state using differences identical sequences superimposed letters object decoding Grootswagers',
 'decoding target frequency attentional modulation paired differences regression EEG evoked response overlap stimuli deconvolution',
 'stimulus repeated distractor condition blind decoding paired observations common noise rejection speller P300',
 'directed information side information causally conditioned log loss optimal gambling horse race Kelly wealth',
 'reverse information projection growth optimal e value composite testing group invariance conditional likelihood',
 'testing exchangeability sequential betting group invariance unknown nuisance conditional group orders rank tests likelihood',
 'partial likelihood sequential likelihood ratio test nuisance parameters fixed effects logistic betting safe anytime valid',
 'Gambling causality sequential testing directed information causal conditioning wealth ratio likelihood',
 'EEG blind decoding learning from label proportions calibration free matrix speller P300 domain adaptation test time'
]
A=[
 '(ti:"separable codes" OR ti:"signature codes" OR ti:"uniquely decodable codes" OR ti:"Sidon sets") AND (all:"binary" OR all:"adder" OR all:"superposition")',
 '(ti:"superimposed codes" OR ti:"signature code" OR ti:"adder channel" OR ti:"uniquely decodable") AND (all:"noisy" OR all:"errors" OR all:"error correcting")',
 '(all:"directed information" OR all:"causal conditioning") AND (all:"gambling" OR all:"Kelly" OR all:"betting")',
 '(all:"e-processes" OR all:"anytime-valid testing" OR all:"test martingale") AND (all:"optimality" OR all:"group invariance" OR all:"symmetry" OR all:"log-optimal")',
 '(all:"conditional likelihood" OR all:"rank likelihood" OR all:"permutation likelihood") AND (all:"testing" OR all:"sequential" OR all:"invariance")',
 '(all:"EEG" OR all:"brain-computer") AND (all:"P300 speller" OR all:"decoding attention") AND (all:"sequence" OR all:"coding" OR all:"difference" OR all:"paired")']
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
    a.drop(columns=['key','abstract']).to_csv(ROOT/'catalog/differences_search.csv',index_label='id')
    meta=dict(date_utc='2026-12-26',purpose='Targeted prior-art check. No inference of absence or priority.',
            limits=dict(epmc=100,crossref=30,arxiv=55),counts=counts,raw=len(out),unique=len(a))
    (ROOT/'protocols/search19.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(len(out),len(a),[v['n']for v in counts])
if __name__=='__main__':run(Path(sys.argv[1]))
