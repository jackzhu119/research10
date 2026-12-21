"""S143-144 targeted prior art for pair moments and count-constrained inference."""
from search_schedule import search
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import json,sys
E=['TITLE_ABS:("EEG" OR "brain computer interface" OR "motor imagery") AND TITLE_ABS:("weak supervision" OR "weakly supervised" OR "class proportion" OR "permutation learning" OR "learning from label proportions" OR "class proportions")',
'TITLE_ABS:("EEG" OR "brain computer interface" OR "motor imagery") AND TITLE_ABS:("unsupervised calibration" OR "unsupervised adaptive" OR "zero-label" OR "blind source adaptation" OR "without labels") AND TITLE_ABS:("motor imagery" OR "sensorimotor")',
'TITLE_ABS:("classification" OR "discrimination") AND TITLE_ABS:("unlabeled pairs" OR "pairwise dissimilarity" OR "learning from label proportions" OR "permutation invariant training")']
C=['classification learning dissimilar pairs pairwise similarity unlabeled data equal class priors weak supervision pair comparisons',
'linear discriminant analysis unlabeled class pairs dissimilar samples method of moments covariance latent labels estimating class mean',
'learning from label proportions linear classifiers mean operator bags balanced labels group constraints',
'online classification known counts of labels sequence of examples sampling without replacement Bayesian inference label proportions',
'classification with cardinality constraints exact inference belief propagation marginals conditional assignment permanent distribution',
'online decoding permutation matrix class likelihoods signals assignment without replacement classification EEG',
'EEG motor imagery BCI unsupervised adaptive classifier bias adaptation linear discriminant mean calibration nonstationary',
'unsupervised brain computer interfaces learning from label proportions known class proportions sequence ERP EEG',
'decoding motor imagery EEG trial order leakage balanced randomization previous trials predict target without replacement contrast BCI']
def run(base,root):
    base.mkdir(parents=True,exist_ok=True)
    jobs=[('epmc',q) for q in E]+[('crossref',q) for q in C]
    with ThreadPoolExecutor(2) as ex:rows=sum(list(ex.map(search,[(i,k,q,base) for i,(k,q) in enumerate(jobs)])),[])
    t=pd.DataFrame(rows);t=t[t.title!=''].copy()
    t['key']=t.doi.mask(t.doi=='',t.title.str.lower().str.strip('.'))
    s=t.drop_duplicates('key').reset_index(drop=True)
    s.to_csv(base/'with_abstracts.csv',index_label='n')
    s.drop(columns=['key','abstract']).to_csv(root/'catalog/weak_search.csv',index_label='n')
    (root/'protocols/search5.json').write_text(json.dumps(dict(date_utc='2026-12-21',queries=jobs,limits={'epmc':100,'crossref':30},
      raw=len(rows),unique=len(s),key='DOI or lowercased title, first occurrence',purpose='targeted existing-method screen, not systematic or proof of priority'),indent=1)+'\n')
    print(len(rows),len(s))
if __name__=='__main__':run(Path(sys.argv[1]),Path(__file__).resolve().parents[1])
