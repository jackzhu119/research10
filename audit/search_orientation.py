"""Specific ancestors for resolving a moment sign by a known codebook."""
from pathlib import Path
import sys
import pandas as pd
import json
from search_history import ax
from search_schedule import search
from nemar_screen import ROOT
E=[
 'TITLE_ABS:(EEG OR P300 OR "ERP speller") AND TITLE_ABS:("third-order" OR "third order" OR "skewness" OR "sign ambiguity" OR "higher-order statistics" OR "third moment") AND TITLE_ABS:("classification" OR "unsupervised" OR "orientation" OR "blind")',
 'TITLE_ABS:(P300 OR "event-related potential") AND TITLE_ABS:("unsupervised" OR "calibration-free" OR "blind") AND TITLE_ABS:("codebook" OR "code word" OR "target distribution" OR "stimulus sequence" OR "permutation")',
 'TITLE_ABS:("independent views" OR "multi-view" OR "multiview") AND TITLE_ABS:("identifiability" OR "moments") AND TITLE_ABS:("mixture model" OR "label noise" OR "weak supervision")']
C=[
 'third moment permutation matrices invariant tensor orbit recovery group invariants symmetric group identification',
 'debias skewness heteroscedastic errors unbiased third central moment independent replicates k statistics U statistics',
 'linear models unbiased estimator third moments fixed effects variance residuals skewness KSS leave out',
 'permutation linear assignment higher order moments sign ambiguity skewness hidden signals blind identification',
 'classical tensor decomposition latent variable models multi-view mixtures spectral methods grouped samples moment tensors',
 'cross-fitted moments centered heterogeneous variances diagonal deletion third order unbiased moment tensor repeated measures',
 'unsupervised symbol synchronisation modulation classification blind SNR estimator known constellation sign ambiguity higher order cumulants',
 'blind decoding unknown messages error correcting code moments BCI P300 unsupervised codebook target identification',
 'homogeneous polynomial separation antipodal finite point set Veronese convex hull odd degree positive margin kernel',
 'unsupervised discriminant projection pursuit skewness mixtures skewness maximization unbalanced mixture fisher discriminant',
 'coding and labeling blind matrix speller P300 unsupervised ALS repetition learning label proportions',
 'identifiability rank one tensor independent views moment estimation nuisance robust directions minimum norm']
A=[
 '(all:"multi-view" OR all:"multiview") AND (all:"identifiability" OR all:"moment tensor") AND all:"mixture"',
 '(all:"group action" OR all:"orbit recovery") AND (all:"moments" OR all:"invariant theory")',
 '(all:"skewness" OR all:"third moment") AND (all:"unsupervised" OR all:"blind identification" OR all:"linear discriminant")',
 '(all:"third-order" OR all:"tensor") AND (all:"method of moments" OR all:"cross moments") AND all:"mixture"',
 '(all:"unbiased" OR all:"leave-out") AND (all:"third moment" OR all:"higher-order moments") AND (all:"heteroskedastic" OR all:"linear regression")']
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
    a.drop(columns=['key','abstract']).to_csv(ROOT/'catalog/orientation_search.csv',index_label='id')
    meta=dict(date_utc='2026-12-26',purpose='Targeted prior-art check. No inference of absence or priority.',
            limits=dict(epmc=100,crossref=30,arxiv=55),counts=counts,raw=len(out),unique=len(a))
    (ROOT/'protocols/search22.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(len(out),len(a),[v['n']for v in counts])
if __name__=='__main__':run(Path(sys.argv[1]))
