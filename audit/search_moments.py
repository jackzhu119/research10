"""Targeted antecedents for unlabelled template response estimation."""
from pathlib import Path
import sys
import pandas as pd
import json
from search_history import ax
from search_schedule import search
from nemar_screen import ROOT
E=[
 'TITLE_ABS:(P300 OR "ERP speller" OR "code-modulated" OR "evoked potential") AND TITLE_ABS:("unsupervised" OR "label proportions" OR "calibration-free" OR "zero calibration" OR "zero training") AND TITLE_ABS:(BCI OR "brain-computer" OR "speller")',
 'TITLE_ABS:(EEG OR MEG) AND TITLE_ABS:("covariance" OR "second-order" OR "second order" OR "variance components" OR "quadratic estimator") AND TITLE_ABS:("stimulus encoding" OR "stimulus response" OR "stimulus decoding" OR "temporal response function" OR "auditory attention" OR "evoked potentials") AND TITLE_ABS:("unsupervised" OR "blind" OR "self-supervised" OR "unlabeled" OR "unlabelled")',
 'TITLE_ABS:("unsupervised" OR "label free" OR "unlabelled" OR "blind") AND TITLE_ABS:("attention decoding" OR "auditory attention" OR "visual attention") AND TITLE_ABS:(EEG OR MEG)',
 'TITLE_ABS:("common spatial patterns" OR "canonical correlation analysis" OR "reliable components analysis" OR "generalized eigendecomposition" OR "spatial filter") AND TITLE_ABS:(ERP OR EEG) AND TITLE_ABS:("label-free" OR "unlabelled" OR "unsupervised" OR "stimulus-informed")',
 'TITLE_ABS:("target identification" OR "target discrimination" OR "brain-computer interface") AND TITLE_ABS:("stimulus matrix" OR "speller" OR "flashing groups") AND TITLE_ABS:("supervision" OR "Bayesian inference" OR "source separation" OR "without calibration" OR "without training")',
 'TITLE_ABS:("multiple instance learning" OR "learning from label proportions" OR "weak supervision" OR "permutation invariant training" OR "learning from sets") AND TITLE_ABS:("evoked potential" OR EEG OR BCI OR P300)']
C=[
 'unsupervised ERP EEG learning from label proportions expectation maximization P300 speller zero-training Kindermans training-free',
 'generalized eigenvalue decomposition unsupervised P300 BCI supervised calibration free spatial filtering blocks',
 'unsupervised decoder attention auditory stimulus response function neural decoding EEG covariance difference eigenvalue',
 'blind identification of stimulus responses montage known binary coding temporal covariance visual evoked potential',
 'MINQUE quadratic unbiased estimator variance components nuisance covariance singular model minimum norm Rao',
 'regression covariance components unknown nuisance structure identifiability quadratic unbiased estimator genetic method moments Haseman Elston',
 'optimal quadratic estimator covariance components nuisance subtraction power spectrum bias hardening quadratic estimators',
 'unsupervised signal estimation exploiting cyclostationarity stationary noise second order statistics colored noise blind source separation',
 'second order blind identification heteroscedastic noise stationary groups coroICA contrast covariance estimation',
 'robust matched filter convex hull maximin correlation minimum norm point product detection Gaussian',
 'subspace matching unknown deterministic signal covariance matched direction generalized likelihood union subspaces detector',
 'blind template recovery nonuniform group action method moments orbit recovery multiple reference alignment heterogeneity',
 'mask constrained target response estimation in brain computer interface ERP blind template matching hidden targets unsupervised visual attention']
A=[
 '(all:"P300" OR all:"ERP speller") AND (all:"unsupervised" OR all:"label proportions" OR all:"calibration-free")',
 '(all:"attention decoding" OR all:"auditory attention") AND (all:"unsupervised" OR all:"self-supervised" OR all:"canonical correlation")',
 '(all:"variance components" OR all:"covariance components") AND (all:"MINQUE" OR all:"quadratic unbiased" OR all:"method of moments")',
 '(all:"cyclostationarity" OR all:"second order blind identification") AND (all:"colored noise" OR all:"non-stationary noise" OR all:"stationary noise")',
 '(all:"maximin correlation" OR all:"minimum norm point") AND (all:"convex hull" OR all:"robust detection")',
 '(all:"orbit recovery" OR all:"multi-reference alignment") AND (all:"identifiability" OR all:"second moment")']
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
    a.drop(columns=['key','abstract']).to_csv(ROOT/'catalog/moments_search.csv',index_label='id')
    meta=dict(date_utc='2026-12-26',purpose='Targeted prior-art check. No inference of absence or priority.',
            limits=dict(epmc=100,crossref=30,arxiv=55),counts=counts,raw=len(out),unique=len(a))
    (ROOT/'protocols/search20.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(len(out),len(a),[v['n']for v in counts])
if __name__=='__main__':run(Path(sys.argv[1]))
