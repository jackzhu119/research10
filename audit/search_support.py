"""Targeted check for exact choice-support aliasing and nuisance-estimation predecessors."""
from pathlib import Path
import sys
import pandas as pd
import json
from search_history import ax
from search_schedule import search
from nemar_screen import ROOT
E=[
 'TITLE_ABS:(speller OR ERP OR "auditory evoked potentials" OR P300) AND TITLE_ABS:("unlabeled" OR "unsupervised" OR "without calibration" OR "label proportions" OR "training-free") AND TITLE_ABS:(auditory OR visual OR "spelling")',
 'TITLE_ABS:(EEG OR BCI OR "brain-computer interface") AND TITLE_ABS:("stimulus sequence" OR "flash sequence" OR "target-to-target interval") AND TITLE_ABS:(decoding OR design OR optimization OR "random order")',
 'TITLE_ABS:("P300 speller" OR "auditory speller" OR AMUSE OR PASS2D) AND TITLE_ABS:("calibration" OR "unsupervised" OR "zero-training" OR "adaptive" OR "Bayesian")',
 'TITLE_ABS:(P300 OR BCI) AND TITLE_ABS:("data leakage" OR "information leakage" OR "subject-independent" OR "generalization") AND TITLE_ABS:("speller" OR "target order" OR "stimulus design")']
C=[
 'identifiability signed displacement translated simplex categorical latent labels fixed effects nuisance arbitrary proportions',
 'symmetric probability simplex third central moment index of qualitative variation three distinct draws Gini Simpson index',
 'identification permutation latent target effect two-way fixed effects sparse matrix row column shift',
 'shape based classification invariance centered simplex mixture vertices identifiability sign orientation margin unlabeled signal',
 'archetypal analysis simplex endmember identification separability unknown translation latent simplex',
 'method of moments tensor decomposition partially observed categorical data independent groups identifiability additive noise repeat measurements',
 'bias corrected skewness cumulants skewness projection pursuit LDA mixtures empirical unbalanced observations',
 'model multiway clustering Gaussian mixture simplex nuisance subspaces common covariance transformed labels translation separation',
 'unsupervised P300 speller constrained groups symbol probability estimation item bias template adaptive EEG',
 'repeat stimulus salience unbiased discriminant ERP P300 unsupervised item effects cognitive brain computer interface',
 'AMUSE auditory spelling multi-class spatial auditory ERP P300 transfer learning label-free training online calibration PASS2D',
 'matrix classifier stimulus schedule prediction confound leave one participant out speller inadvertent label leakage EEG decoding',
 'signed signal recovery from observations orbit recovery translation unknown permutation blind detection independent draws sample complexity']
A=[
 '(all:"unsupervised" OR all:"blind") AND (all:"P300" OR all:"auditory speller")',
 '(all:"simplex" AND all:"identifiability") AND (all:"mixture" OR all:"translation" OR all:"vertices")',
 '(all:"third moment" OR all:"skewness") AND (all:"Fisher" OR all:"discriminant analysis" OR all:"projection pursuit")',
 '(all:"multi-reference alignment" OR all:"orbit recovery") AND (all:"moment" OR all:"low SNR")',
 '(all:"unknown proportions" OR all:"additive effects") AND (all:"identifiability" OR all:"fixed effects")']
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
            if recent>=3 and s!='arxiv':raise
            if recent>=3 and s=='arxiv':break
    a=pd.DataFrame(out)
    a['key']=a.doi.mask(a.doi=='',a.title.str.lower().str.strip('.'))
    a=a[a.title!=''].drop_duplicates('key').reset_index(drop=True)
    a.to_csv(dst/'full.csv',index_label='id')
    a.drop(columns=['key','abstract']).to_csv(ROOT/'catalog/support_search.csv',index_label='id')
    meta=dict(date_utc='2026-12-26',purpose='Targeted prior-art check. No inference of absence or priority.',
            limits=dict(epmc=100,crossref=30,arxiv=55),counts=counts,raw=len(out),unique=len(a))
    (ROOT/'protocols/search23.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(len(out),len(a),[v['n']for v in counts])
if __name__=='__main__':run(Path(sys.argv[1]))
