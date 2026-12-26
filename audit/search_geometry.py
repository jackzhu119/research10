"""Targeted screen for subspace dimensions, volume estimation and repeated signals."""
from pathlib import Path
import sys
import pandas as pd
import json
from search_history import ax
from search_schedule import search
from nemar_screen import ROOT
E=[
 'TITLE_ABS:(neural OR neuronal OR fMRI) AND TITLE_ABS:("cvPCA" OR "cross-validated principal components" OR "neural eigenspectrum" OR "eigenvalue spectra" OR "cross-validated dimensionality")',
 'TITLE_ABS:(neural OR neuronal OR fMRI OR "population responses") AND TITLE_ABS:("unbiased" OR "debiased" OR "bias correction") AND TITLE_ABS:("stimulus repeats" OR "stimulus repetitions" OR "participation ratio" OR "representational geometry" OR "representational similarity" OR "neural dimensionality")',
 'TITLE_ABS:("signal correlation" OR "signal covariance" OR "signal variance") AND TITLE_ABS:("noise" AND "unbiased") AND TITLE_ABS:(stimuli OR repetitions OR stimulus OR trials)']
C=[
 'crossvalidated PCA eigenmoments spectra neural dimensionality unbiased estimation stimulus repetitions cross covariance manifold',
 'estimating population spectrum noisy neural recordings eigenvalue moments covariance singular value distribution deconvolution Kong Valiant',
 'elementary symmetric polynomials characterization determinant covariance estimator simplex volumes simplicial variance noise covariance repeated measurements',
 'generalized variance determinant unbiased estimator observation errors covariance matrix simplex volume dispersion intrinsic volumes',
 'crossvalidated unbiased CKA representational similarity analysis RSA neural geometry finite stimuli repeated presentations',
 'cross products replicate observations unknown means matrix determinant noisy measurements unbiased estimator minors elementary symmetric functions',
 'unbiased estimation trace powers covariance spectral moments high dimensional unbiased risk estimators degrees of freedom effective rank',
 'unbiased estimation determinants exterior algebra random matrix characteristic polynomial singular values expectation low rank perturbations',
 'unbiased estimation complete U-statistic product form estimators multisample symmetrization independence Monte Carlo',
 'optimal estimation invariant measurement errors multi sample U-statistics fixed effects heterogeneous variance minimum variance',
 'zonotopal algebra Dahmen Micchelli spaces degree bounded polynomials multiaffine approximation powers ideals',
 'orthogonal tensor projection collision free diagonal free U statistics degenerate kernels hoeffding discrete harmonic multilinear polynomials slice',
 'estimability unbiased higher polynomial moments in heteroscedastic regression repeated measurements fixed design power polynomial contrasts',
 'blind latent dimension estimation neural responses signal to noise ratio cross-validation latent manifold ECoG fMRI EEG',
 'repeat reliability of object representation hierarchy THINGS EEG image decoding trial averages temporal cross-validation']
A=[
 '(all:"cvPCA" OR all:"eigenspectrum") AND (all:"stimuli" OR all:"neural responses" OR all:"neural recordings")',
 '(all:"neural" AND all:"unbiased") AND (all:"participation ratio" OR all:"representational geometry" OR all:"neural dimensionality")',
 '(all:"simplex volumes" OR all:"simplicial variance" OR all:"elementary symmetric polynomials") AND all:"covariance"',
 '(all:"product-form estimators" OR all:"multisample U-statistics" OR all:"multi-sample U-statistics")',
 '(all:"noisy matrix" OR all:"noisy observations") AND (all:"determinant" OR all:"characteristic polynomial") AND (all:"unbiased" OR all:"cross-validation")']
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
    a.drop(columns=['key','abstract']).to_csv(ROOT/'catalog/geometry_search.csv',index_label='id')
    meta=dict(date_utc='2026-12-26',purpose='Targeted prior-art check. No inference of absence or priority.',
            limits=dict(epmc=100,crossref=30,arxiv=55),counts=counts,raw=len(out),unique=len(a))
    (ROOT/'protocols/search27.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(len(out),len(a),[v['n']for v in counts])
if __name__=='__main__':run(Path(sys.argv[1]))
