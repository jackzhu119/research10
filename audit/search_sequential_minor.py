"""Targeted antecedent screen on predictable carryover, randomized designs, sequence order and noise."""
from pathlib import Path
import json,sys
import pandas as pd
from search_schedule import search
C=['random permutation repeated measures without replacement adaptive carryover treatment effect sequential unbiased estimator conditional expectations',
 'nonparametric inference inference carryover effects cross over design unknown history treatment period contrast unbiased estimation randomization',
 'unbiased estimation interference martingale randomization trials delayed effects effect adaptive covariate baseline time series experiments',
 'causal effect estimation under interference sequential randomization treatment design without replacement Horvitz Thompson switchback temporal carryover',
 'orthogonal scores semiparametric efficient adaptive treatment assignments reinforcement learning action centered bandits nuisance baseline carryover',
 'Helmert contrasts reverse Helmert transformation carryover crossover experiments first-order direct effects random permutation treatments',
 'unbiased determinant estimator martingales exterior power compensation martingale increments compound matrix sequential random permutation',
 'cross validated MANOVA sequential stimulus order confounded EEG ERP representational similarity bias covariance overlap convolution deconvolution',
 'noise unbiased representational geometry randomization order temporal autocorrelation estimates spatial pattern similarity fMRI RSA',
 'balanced randomized block design arbitrary period effects direct effects of treatments repeated measures unbiased estimator random permutation',
 'conditional randomization carryover effects history design based estimation time varying individual treatment effects randomized sequential assignments',
 'inverse probability weighting random permutations predictable finite population random order sampling without replacement treatment position response regression',
 'sequential orthogonalization difference in means forward orthogonal deviations estimators Neyman experimental design adaptive general interference history',
 'independent permutations randomized design serial dependence permutation group exterior powers compound determinant moments standard representation']
def run(dst):
    root=Path(__file__).resolve().parents[1]
    dst.mkdir(parents=True,exist_ok=True)
    rows=[];log=[]
    for i,q in enumerate(C):
        z=dict(engine='crossref',query=q)
        try:v=search((i,'crossref',q,dst));rows+=v;z['n']=len(v)
        except Exception as ex:z['failed']=type(ex).__name__
        log.append(z)
    t=pd.DataFrame(rows);t['key']=t.doi.mask(t.doi=='',t.title.str.lower().str.strip('.'))
    a=t[t.title!=''].drop_duplicates('key').reset_index(drop=True)
    a.to_csv(dst/'full.csv',index_label='id')
    a.drop(columns=['key','abstract']).to_csv(root/'catalog/sequential_minor_search.csv',index_label='id')
    m=dict(date_utc='2026-12-26',queries=log,purpose='Targeted check, neither exhaustive nor a basis for priority claims.',
          limit=30,raw=len(t),unique=len(a))
    (root/'protocols/search33.json').write_text(json.dumps(m,indent=1)+'\n')
    print(len(rows),len(a),[v.get('n')for v in log])
if __name__=='__main__':run(Path(sys.argv[1]))
