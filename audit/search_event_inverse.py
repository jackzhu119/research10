"""Targeted antecedent screen on minimum norm estimation and higher polynomial moments."""
from pathlib import Path
import json,sys
import pandas as pd
from search_schedule import search
C=['minimum norm quadratic unbiased estimation variance components Rao invariant MINQUE MIVQUE linear models nonnormal',
 'minimum variance polynomial unbiased estimation regression coefficients least squares estimable functions moments constraints linear models higher order',
 'estimation higher moments cumulants MINQUE minimum norm estimators variance components cubic quartic forms mixed models',
 'unbiased multilinear estimation minimum variance polynomial functions parameter linear model nonparametric higher order influence functions',
 'estimation polynomials of means in linear models unequal errors unbiased estimation determinant generalized variance unbiased parametric model',
 'symmetric tensor product unbiased estimation Hoeffding projection zero mean locally minimum variance nonparametric estimators',
 'multiaffine estimators orthogonal arrays symmetric invariant optimal unbiased estimation spectral moments crossing design',
 'best quadratic unbiased estimator linear models general covariance MINQUE invariant to shifts covariance parameter estimability constraints optimal designs',
 'locally minimum variance unbiased estimator Kagan semiparametric product model infinite dimensional tangent space restricted mean higher order U statistics',
 'Gupta unbiased estimators variance covariance multivariate linear model invariance MANOVA minimum norm',
 'nonparametric unbiased estimator lower bound variance Bhattacharyya inequality local efficiency U-statistics polynomial functional',
 'UMVU estimator finite population mean sampling design polynomial estimator linear unbiased covariance MINQUE generalized least squares',
 'nonparametric efficiency lower bound estimating matrix rank polynomial moments mean parameters higher order tangent set',
 'minimum variance k-statistics polykays polynomial estimates cumulants minimum norm estimation tensor spaces']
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
    a.drop(columns=['key','abstract']).to_csv(root/'catalog/event_inverse_search.csv',index_label='id')
    m=dict(date_utc='2026-12-26',queries=log,purpose='Targeted check, neither exhaustive nor a basis for priority claims.',
          limit=30,raw=len(t),unique=len(a))
    (root/'protocols/search31.json').write_text(json.dumps(m,indent=1)+'\n')
    print(len(rows),len(a),[v.get('n')for v in log])
if __name__=='__main__':run(Path(sys.argv[1]))
