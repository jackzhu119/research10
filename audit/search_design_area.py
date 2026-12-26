"""Targeted antecedent screen on disjoint linear design and signal variance."""
from pathlib import Path
import json,sys
import pandas as pd
from search_schedule import search
C=[
'unbiased estimation of quadratic functions linear parameters heteroscedastic errors variance components leave out estimator projection matrix necessary sufficient condition',
'linear model unbiased estimation quadratic functionals heteroscedasticity rank unbiased estimable functions high dimensional quadratic forms Krylov',
'nonparametric unbiased estimation polynomials in regression coefficients estimability heterogeneous linear model interaction leave out',
'optimal unbiased estimation quadratic forms homoskedastic heteroskedastic inference many controls fixed effects homoscedastic higher order bias correction',
'unbiased estimator higher order moments treatment effects heterogeneity leave out estimation variance components skewness fourth order U statistics',
'estimability carryover effects cross-over designs connectedness direct effects graph edge connectivity missing observations robust block designs',
'determinant estimator unbiased minors cross covariance random simplex mixed discriminants independent columns',
'external zonotopal algebra space polynomial span square free products linear forms power ideals matroid',
'matroid constrained exterior algebra wedge spanning partial independent sets tensor product matroid union base packing',
'estimation generalized variance improved unbiased estimator generalized variance covariance determinant independent observations variance dominance',
'unbiased estimator variance crossvalidated Mahalanobis distances representational similarity analysis crossnobis bias variance multivariate noise',
'minimum variance unbiased estimator signal power spectra two independent noise covariance matrices heteroscedastic optimal quadratic estimators null',
'unbiased estimator tr covariance squared unknown mean multivariate nonparametric variance improvement U-statistic high dimensional',
'unbiased estimator variance component of leave-out Kline Saggio Solvsten incomplete block contrasts double deletion nonparametric linear model',
'matroid robust experimental design after deleting observations estimable contrasts minimal redundancy robustness row space',
'minimum variance signal moments estimator covariance spectral trace noise high dimensional response neural representations repeated trials bias'
]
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
    a.drop(columns=['key','abstract']).to_csv(root/'catalog/design_area_search.csv',index_label='id')
    m=dict(date_utc='2026-12-26',queries=log,purpose='Targeted check, neither exhaustive nor a basis for priority claims.',
          limit=30,raw=len(t),unique=len(a))
    (root/'protocols/search30.json').write_text(json.dumps(m,indent=1)+'\n')
    print(len(rows),len(a),[v.get('n')for v in log])
if __name__=='__main__':run(Path(sys.argv[1]))
