"""Relevant earlier estimators. Keep abstracts and full responses private."""
from pathlib import Path
import sys,json
import pandas as pd
from search_schedule import search
E=[
'TITLE_ABS:("unbiased estimator" OR "U-statistics") AND TITLE_ABS:("determinant" OR "elementary symmetric" OR "generalized variance") AND TITLE_ABS:("covariance" OR "variance")',
'TITLE_ABS:("powers of covariance" OR "trace of covariance" OR "covariance matrix" OR "spectral moments") AND TITLE_ABS:("unbiased estimation" OR "unbiased estimators")',
'TITLE_ABS:("power sums" OR "eigenmoments" OR "eigenvalue moments" OR "spectrum estimation") AND TITLE_ABS:(unbiased OR U-statistics OR nonparametric)',
'TITLE_ABS:("repeat measurements" OR "measurement error" OR "repeated measurements") AND TITLE_ABS:(covariance OR moments) AND TITLE_ABS:("unbiased estimation" OR "unbiased estimator")',
'TITLE_ABS:("unbiased estimation" OR "U-statistics") AND TITLE_ABS:("minimum sample size" OR degree OR "estimable functionals") AND TITLE_ABS:(nonparametric OR distribution OR polynomial)'
]
C=[
 'unbiased estimation symmetric functions eigenvalues arbitrary covariance matrix trace powers products sample covariance eigenmoments unbiased estimators',
 'extended generalised variances squared simplex volume elementary symmetric functions covariance matrix unbiased U statistics Pronzato Wynn Zhigljavsky',
 'polynomial functionals unbiased estimation nonparametric degree estimable functions minimum number observations von Mises Halmos Hoeffding Fraser Fisher',
 'unbiased estimation minimum degree multivariate polykays generalized k statistics moments sample size joint cumulants products covariances symmetric tensors',
 'estimating trace powers population covariance mean unknown non Gaussian optimal unbiased estimation U statistics high dimensional Chen Qin Li',
 'spectrum estimation covariance matrices method moments high dimensional sample complexity Kong Valiant unbiased estimators spectral moment',
 'eigenmoments repeated presentations noisy responses covariance population signal noise unbiased neural code geometry Pospisil Pillow',
 'unbiased estimation with replicated measurements independent errors in variables multivariate moments unknown noise distribution',
 'mixed discriminants expected characteristic polynomial independent random matrices random vectors covariance determinants moment',
 'estimation of generalized variance determinant covariance matrix nonparametric distribution free minimum variance unbiased squared volume sample simplices',
 'unbiased estimation linear model quadratic forms heteroskedastic leave out estimation Kline Saggio Solvsten high leverage regression effects',
 'connected designs crossover experiments estimating direct effects lag carryover graph treatments optimal design estimability disconnected treatment comparisons',
 'unbiased estimation eigenvalues covariance matrix latent signal noise U statistics order high dimensional spectrum moments Chen Zhang',
 'unbiased estimation of matrix functionals powers covariance symmetrized determinants polynomials minimal order Lehmann'
]
def run(base):
    base.mkdir(exist_ok=True,parents=True)
    root=Path(__file__).resolve().parents[1]
    jobs=[('epmc',q)for q in E]+[('crossref',q)for q in C]
    rows=[];log=[]
    for i,(engine,q)in enumerate(jobs):
        s=dict(id=i,engine=engine,q=q)
        try:
            t=search((i,engine,q,base));rows.extend(t);s['n']=len(t)
        except Exception as e:s['failure']=type(e).__name__
        log.append(s)
    a=pd.DataFrame(rows)
    a['key']=a.doi.mask(a.doi=='',a.title.str.lower().str.strip('.'))
    a=a[a.title!=''].drop_duplicates('key').reset_index(drop=True)
    a.to_csv(base/'full.csv',index_label='id')
    a.drop(columns=['key','abstract']).to_csv(root/'catalog/degree_search.csv',index_label='id')
    meta=dict(date_utc='2026-12-26',queries=log,purpose='Targeted comparison of prior methods. Not systematic. Results do not imply absence or novelty.',
              limits=dict(epmc=100,crossref=30),raw=len(rows),unique=len(a))
    (root/'protocols/search29.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(len(rows),len(a),[z.get('n',z.get('failure'))for z in log])
if __name__=='__main__':run(Path(sys.argv[1]))
