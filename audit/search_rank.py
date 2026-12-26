"""Screen related work on noise-corrected spectra, repeat budgets, sample reuse, and fixed designs."""
from pathlib import Path
import json,sys,time
import requests,pandas as pd
queries=[
 '("unbiased" OR "cross-validated") AND ("intrinsic dimensionality" OR "effective dimensionality") AND ("neural" OR "brain")',
 '("cross-validated" OR "crossvalidated") AND ("dimensionality" OR "rank estimation" OR "eigenspectrum") AND ("fMRI" OR "neuronal" OR "neural recordings")',
 '("cross-validated PCA" OR "cvPCA" OR "cross-validated principal component") AND ("bias" OR "noise")',
 '("unbiased estimation" OR "unbiased estimator") AND ("neural responses" OR "neural population") AND ("stimuli" OR "dimensionality" OR "spectra")',
 '("representational geometry" OR "representational similarity") AND ("unbiased estimator" OR "unbiased estimate" OR "noise ceiling")',
 '("signal covariance" OR "signal correlation") AND ("unbiased" OR "noise") AND ("repeated measurements" OR "stimulus repeats" OR "trial noise")',
 '("unbiased estimation" OR "unbiased estimators") AND ("determinant" OR "characteristic polynomial") AND ("covariance" OR "mean matrix")',
 '("elementary symmetric polynomials" OR "exterior powers") AND ("covariance matrix" OR "cross covariance") AND ("estimation" OR "unbiased")',
 '("intrinsic volumes" OR "squared volumes" OR "simplicial variance") AND ("covariance" OR "dispersion")',
 '("volume of a simplex" OR "simplex volume") AND ("unbiased estimator" OR "covariance matrix")',
 '("factorial moments" OR "unbiased moments") AND ("noise correction" OR "additive noise") AND "signal"',
 '("unbiased" OR "bias correction") AND ("linear CKA" OR "centered kernel alignment") AND ("noise" OR "repetitions")',
 '("invariant estimation" OR "unbiased estimation") AND ("two-way classification" OR "two-way layout" OR "two way additive" OR "two-way model")',
 '("fixed effects" OR "linear models") AND ("unbiased estimation" OR "unbiasedly estimable") AND ("higher moments" OR "heteroscedasticity" OR "heteroskedasticity")',
 '("moment estimation" OR "U-statistics") AND ("repeated measurements" OR "replicated measurements") AND ("heteroscedastic" OR "bias")',
 '("unbiased" OR "estimable") AND ("power ideals" OR "zonotopal algebra" OR "box splines")',
 '("unbiased" OR "U-statistics") AND ("product empirical measure" OR "independent samples" OR "product-form estimators") AND ("minimum variance" OR "symmetrization")',
 '("measurement errors" OR "noisy observations") AND ("volume sampling" OR "determinantal" OR "minors") AND ("dimension" OR "rank")',
 '("dimensionality" OR "population geometry") AND ("Stringer" OR "THINGS-EEG") AND ("eigenvalues" OR "spectrum")',
 '("U-statistics" OR "unbiased estimators") AND ("two samples" OR "multisample") AND ("symmetric functions" OR "efficiency")',
 '("cross-validation" OR "cross-validated") AND ("rank" OR "dimension") AND ("event-related potentials" OR "P300") AND ("neural representations" OR "spatial filters")']
def read(dst,q,i):
    p=dst/f'oa{i}.json'
    if not p.exists():
        args={'filter':'title_and_abstract.search:'+q,'select':'id,doi,display_name,publication_year,abstract_inverted_index,cited_by_count,authorships','per_page':100}
        r=requests.get('https://api.openalex.org/works',params=args,timeout=45)
        if not r.ok:
            print(i,r.status_code,r.text[:100]);r.raise_for_status()
        p.write_bytes(r.content)
        time.sleep(.6)
    x=json.loads(p.read_text())
    rows=[]
    for w in x['results']:
        if not w.get('display_name'):continue
        a=w.get('abstract_inverted_index')or{}
        rows.append(dict(query=i,title=w['display_name'].strip(),year=w['publication_year'],
           doi=(w.get('doi')or'').removeprefix('https://doi.org/'),oa=w['id'].rsplit('/',1)[-1],
           authors=' '.join((v['author'].get('display_name')or'') for v in w['authorships'][:5]),
           abstract=' '.join(word for j,word in sorted((j,word)for word,pos in a.items() for j in pos))))
    return x['meta']['count'],rows
def run(dst):
    dst.mkdir(exist_ok=True,parents=True)
    rows=[];counts=[];bad=0
    for i,q in enumerate(queries):
        try:
            n,u=read(dst,q,i)
            rows.extend(u);counts.append(dict(q=q,n=n,retained=len(u)))
            bad=0
        except Exception as e:
            counts.append(dict(q=q,error=str(e)[:50]));bad+=1
            if bad>=2:break
    if not rows:raise ValueError('empty')
    a=pd.DataFrame(rows).drop_duplicates('oa')
    a=a[~a.title.str.lower().duplicated()].reset_index(drop=True)
    a.to_csv(dst/'full.csv',index_label='id')
    root=Path(__file__).resolve().parents[1]
    a.drop(columns=['abstract','authors']).to_csv(root/'catalog/rank_search.csv',index_label='id')
    (root/'protocols/search26.json').write_text(json.dumps(dict(date_utc='2026-12-26',source='OpenAlex',field='title_and_abstract.search',
        limit=100,queries=counts,unique=len(a),purpose='Targeted prior-art and related methods screen only.'),indent=1)+'\n')
    print(len(rows),len(a),[v.get('n')for v in counts])
if __name__=='__main__':run(Path(sys.argv[1]))
