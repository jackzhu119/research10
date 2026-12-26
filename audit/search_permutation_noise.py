"""S369. Targeted literature on finite-group noise and invariant estimation."""
from measure_source import BASE,ROOT
from search_selection_loss import search
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import json

terms=[
 'unbiased estimators multisymmetric polynomials multivariate k-statistics polykays finite population sampling',
 'multisymmetric functions ring generators stable multisymmetric polynomials Vaccarino',
 'harmonic polynomials coinvariant algebra symmetric group diagonal harmonics polarization',
 'coinvariant algebra finite reflection groups product harmonic polynomials symmetric group',
 'product of harmonic polynomials finite group maximal degree permutation invariants',
 'unbiased estimation random permutation nuisance measurement errors repeated measures corrected moments',
 'deconvolution repeated measurements Kotlarski moments identification unknown noise distribution',
 'paired replicates unbiased covariance eigenmoments neural representations signal geometry',
 'estimating signal correlation covariance bias repeated measurements neural responses',
 'permutation bias correction cross validated squared distances representational similarity analysis',
 'unbiased estimators trace powers covariance matrix sample spectral moments signal',
 'unbiased kernel alignment finite sample HSIC centering diagonal debiasing',
 'permutation inference RV coefficient modified adjusted matrix correlation',
 'unbiased RV coefficient high dimensional data microarray correlation',
 'matched pair distance covariance permutation independence unbiased estimation',
 'randomization based inference design based estimation variance components blocks randomization',
 'finite group convolution inversion additive invariant noise orbit recovery multi-reference alignment',
 'permutation invariant moments shuffled regression unlabeled sensing noise',
 'higher moments errors in variables repeated measurements moments identification',
 'arbitrary additive effects randomized block design crossover period effects exact unbiased estimation',
 'spectral moment unbiased estimators V-statistics fixed design repeated observations covariance'
]
def run():
    d=BASE/'research/search41';d.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3)as ex:v=list(ex.map(search,[(i,q,d)for i,q in enumerate(terms)]))
    t=pd.DataFrame(sum([r for _,r in v],[]))
    a=t.drop_duplicates('doi').reset_index(drop=True)
    a.to_csv(d/'all.csv',index_label='id')
    a.drop(columns='abstract').to_csv(ROOT/'catalog/permutation_noise_search.csv',index_label='id')
    (ROOT/'protocols/search41.json').write_text(json.dumps(dict(date_utc='2026-12-26',queries=[q for q,_ in v],
      engine='Crossref title',raw=len(t),unique=len(a),scope='Focused precedent screen, no claim of priority.'),indent=1)+'\n')
    print(len(t),len(a))
if __name__=='__main__':run()
