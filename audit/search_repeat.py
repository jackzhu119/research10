"""Focused earlier work in covariance, eigenspectra and bias from finite repeats."""
from pathlib import Path
import json,sys,time
from search_schedule import search
from nemar_screen import ROOT
import pandas as pd
E=[
 'TITLE_ABS:("high-dimensional geometry of population responses" OR "neural eigenspectra" OR "eigenspectra" OR "neural eigenspectrum") AND TITLE_ABS:("natural images" OR "neurons" OR "visual cortex" OR "neuronal")',
 'TITLE_ABS:("unbiased" OR "bias correction" OR "bias-corrected") AND TITLE_ABS:("neural representations" OR "representational similarity" OR "crossnobis")',
 'TITLE_ABS:("neural dimensionality" OR "participation ratio") AND TITLE_ABS:(estimation OR estimator OR bias OR unbiased OR noise)',
 'AUTH:Pospisil AND (AUTH:Pillow OR TITLE_ABS:("signal" OR "noise" OR "eigenspectrum"))',
 'TITLE_ABS:("natural images" AND "visual cortex") AND TITLE_ABS:("spectrum" OR "eigenvalues" OR "power law" OR "neural manifold")',
 'TITLE_ABS:("cross-validated" AND "dimensionality") AND TITLE_ABS:(neural OR brain OR cortex)',
 'TITLE_ABS:("unbiased" OR "repetitions" OR "eigenvalues") AND TITLE_ABS:("centered kernel alignment" OR "cross-validated PCA" OR "noise ceiling")',
 'TITLE_ABS:("visual object recognition" AND "EEG") AND TITLE_ABS:("THINGS" OR "encoding" OR "noise ceiling")']
C=[
 'Diedrichsen Comparing representational geometries using whitened unbiased distance matrix similarity',
 'Pospisil revisiting eigenspectrum neural responses Stringer neural spectral moments moment method',
 'unbiased estimation intrinsic volumes trace moments covariance determinant volume scatter simplicial Pronzato Wynn entropy',
 'Kong Valiant spectrum estimation eigenvalue distribution sample complexity spectral moments',
 'product-form estimators Kuntz Cruces Johansen Monte Carlo exploiting independence',
 'Dimension estimation neural population geometry from insufficient samples intrinsic dimension participation ratio',
 'unbiased estimation of centered kernel alignment repeated stimulus trials noise neural representations similarity',
 'Gaussian unbiased estimation of mean powers estimator symmetric distributions minimum sample size degree polynomial estimation'
]
def run(base):
    base.mkdir(parents=True,exist_ok=True)
    items=[];results=[]
    for i,(u,q)in enumerate([('epmc',v)for v in E]+[('crossref',v)for v in C]):
        try:
            r=search((i,u,q,base))
            items.append(dict(q=q,engine=u,n=len(r)))
            results.extend(r)
        except Exception as e:items.append(dict(q=q,engine=u,error=type(e).__name__))
    x=pd.DataFrame(results)
    x=x[x.title!=''].drop_duplicates('title').reset_index(drop=True)
    x.to_csv(base/'full.csv',index_label='id')
    x.drop(columns=['abstract']).to_csv(ROOT/'catalog/repeat_search.csv',index_label='id')
    (ROOT/'protocols/search28.json').write_text(json.dumps(dict(date_utc='2026-12-26',queries=items,limits=dict(epmc=100,crossref=30),purpose='Focused prior art. No inference from absence.',unique=len(x)),indent=1)+'\n')
    print(len(x),[v.get('n')for v in items])
    for i,r in x.iterrows():
        s=r.title.lower()
        if any(k in s for k in ['eigenspec','power law','dimensionality of neural','kernel alignment','noise correction','high-dimensional geometry','spectra of neural','stimulus repetitions','product-form estimator','simplicial variance','simplex volumes','volume-based'])or (i<380 and 'unbiased' in s):print(i,r.title[:105])
if __name__=='__main__':run(Path(sys.argv[1]))
