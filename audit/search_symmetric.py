"""Check for earlier sharp sample-size characterizations, odd signal recovery and additive sparse fitting."""
from pathlib import Path
import sys
import pandas as pd
import json
from search_history import ax
from search_schedule import search
from nemar_screen import ROOT
E=[
 'TITLE_ABS:("unbiased estimation" OR "unbiased estimator") AND TITLE_ABS:("symmetric distributions" OR "center of symmetry" OR "location parameter" OR "polynomial functionals")',
 'TITLE_ABS:("median polish" OR "additive row and column" OR "robust two way" OR "two-way additive model") AND TITLE_ABS:("outliers" OR "sparse" OR "contamination")']
C=[
 'unbiased estimation powers center symmetry symmetric distributions sample mean parameter',
 'estimability functions location parameter nonparametric symmetric distributions finite sample unbiased estimates',
 'unbiased estimation functionals symmetric distributions center of symmetry polynomial degree Hoeffding Halmos',
 'unbiased estimation polynomial of the mean minimum sample size symmetric family distributions',
 'nonparametric unbiased estimation finite differences polynomial functionals distributions symmetry location',
 'U-statistics estimating powers mean symmetric distribution moments unbiased estimators',
 'symmetrization unbiased estimation polynomial function parameter symmetry invariant statistics symmetric errors location',
 'distribution free polynomial functional characterization unbiased estimators Fréchet functional equation',
 'unbiased estimation estimable functional statistical functionals parametric mixtures symmetric distributions completeness',
 'unbiased estimation location parameters distribution symmetric Pitman Stein estimators',
 'unbiased estimation mixture models symmetric about unknown point estimation under symmetry UMVU',
 'polynomial unbiased estimation moments correction symmetric noise Appell Gaussian Wick powers latent signal',
 'Fréchet polynomial functional equation differences ridge functions annihilator sums of functions directions',
 'unbiased estimator polynomial degree sample complexity statistical functions Halmos Kolmogorov',
 'nonparametric unbiased estimation functionals in convex families symmetric distributions Hoeffding',
 'sparse gross error identifiability two-way additive effects positive outliers paired median exact recovery',
 'robust two-way additive model median polish Tukey median of pairwise differences row column effects',
 'asymmetric sparse corruption low rank matrix nonnegative two-way homogeneous additive model error bounds',
 'Chebyshev approximation bivariate additive function matrix robust two-way effects max norm tropical approximation outliers',
 'maximum mean cycle L infinity rank one robust low rank approximation matrix row column sparse positive corruption']
A=[
 '(all:"unbiased estimation" OR all:"estimability") AND (all:"symmetric distributions" OR all:"symmetric distribution")',
 '(all:"unbiased estimation" OR all:"unbiased estimator") AND (all:"polynomial functionals" OR all:"function of the mean" OR all:"function of expectation")',
 '(all:"unbiased" AND all:"polynomial") AND (all:"nonparametric estimation" OR all:"symmetric noise")',
 '(all:"median polish" OR all:"two-way additive" OR all:"nonnegative sparse") AND (all:"robust" OR all:"outlier")']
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
    a.drop(columns=['key','abstract']).to_csv(ROOT/'catalog/symmetric_search.csv',index_label='id')
    meta=dict(date_utc='2026-12-26',purpose='Targeted prior-art check. No inference of absence or priority.',
            limits=dict(epmc=100,crossref=30,arxiv=55),counts=counts,raw=len(out),unique=len(a))
    (ROOT/'protocols/search24.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(len(out),len(a),[v['n']for v in counts])
if __name__=='__main__':run(Path(sys.argv[1]))
