"""S341. Finite assignment and harmonic precedents, kept separate from assignment checks."""
from search_schedule import search
from measure_source import BASE,ROOT
import json,requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
E=[
 'TITLE_ABS:("fixed number treated" OR "fixed treatment allocation" OR "complete randomization") AND TITLE_ABS:("interference" OR "spillover")',
 'TITLE_ABS:("switchback" OR "treatment history" OR "causal excursion") AND TITLE_ABS:("nonparametric" OR "randomized")',
 'TITLE_ABS:("Gratton" OR "congruency sequence effect") AND TITLE_ABS:("sequence" OR "selection")',
 'TITLE_ABS:("randomization" OR "permutation") AND TITLE_ABS:("factorial effects" OR "factorial experiments")']
C=[
 'orthogonal basis for functions over a slice Boolean hypercube Filmus',
 'harmonic multilinear polynomials Poincare slice multislice Hoeffding decomposition Johnson graph',
 'harmonic analysis on slices of Boolean cube representation theory Filmus Mossel',
 'polynomials on slice Boolean hypercube differential poset intersection matrices subset incidence Gottlieb',
 'causal inference interference complete randomization marginal effects direct effects within groups fixed total exposure effects',
 'allocation strategy causal effects fixed treatment saturation direct indirect Hudgens Halloran group randomization',
 'pairwise swap effects causal inference treatment interference design based assignment',
 'unbiased estimator factorial contrast assignment interference nonparametric design higher order effects potential outcomes',
 'randomization treatment effects conditional assignment swap switchback causal estimand treatment sequence',
 'partial interference direct treatment allocation effects Bernoulli design complete randomization stochastic interventions',
 'treatment allocation estimand over overlap population multi arm generalized weights',
 'design based causal effects temporal interference no anticipation lagged causal effects randomized experiments time series',
 'sampling without replacement orthogonal decomposition finite populations Hoeffding statistics degenerate U statistics',
 'design based causal inference randomized experiments nonparametric temporal effects adaptive randomization martingale']
def run():
    d=BASE/'research/search35';d.mkdir(exist_ok=True)
    jobs=[('epmc',s)for s in E]+[('crossref',s)for s in C]
    def get(job):
        i,(k,s)=job;log=dict(i=i,engine=k,term=s)
        try:
            r=search((i,k,s,d));log['n']=len(r);return log,r
        except Exception as e:
            log['error']=type(e).__name__;return log,[]
    with ThreadPoolExecutor(2)as ex:v=list(ex.map(get,enumerate(jobs)))
    a=pd.DataFrame(sum((r for _,r in v),[]))
    a['key']=a.doi.mask(a.doi=='',a.title.str.lower().str.strip('.'))
    z=a[a.title!=''].drop_duplicates('key').reset_index(drop=True)
    z.to_csv(d/'all.csv',index_label='id')
    z.drop(columns=['abstract','key']).to_csv(ROOT/'catalog/fixed_assignment_search.csv',index_label='id')
    log=dict(date_utc='2026-12-26',queries=[t for t,_ in v],raw=len(a),unique=len(z),
        purpose='Bounded prior-art and documentation search for design-based claims. No guarantee of novelty or complete coverage.')
    (ROOT/'protocols/search35.json').write_text(json.dumps(log,indent=1)+'\n')
    print(len(a),len(z),[t.get('n',t.get('error'))for t,_ in v])
if __name__=='__main__':run()
