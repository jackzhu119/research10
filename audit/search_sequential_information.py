"""S360-361. Check prior work on sequential assignment efficiency and selection."""
from search_schedule import search
from measure_source import BASE,ROOT
from concurrent.futures import ThreadPoolExecutor
import json,pandas as pd
E=[
 'TITLE_ABS:("biased coin" OR "permuted block" OR "random allocation rule") AND TITLE_ABS:("optimal" OR "prediction" OR "predictability" OR "selection bias")',
 'TITLE_ABS:("sequential randomization" OR "restricted randomization" OR "restricted randomisation") AND TITLE_ABS:("maximal procedure" OR "optimal" OR "imbalance" OR "randomness")',
 'TITLE_ABS:("microrandomized" OR "micro-randomized" OR "excursion effect") AND TITLE_ABS:("efficient" OR "weighted" OR "causal")',
 'TITLE_ABS:("overlap weights" OR "overlap weighting") AND TITLE_ABS:("multiple treatments" OR "efficiency" OR "dynamic")',
 'TITLE_ABS:("sequential experiments" OR "switchback" OR "carryover effects") AND TITLE_ABS:("optimal design" OR "crossover" OR "average treatment effect")',
 'TITLE_ABS:("de Bruijn" OR "Eulerian") AND TITLE_ABS:("randomization" OR "stimulus history" OR "randomisation" OR "counterbalancing")']
C=[
 'optimal sequential randomization finite horizon worst case predictability selection bias random allocations exact balance randomization entropy dynamic programming Blackwell Hodges',
 'optimal design constrained randomization chronological bias biased coin maximum procedure imbalance expected conditional variance permuted block design',
 'strictly balanced designs randomization allocation sequences predictability binary entropy quadratic loss selection bias dynamic programming clinical trials',
 'optimal randomized experimental design entropy randomization sequential balance minimax selection bias probability guessing treatment assignment',
 'maximizing randomness restricted allocation exact balance minimax dynamic programs optimal biased coin Smith Atkinson sequential experimental design',
 'conditional variance minimization randomized design probability path sequential constrained assignment information overlapping treatment histories',
 'optimal designs randomized time series experiments interference carryover switchback temporal effects sequential randomization design-based',
 'continuous time causal excursions optimal weighting sequential randomization conditional moment efficiency weighted centered least squares',
 'generalized overlap weights multi treatment Li Li variance harmonic overlap estimand optimal weighting propensity scores',
 'optimal experimental design criterion Elfving geometric c optimal heteroscedastic equivalence Kiefer Wolfowitz linear minimax',
 'sequence form behavioral strategy extensive form perfect recall realization plan constraint convex optimization tree information set',
 'Eulerian directed multigraph random traversal last exit tree uniform sampling conditional Markov exchangeability path BEST theorem',
 'maximizing conditional information optimal causal designs treatment assignment policies decision dynamic programming minimax variance inverse probability experimental design',
 'exact sequential Bayesian optimal design information gain finite horizon randomized policies experimental treatment assignment',
 'weighted information over histories optimal randomization design micro-randomized trials schedule minimum probability control information'
]
def run():
    d=BASE/'research/search37';d.mkdir(exist_ok=True)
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
    z.drop(columns=['abstract','key']).to_csv(ROOT/'catalog/sequential_information_search.csv',index_label='id')
    log=dict(date_utc='2026-12-26',queries=[t for t,_ in v],raw=len(a),unique=len(z),
        purpose='Bounded prior-art and documentation search for design-based claims. No guarantee of novelty or complete coverage.')
    (ROOT/'protocols/search37.json').write_text(json.dumps(log,indent=1)+'\n')
    print(len(a),len(z),[t.get('n',t.get('error'))for t,_ in v])
if __name__=='__main__':run()
