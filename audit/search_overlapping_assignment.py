"""S364-S365. Focused precedent screen for sequential conditional word information."""
from measure_source import BASE,ROOT
from search_selection_loss import search
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import json

terms=[
 'optimal design switchback experiments carryover time series treatment sequential assignment',
 'optimal designs for experiments under an interference model sequences carry over crossover',
 'counterbalancing de Bruijn sequences partial counterbalancing history effects',
 'adaptive randomization optimality conditional assignment unpredictability sequence trial',
 'longitudinal overlap weights sequential treatment effects interventions positivity',
 'optimal design conditional probabilities marginal excursion micro randomized trials',
 'sequential optimal design assignment propensity overlap treatment effects time series',
 'variance optimal design dynamic treatment policies temporal interference',
 'sequential treatment assignment Fisher information harmonic mean conditional randomization',
 'optimal randomization carryover effects serial stimuli history balanced random sequences',
 'causal inference time series experiments randomization adaptive assignment multiple treatments',
 'convex optimization realization plans extensive form games dynamic programming history dependent',
 'dynamic programming constrained probability entropy maximizing random Markov path laws optimal design',
 'conditional entropy finite memory maximizing distribution code constrained spectrum Markov types',
 'non-Markovian randomized policies maximizing information finite horizon conditional entropy',
 'online allocation exact quotas concave objective asymptotically optimal randomization',
 'stationary distribution finite words shift-invariant extension coboundary ergodic optimization',
 'conditional proper scoring rules multistep prediction finite horizon entropy rate',
 'optimal sequential design dependent randomization blocked assignment adaptive minimax',
 'optimal block randomization sequential treatment sequence minimax carryover effect overlap'
]
def run():
    d=BASE/'research/search40';d.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3)as ex:v=list(ex.map(search,[(i,q,d)for i,q in enumerate(terms)]))
    t=pd.DataFrame(sum([r for _,r in v],[]))
    a=t.drop_duplicates('doi').reset_index(drop=True)
    a.to_csv(d/'all.csv',index_label='id')
    a.drop(columns='abstract').to_csv(ROOT/'catalog/overlapping_assignment_search.csv',index_label='id')
    (ROOT/'protocols/search40.json').write_text(json.dumps(dict(date_utc='2026-12-26',queries=[q for q,_ in v],
      engine='Crossref title',raw=len(t),unique=len(a),scope='Focused precedent screen, no claim of priority.'),indent=1)+'\n')
    print(len(t),len(a))
    for i,r in a[a.title.str.contains('switchback|overlap weight|sequential treatment assign|counterbalanc|conditional assignment|longitudinal overlap|time series experiments|optimal block random',case=False,na=False)].iloc[:35].iterrows():print(i,r.lead,r.doi,r.title[:74])
if __name__=='__main__':run()
