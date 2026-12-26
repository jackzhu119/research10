"""S351. Search for previous contrast, balance and scheduling methods."""
from search_schedule import search
from measure_source import BASE,ROOT
from concurrent.futures import ThreadPoolExecutor
import json,pandas as pd
E=[
 'TITLE_ABS:("congruency sequence" OR "conflict adaptation") AND TITLE_ABS:("permutation" OR "feature integration" OR "stimulus set" OR "identification" OR "counterbalance")',
 'TITLE_ABS:("counterbalancing" OR "counterbalanced" OR "serially balanced") AND TITLE_ABS:("Euler" OR "de Bruijn" OR "carry-over" OR "carryover" OR "transition")',
 'TITLE_ABS:("Stroop" OR "flanker") AND TITLE_ABS:("contingency-unbiased" OR "stimulus pairs" OR "stimulus sets" OR "confound-minimized")',
 'TITLE_ABS:("carryover") AND TITLE_ABS:("balanced" OR "uniform") AND TITLE_ABS:("fMRI" OR "stimulus" OR "sensory")',
 'TITLE_ABS:("de Bruijn" OR "Eulerian circuit") AND TITLE_ABS:("cognitive" OR "behavioral" OR "sequential effects")',
 'TITLE_ABS:("congruency sequence") AND TITLE_ABS:("open data" OR "preregistered" OR "multi-lab" OR "registered report" OR "replication")']
C=[
 'contrast estimation full factorial balanced lower order margins orthogonal interaction contrasts structural zeros incomplete factorial design',
 'cyclic minimal trade orthogonal arrays bitrade strength t minimum volume cartesian product cycles binary',
 'loop generic bipartite cycle space estimability interaction contrast incomplete two way layout graph treatment factorial design',
 'de Bruijn cycle counterbalance order effects psychology Euler circuit higher order graph transitions minimum length',
 'carryover balanced designs counterbalancing repeated measures stimuli length randomize serial order Aguirre neuroimaging sequences',
 'congruency sequence effect CSE without repetitions response contingencies confound free stimulus sets Stroop flanker',
 'data reaction time conflict adaptation confound minimized flanker Stroop factorial counterbalanced stimulus transitions public data',
 'incomplete factorial robust design for dropout estimability erasure interaction orthogonal array repeated measurements',
 'Markov bases graph cycles hierarchical model no n way interaction structural zeros algebraic statistics contingency table',
 'fractional factorial restricted randomization sequence design minimal period k factor interaction balance serial correlation',
 'random sequence prior sequential stimulus counterbalancing psychological experiment transitions pseudorandom graph Euler tours',
 'Lorenzo-Seva conflict adaptation stimulus assignment match probability congruency contingency unbiased alternating sets gratton'
]
def run():
    d=BASE/'research/search36';d.mkdir(exist_ok=True)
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
    z.drop(columns=['abstract','key']).to_csv(ROOT/'catalog/cycle_design_search.csv',index_label='id')
    log=dict(date_utc='2026-12-26',queries=[t for t,_ in v],raw=len(a),unique=len(z),
        purpose='Bounded prior-art and documentation search for design-based claims. No guarantee of novelty or complete coverage.')
    (ROOT/'protocols/search36.json').write_text(json.dumps(log,indent=1)+'\n')
    print(len(a),len(z),[t.get('n',t.get('error'))for t,_ in v])
if __name__=='__main__':run()
