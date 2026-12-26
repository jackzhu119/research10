"""S339. Primary and methodological precedents, kept separate from assignment checks."""
from search_schedule import search
from measure_source import BASE,ROOT
import json,requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
E=[
 'TITLE_ABS:("Stroop" OR "congruency sequence") AND TITLE_ABS:("contingency" OR "expectancy" OR "stimulus history")',
 'TITLE_ABS:("permuted block" OR "permuted blocks") AND TITLE_ABS:("selection bias" OR "predictability" OR "sequential assignment")',
 'TITLE_ABS:("micro-randomized" OR "microrandomized") AND TITLE_ABS:("centered" OR "efficient" OR "causal excursion")',
 'TITLE_ABS:("EEG" OR "fMRI" OR "ERP") AND TITLE_ABS:("without replacement" OR "stimulus history" OR "sequence confound") AND TITLE_ABS:("design" OR "bias" OR "prediction")',
 'TITLE_ABS:("Stroop") AND TITLE_ABS:("pseudorandom" OR "proportion congruent" OR "congruency sequence") AND TITLE_ABS:("trial sequence" OR "sampling" OR "predictable" OR "confound")',
 'DOI:10.1177/0956797620904990']
C=[
 'fixed balance congruency sequence effects Gratton task contingency confounds randomized sequences sampling without replacement',
 'randomization without replacement within trial blocks experimental design response latency bias sequence effects carryover reaction time',
 'assignment probabilities constrained randomization probability centered weights time varying treatment effects causal inference treatment history',
 'causal inference for time series experiments randomized treatment history effect carryover design based',
 'recursive residuals tests constancy regression relationships Brown Durbin Evans orthogonal residuals time series',
 'best quadratic unbiased estimator variance components repeated measures experimental designs covariance Rao minimum variance',
 'forward orthogonal deviations panel data dynamic transformation generalized least squares Helmert',
 'unbiased estimator minors determinants matrix gaussian compound matrices exterior representation polynomial statistics',
 'permutation randomized exposure effects negative control lag outcome sequential inverse assignment probabilities',
 'micro randomized trials weighted centered least squares treatment orthogonalized estimating equations excursion effects',
 'permuted block randomization selection bias next treatment allocation conditional probability imbalance Blackwell Hodges',
 'unbiased causal effects of treatment assignments switchback design carryover interference controlled experiments',
 'Kieslich Henninger mouse-tracking responses psychological experiments typical atypical open sesame',
 'Baayen lexical decision latencies languageR lexdec 79 nouns English experiment word frequency randomization']
def run():
    d=BASE/'research/search34';d.mkdir(exist_ok=True)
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
    z.drop(columns=['abstract','key']).to_csv(ROOT/'catalog/history_effect_search.csv',index_label='id')
    log=dict(date_utc='2026-12-26',queries=[t for t,_ in v],raw=len(a),unique=len(z),
        purpose='Bounded prior-art and documentation search for design-based claims. No guarantee of novelty or complete coverage.')
    (ROOT/'protocols/search34.json').write_text(json.dumps(log,indent=1)+'\n')
    print(len(a),len(z),[t.get('n',t.get('error'))for t,_ in v])
if __name__=='__main__':run()
