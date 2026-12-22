"""S200. Targeted prior results for the mathematical audit."""
import sys,json
from pathlib import Path
import pandas as pd
from search_schedule import search
C=['partial identification sharp bounds probability absolute difference two potential outcomes fixed marginal distributions symmetric treatment effect Fréchet Makarov', 'optimal coupling maximal probability separation two random variables fixed marginals distance lower bound Strassen Makarov anti concentration', 'Kolmogorov problem distributions functions marginals optimal transport fixed marginals two-sided band sharp lower probability order couplings', 'partial identification competing risks time to event unobserved cause censored treatment outcomes dependence Tsiatis', 'brain computer interface online control stopping criterion target selection success timeouts first target hitting accuracy uncontrolled commands information transfer rate bias', 'EEG BCI success target acquisition evaluation metrics dwell time first passage assistance controller chance performance', 'brain computer interfaces statistical significance feedback time to target censoring BCI literacy detected required class repeated', 'decoding motor imagery BCI self paced stop until correct detection consecutive time windows stand up motor online false positive']
C += ['Strassen existence probability measures given marginals coupling theorem',
 'the exact bound on the distribution function of a sum of two random variables with given marginal distributions Makarov',
 'nonidentifiability competing risks failure times Tsiatis',
 'Hall representatives finite subsets matching systems distinct representatives',
 'On the performance of brain computer interfaces information transfer rate critical evaluation measurement',
 'Dall Aglio Frechet marginals best possible bounds distribution functions Kolmogorov problem']
E=['TITLE_ABS:("brain-computer interface" OR "brain control") AND TITLE_ABS:("target acquisition" OR "time to target" OR "target hitting" OR "dwell time") AND TITLE_ABS:(performance OR success OR throughput)',
'TITLE_ABS:("brain-computer interface" OR "brain-machine interface") AND TITLE_ABS:("information transfer rate" OR "chance level") AND TITLE_ABS:(bias OR limitations OR metrics OR "performance assessment" OR "performance measurement")',
'TITLE_ABS:("brain-computer interface" OR "brain-machine interface") AND TITLE_ABS:("false activations" OR "false positives") AND TITLE_ABS:(asynchronous OR continuous OR "self-paced" OR "motor imagery")']
def run(dst):
    root=Path(__file__).resolve().parents[1]
    dst.mkdir(parents=True,exist_ok=True)
    rows=[];record=[]
    for j,q in enumerate(C+E):
        engine='crossref' if j<len(C) else 'epmc'
        try:
            r=search((j,engine,q,dst))
            rows.extend(r);n=len(r)
        except Exception as e:n=type(e).__name__
        record.append(dict(engine=engine,query=q,results=n))
    t=pd.DataFrame(rows).query("title!=''").drop_duplicates('title').reset_index(drop=True)
    t.to_csv(dst/'detailed.csv',index_label='id')
    t.drop(columns='abstract').to_csv(root/'catalog/stopping_search.csv',index_label='id')
    (root/'protocols/search10.json').write_text(json.dumps(dict(date_utc='2026-12-22',queries=record,
        purpose='Targeted mathematical precedents. No attribution of priority based on search absence.',
        limits=dict(crossref=30,epmc=100),raw=len(rows),unique=len(t)),indent=1)+'\n')
    print(len(rows),len(t),[v['results'] for v in record])
if __name__=='__main__':run(Path(sys.argv[1]))
