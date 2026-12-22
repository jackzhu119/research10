"""Targeted prior and external-data search, restricted to bibliographic records."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json
import pandas as pd
from search_schedule import search
E=[
'TITLE_ABS:("beta rebound" OR "beta synchronization" OR "postmovement beta" OR "post-movement beta") AND TITLE_ABS:("motor imagery" OR "brain computer interface") AND TITLE_ABS:(classification OR decoding OR discrimination OR classifier OR BCI)',
'TITLE_ABS:("beta rebound" OR "beta desynchronization" OR "postmovement beta") AND TITLE_ABS:("motor imagery" AND "motor execution")',
'TITLE_ABS:("motor imagery" AND (EEG OR BCI)) AND TITLE_ABS:("eye tracking" OR "gaze" OR oculomotor) AND TITLE_ABS:(decoding OR classification OR dataset OR confounds OR artifacts)',
'TITLE_ABS:("motor imagery" OR "motor execution") AND TITLE_ABS:(dataset OR database) AND TITLE_ABS:(electroencephalography OR EEG) AND TITLE_ABS:("self-paced" OR "eye tracking" OR "both hands" OR "auditory cues" OR "cue modality")',
'TITLE_ABS:("beta rebound" OR "beta synchronization") AND TITLE_ABS:(ocular OR "eye movements" OR saccades OR "muscle activity" OR "movement artifacts")',
'TITLE_ABS:(randomization AND ("permuted blocks" OR "block randomization") AND (predictability OR guessing OR prediction OR leakage))']
C=['EEG motor imagery beta rebound post movement classification ERD and ERS combined ratio laterality features hand brain-computer interface',
'BCI EEG time contrast spatial asymmetry bilateral beta rebound classification combining imagery desynchronization synchronization training free decoding',
'motor imagery EEG gaze eye tracking confounds BCI task cue left right datasets eye movements decoding class bias',
'causal effects sequential randomization repeated within subject lag effects randomized treatments blocks treatment carryover impulse response inference EEG',
'EEG decoding temporal confounds previous trials stimulus order balanced blocks leakage counterbalancing carryover bias brain computer interface',
'sequentially predicting randomized treatment allocations finite balanced blocks with noisy prior assignments blinding selection bias']
def run(dst):
    root=Path(__file__).resolve().parents[1]
    dst.mkdir(exist_ok=True,parents=True)
    jobs=[(k,q) for k,x in [('epmc',E),('crossref',C)] for q in x]
    def fetch(v):
        i,(k,q)=v
        try:
            a=search((i,k,q,dst));return a,len(a)
        except Exception as e:return [],type(e).__name__
    with ThreadPoolExecutor(2) as pool:res=list(pool.map(fetch,enumerate(jobs)))
    rows=sum([a for a,n in res],[])
    record=[dict(engine=k,query=q,results=n) for (k,q),(a,n) in zip(jobs,res)]
    t=pd.DataFrame(rows);t=t[t.title!=''].copy()
    t['key']=t.doi.mask(t.doi=='',t.title.str.lower().str.strip('.'))
    s=t.drop_duplicates('key').reset_index(drop=True)
    s.to_csv(dst/'detailed.csv',index_label='n')
    s.drop(columns=['key','abstract']).to_csv(root/'catalog/rebound_search.csv',index_label='n')
    (root/'protocols/search12.json').write_text(json.dumps(dict(date_utc='2026-12-22',queries=record,
        purpose='Targeted prior-art and open data search. No attribution of priority from absent hits.',
        limits=dict(crossref=30,epmc=100),raw=len(rows),unique=len(s)),indent=1)+'\n')
    print(len(rows),len(s),[v['results'] for v in record])
if __name__=='__main__':run(Path(sys.argv[1]))
