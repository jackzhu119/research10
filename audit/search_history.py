"""Targeted checks on lingering movements, regulatory design and adaptation."""
from pathlib import Path
import json,sys,requests,time
from xml.etree import ElementTree as xml
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from search_schedule import clean,search
E=['TITLE_ABS:("previous trial" OR "preceding action" OR "previous movement" OR "trial history") AND TITLE_ABS:("decoding" OR "electroencephalography" OR "EEG" OR "beta rebound") AND TITLE_ABS:(motor OR movement OR action)',
'TITLE_ABS:("post-movement beta" OR "postmovement beta" OR "beta rebound" OR "beta synchronization") AND TITLE_ABS:("BCI" OR "brain-computer interface" OR "motor imagery" OR decoding)',
'TITLE_ABS:("EEG" OR "electroencephalography") AND TITLE_ABS:("stimulus sequence" OR "sequence learning" OR "pre-stimulus" OR "prestimulus") AND TITLE_ABS:("predictability" OR "confound" OR "carryover") AND TITLE_ABS:(motor OR decoding)',
'TITLE_ABS:("EEG" OR "BCI") AND TITLE_ABS:("bias adaptation" OR "unsupervised adaptation" OR "covariate shift" OR "re-centering" OR "moving average") AND TITLE_ABS:("sensorimotor" OR "motor imagery")',
'TITLE_ABS:("permuted block" OR "block randomization") AND TITLE_ABS:("prediction" OR "imbalance" OR "guess")',
'TITLE_ABS:("Bayesian" OR "joint classification" OR "ordered" OR "sequence") AND TITLE_ABS:("class proportions" OR "label proportions" OR "without replacement") AND TITLE_ABS:(prediction OR classification OR decoding)']
C=['EEG motor imagery BCI post movement beta rebound decoding laterality class carryover next trial',
'previous movement bias next choice beta rebound anticipation pre-stimulus motor EEG MEG',
'decoding sequence of cues EEG confound previous trials random permutation prestimulus trial order',
'EEG BCI motor imagery online discriminant adaptive bias unsupervised mean shift drift updating class means',
'multi-class motor imagery BCI calibration probability uncertainty decoding Riemannian alignment tangent space covariate shift',
'joint Bayesian classification without replacement known class counts dynamic programming sequential inference unknown class bias label constraints',
'conditional likelihood eliminate nuisance location shift classification matched sets order permutation randomization inference',
'Bayesian speaker adaptation unsupervised classification integrate mean shift unknown nuisance parameters online sequence recognition',
'brain computer interface training label proportions unsupervised sequence protocol target priors P300',
'neural decoding leakage predictable task design pseudo-random labels trial time information motor imagery']
A=['(all:"motor imagery" AND (all:"trial order" OR all:"confound" OR all:"temporal leakage" OR all:"carryover"))',
'(all:"brain-computer interface" AND (all:"unsupervised adaptation" OR all:"label proportions" OR all:"bias adaptation" OR all:"mean shift"))',
'(all:"classification" AND (all:"class constraints" OR all:"class proportions" OR all:"label proportions") AND (all:"online" OR all:"sequential" OR all:"Bayesian"))',
'(all:"EEG" AND (all:"temporal confound" OR all:"block design" OR all:"randomization" OR all:"previous trial"))']
def ax(key,q,base):
    f=base/f'{key}.xml'
    if not f.exists():
        r=requests.get('https://export.arxiv.org/api/query',params=dict(search_query=q,start=0,max_results=55),timeout=45)
        time.sleep(3.1)
        r.raise_for_status();f.write_bytes(r.content)
    root=xml.fromstring(f.read_bytes())
    rows=[]
    for j,e in enumerate(root.findall('{*}entry')):
        f=lambda one:e.findtext('{*}'+one) or ''
        if f('title')=='Error':raise ValueError('arXiv query error')
        rows.append(dict(index=key,rank=j+1,engine='arxiv',title=clean(f('title')),doi=f('doi').lower(),
            pmc='',arxiv=f('id').split('/abs/')[-1],year=f('published')[:4],abstract=clean(f('summary'))))
    return rows
def run(base):
    root=Path(__file__).resolve().parents[1]
    base.mkdir(exist_ok=True,parents=True)
    jobs=[(e,q) for e,a in [('epmc',E),('crossref',C),('arxiv',A)] for q in a]
    def call(j):
        e,q=jobs[j]
        try:r=ax(j,q,base) if e=='arxiv' else search((j,e,q,base));return r,len(r)
        except Exception as exc:return [],type(exc).__name__
    with ThreadPoolExecutor(2) as pool:res=list(pool.map(call,range(len(E)+len(C))))
    res.extend(call(j) for j in range(len(res),len(jobs)))
    t=pd.DataFrame([r for u,n in res for r in u]);t=t[t.title!=''].copy()
    s=t.drop_duplicates('title',keep='first').copy()
    s=s[(s.doi=='')|(~s.duplicated('doi'))].reset_index(drop=True)
    s.to_csv(base/'detailed.csv',index_label='id')
    s.drop(columns='abstract').to_csv(root/'catalog/history_search.csv',index_label='id')
    (root/'protocols/search6.json').write_text(json.dumps(dict(date_utc='2026-12-21',
        purpose='targeted search only. Not a systematic review or proof of priority.',
        queries=[dict(engine=e,text=q,returned=h[1]) for (e,q),h in zip(jobs,res)],
        limits=dict(arxiv=55,epmc=100,crossref=30),key='first exact title, then lowercase DOI when available',
        raw=len(t),unique=len(s)),indent=1)+'\n')
    print(len(t),len(s),[i for rows,i in res])
if __name__=='__main__':run(Path(sys.argv[1]))
