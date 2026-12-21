"""Study design and feedback-free online classification. Save titles and IDs only in Git."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import json,sys,re,requests,html,time

E=['TITLE_ABS:(EEG OR BCI OR electroencephalography) AND TITLE_ABS:("trial order" OR "trial sequence" OR "stimulus order" OR "block design" OR "class order") AND TITLE_ABS:(decoding OR classification OR leakage OR classifier)',
'TITLE_ABS:("brain computer interface" OR "motor imagery") AND TITLE_ABS:("class proportions" OR "prior probabilities" OR "class priors" OR "target sequence" OR "sequential dependencies" OR "trial structure") AND TITLE_ABS:(EEG OR BCI)',
'TITLE_ABS:("motor imagery" AND (BCI OR EEG)) AND TITLE_ABS:("previous trial" OR "preceding trial" OR "trial history" OR "intertrial" OR "trial-to-trial" OR "order effects")',
'TITLE_ABS:("motor imagery" OR "brain computer interface") AND TITLE_ABS:("conditional random field" OR "hidden Markov" OR "Bayesian sequential" OR "dynamic programming" OR "sequential decoding") AND TITLE_ABS:(EEG OR electroencephalography)',
'TITLE_ABS:("brain computer interface" OR "BCI" OR EEG) AND TITLE_ABS:("target-to-target interval" OR "sequence constraints" OR "pseudorandom sequence" OR "transitional probabilities") AND TITLE_ABS:(decoder OR decoding OR classifier OR classification OR inference)',
'TITLE_ABS:("random permuted blocks" OR "permuted-block randomization" OR "blocked randomization") AND TITLE_ABS:(prediction OR predictability OR predict OR guessing)']
C=['brain computer interface motor imagery label information leakage experimental design temporal confounds randomized blocks EEG',
'motor imagery BCI sequence classification left right decoding previous trials prior knowledge randomization balance paired labels without feedback',
'EEG motor imagery BCI P300 classification decoding prior probabilities temporal sequence constraints sampling without replacement',
'classification with known class counts test labels finite population constrained assignment optimal joint classification',
'classification under class proportion constraints online prediction without replacement elementary symmetric polynomial conditional Bernoulli',
'EEG decoding spurious performance inflation trial order motor imagery same stimulus sequence time leakage',
'motor imagery brain computer interface conditional likelihood paired trial order comparison contrastive classification',
'BCI competition labels time order predictable class sequence trial bias block EEG acquisition settings']
def clean(t):return re.sub(r'\s+',' ',re.sub('<[^>]+>','',html.unescape(t or ''))).strip()
def search(z):
    ix,service,q,base=z
    if service=='epmc':url='https://www.ebi.ac.uk/europepmc/webservices/rest/search';args={'query':q,'format':'json','pageSize':100,'resultType':'core'}
    else:url='https://api.crossref.org/works';args={'query.bibliographic':q,'rows':30,'select':'title,DOI,published,abstract'}
    f=base/f'{ix}.json'
    if not f.exists():
        for j in range(4):
            r=requests.get(url,params=args,timeout=60)
            if r.status_code not in [429,503]:break
            if j<3:time.sleep(max(5*2**j,int(r.headers.get('Retry-After','5'))))
        r.raise_for_status();f.write_bytes(r.content)
    results=json.loads(f.read_text())
    a=results['resultList']['result'] if service=='epmc' else results['message']['items']
    rows=[]
    for j,d in enumerate(a):
        title=d.get('title','')
        rows.append(dict(index=ix,rank=j+1,engine=service,title=clean(title[0] if isinstance(title,list) and title else title),
            doi=(d.get('doi') or d.get('DOI') or '').lower(),pmc=d.get('pmcid',''),year=str(d.get('pubYear') or d.get('published',{}).get('date-parts',[[None]])[0][0]),
            abstract=clean(d.get('abstractText',d.get('abstract','')))))
    return rows

def run(base,root):
    base.mkdir(parents=True,exist_ok=True)
    jobs=[('epmc',q) for q in E]+[('crossref',q) for q in C]
    with ThreadPoolExecutor(2) as ex:rows=sum(list(ex.map(search,[(i,k,q,base) for i,(k,q) in enumerate(jobs)])),[])
    t=pd.DataFrame(rows);t=t[t.title!=''].copy()
    t['key']=t.doi.mask(t.doi=='',t.title.str.lower().str.strip('.'))
    s=t.drop_duplicates('key').reset_index(drop=True)
    s.to_csv(base/'with_abstracts.csv',index_label='n')
    s.drop(columns=['key','abstract']).to_csv(root/'catalog/schedule_search.csv',index_label='n')
    (root/'protocols/search4.json').write_text(json.dumps(dict(date_utc='2026-12-21',queries=jobs,limits={'epmc':100,'crossref':30},
      raw=len(rows),unique=len(s),key='DOI or lowercased title, first occurrence',purpose='targeted prior-art screen, not systematic or proof of priority'),indent=1)+'\n')
    print(len(rows),len(s))
if __name__=='__main__':run(Path(sys.argv[1]),Path(__file__).resolve().parents[1])
