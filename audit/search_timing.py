"""S273. Targeted timing validation search. One relevance page per query."""
from pathlib import Path
import sys,json,hashlib,time
import requests,pandas as pd
from search_schedule import clean
from external_sources import ROOT
E=['TITLE_ABS:("lab streaming layer" AND (timing OR synchronization OR jitter OR clock OR accuracy OR drift))',
   'TITLE_ABS:((EEG OR electroencephalography) AND ("eye tracking" OR EOG) AND (resynchronization OR "temporal alignment" OR "clock drift" OR "time synchronization" OR "time synchronisation"))',
   'TITLE_ABS:((EEG OR "event-related potential") AND (timing OR latency OR trigger) AND (photodiode OR "hardware synchronization") AND (validation OR jitter OR delay))',
   'TITLE_ABS:(("ERP" OR "event related potential") AND ("latency estimation" OR "latency measure" OR "fractional area latency") AND (simulation OR accuracy OR reliability))',
   'TITLE_ABS:(("hand tracking" OR "motion capture" OR kinematics) AND (EEG OR electroencephalography) AND ("time alignment" OR "time synchronization" OR "clock drift" OR "temporal synchronization"))']
C=['Automatic synchronization clock drift motion data synchronization eye movements EEG recorded signals post hoc alignment LSL time stamp',
   'Time-correlated data streams detect jitter physiological signals without synchronization pulses electrosensor clocks',
   'EEG lab streaming layer timestamp interpolation linear regression jitter time correction post hoc synchronization',
   'Estimating latency from step response center of gravity area under step response pure delay first moment system identification',
   'Changes in latency of event related potentials estimated from derivative evoked response single trial alignment latency correction',
   'Relative offset between asynchronous time series identical sensor sampling knots piecewise linear interpolation synchronization']
EP='https://www.ebi.ac.uk/europepmc/webservices/rest/search'
CR='https://api.crossref.org/works'
def run(base):
    base.mkdir(parents=True,exist_ok=True)
    row=[];logs=[]
    for j,q in enumerate(E+C):
        url=EP if q in E else CR
        args={'query':q,'format':'json','pageSize':65,'resultType':'core'}if q in E else {
              'query.bibliographic':q,'rows':25,'select':'title,DOI,published,abstract'}
        dst=base/f's{j:02}.json'
        if not dst.exists():
            for turn in range(2):
                time.sleep(1.)
                r=requests.get(url,params=args,headers={'Accept':'application/json'},timeout=50)
                if r.status_code not in (429,503):break
                if not turn:time.sleep(10)
            r.raise_for_status();dst.write_bytes(r.content)
        data=json.loads(dst.read_bytes())
        items,nt=(data['resultList']['result'],data['hitCount'])if q in E else (
             data['message']['items'],data['message']['total-results'])
        logs.append(dict(query=j,url=url,params=args,page=1,server_count=nt,received=len(items),
             cumulative=len(row)+len(items),sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
        for i,u in enumerate(items):
            title=u.get('title')or ['']
            row.append(dict(source=j,rank=i+1,title=clean(title[0]if isinstance(title,list)else title),
                doi=(u.get('doi')or u.get('DOI')or '').lower(),pmc=u.get('pmcid',''),
                year=str(u.get('pubYear')or u.get('published',{}).get('date-parts',[[None]])[0][0]),
                abstract=clean(u.get('abstractText',u.get('abstract','')))))
    t=pd.DataFrame(row)
    h=t[t.title!=''].copy()
    k=h.doi.mask(h.doi=='',h.title.str.lower().str.rstrip('.'))
    s=h[~k.duplicated()].reset_index(drop=True)
    info=dict(date_utc='2026-12-22',scope='Targeted prior methods for timing and latency measurement. First relevance page, not exhaustive.',
        eligibility='No date restrictions. Remove empty titles then repeats by lower-case DOI, otherwise normalized title.',
        queries=logs,retrieved=len(t),without_title=len(t)-len(h),duplicate=len(h)-len(s),kept=len(s))
    s.to_csv(base/'papers.csv',index_label='id')
    s.drop(columns='abstract').to_csv(ROOT/'catalog/timing_search.csv',index_label='id')
    (ROOT/'protocols/search16.json').write_text(json.dumps(info,indent=1)+'\n')
    print([(v['server_count'],v['received'])for v in logs],len(s))
if __name__=='__main__':run(Path(sys.argv[1]))
