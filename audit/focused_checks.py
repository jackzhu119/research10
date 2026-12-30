"""Focused prior art checks for the assessment and device protocols.
Public bibliographic API only. Save the raw metadata privately for traceability.
No novelty or completeness inference from the search result count.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from first_order import BASE,ROOT
from urllib.parse import quote
import hashlib,json,requests,sys,time,csv,re

CACHE=BASE/'comparators30'
DOI={'balancing':'10.1080/01621459.2016.1260466',
     'variance':'10.1080/00031305.1983.10483115',
     'moments':'10.2172/1028931',
     'ds005028':'10.1371/journal.pone.0303390',
     'riemann':'10.1109/TBME.2017.2742541',
     'Euclid':'10.1109/TBME.2019.2913914',
     'sequence':'10.1109/EMBC.2012.6346295',
     'overlap':'10.1088/1741-2560/6/2/026003',
     'EyeBCI':'10.1038/s41597-025-04861-9',
     'WBCIC':'10.1038/s41597-025-04826-y'}
LOOK={
    'adjust':'TITLE_ABS:"covariate-adjusted ROC" AND (AUTH:"Pepe" OR AUTH:"Janes")',
    'source':'TITLE_ABS:"P300" AND (TITLE_ABS:"speller" OR TITLE_ABS:"spelling") AND (TITLE_ABS:"group size" OR TITLE_ABS:"flash size" OR TITLE_ABS:"number of characters" OR TITLE_ABS:"stimulus set size" OR TITLE_ABS:"number of highlighted" OR TITLE_ABS:"target probability")',
    'split':'TITLE_ABS:"EEG" AND (TITLE_ABS:"classification" OR TITLE_ABS:"decoding") AND (TITLE_ABS:"leakage" OR TITLE_ABS:"inflation") AND (TITLE_ABS:"temporal correlation" OR TITLE_ABS:"epochs" OR TITLE_ABS:"overlapping windows" OR TITLE_ABS:"segments")',
    'flash':'(TITLE_ABS:"speller" OR TITLE_ABS:"spelling BCI") AND (TITLE_ABS:"leakage" OR TITLE_ABS:"evaluation bias" OR TITLE_ABS:"cross-validation bias" OR TITLE_ABS:"target sequence" OR TITLE_ABS:"random sequence")',
    'fault':'(TITLE_ABS:"BCI" OR TITLE_ABS:"brain-computer interface") AND TITLE_ABS:"EEG" AND (TITLE_ABS:"channel loss" OR TITLE_ABS:"missing channels" OR TITLE_ABS:"missing electrodes" OR TITLE_ABS:"electrode failure" OR TITLE_ABS:"faulty channels" OR TITLE_ABS:"channel dropout")',
    'quiet':'TITLE_ABS:"motor imagery" AND (TITLE_ABS:"resting-state" OR TITLE_ABS:"resting EEG") AND (TITLE_ABS:"calibration" OR TITLE_ABS:"alignment" OR TITLE_ABS:"bias correction") AND (TITLE_ABS:"EEG" OR TITLE_ABS:"BCI")',
    'weight':'TITLE_ABS:"overlap weights" AND AUTH:"Li F" AND (TITLE_ABS:"propensity" OR TITLE_ABS:"weighting")'
}


def read(k):
    return json.loads((CACHE/(k+'.json')).read_text())


def fetch(k):
    loc=CACHE/(k+'.json')
    if loc.exists():return k,'cached'
    if k in DOI:
        url='https://api.crossref.org/works/'+quote(DOI[k],safe='/')
        params={}
    else:
        url='https://www.ebi.ac.uk/europepmc/webservices/rest/search'
        params={'query':LOOK[k],'format':'json','resultType':'core','pageSize':80}
    for delay in [4,15,45,100,0]:
        try:
            u=requests.get(url,params=params,timeout=(10,32))
            if u.status_code==200:
                z=u.json()
                if k in DOI:
                    if z['message']['DOI'].lower()!=DOI[k].lower():raise ValueError('DOI mismatch')
                    count=1
                else:
                    count=z['hitCount']
                    assert len(z['resultList']['result'])==min(count,80)
                loc.write_bytes(u.content)
                return k,count
            status=u.status_code
            if status in (400,404,403):break
        except requests.RequestException as ex:status=type(ex).__name__
        if delay:time.sleep(delay)
    return k,'unavailable '+str(status)


def index():
    data=[]
    for k in list(DOI)+list(LOOK):
        f=CACHE/(k+'.json')
        if not f.exists():continue
        z=read(k)
        if k in DOI:
            a=z['message']
            items=[(a['DOI'],a['published']['date-parts'][0][0],a['title'][0])]
        else:items=[(b.get('doi',b.get('id','')),b.get('pubYear',''),b.get('title',''))for b in z['resultList']['result']]
        for j,(d,y,t)in enumerate(items):
            data.append((k,j,d,y,' '.join(t.split())))
    with (ROOT/'catalog/comparator_scope.tsv').open('w',newline='')as h:
        w=csv.writer(h,delimiter='\t',lineterminator='\n')
        w.writerow(['topic','position','doi_or_id','year','title']);w.writerows(data)
    print('records',len(data))


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2)as pool:
        for r in pool.map(fetch,list(LOOK)+list(DOI)):print(*r,flush=True)
    index()
