"""Focused prior-art and dataset search. No screen for priority or pooled estimates.
A = label-free directional error and laterality correction; B = script and schedule
leakage with repeatable design remedies; C = known missing electrodes. D = independent data.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from urllib.parse import urlencode
from pathlib import Path
import requests,json,re,sys,hashlib
import pandas as pd
from first_order import ROOT,BASE

D=BASE/'impact_search'
M='TITLE_ABS:("motor imagery" OR "sensorimotor rhythm" OR "SMR-BCI") AND TITLE_ABS:(EEG OR BCI OR "brain-computer")'
P='TITLE_ABS:(EEG OR "brain-computer interface" OR BCI)'
E={
'A1':M+' AND TITLE_ABS:("resting state" OR "resting EEG" OR "task-free") AND TITLE_ABS:(predict* OR forecast* OR calibrat* OR align* OR performance)',
'A2':M+' AND TITLE_ABS:("classifier bias" OR "bias adaptation" OR "bias correction" OR "bias update" OR "class-wise" OR "class-specific" OR "class dependent" OR "class-wise accuracies" OR "directional bias" OR "decision threshold")',
'A3':M+' AND TITLE_ABS:("unsupervised adaptation" OR "re-centering" OR "re-centre" OR "recentering" OR "Riemannian Procrustes" OR "Euclidean alignment")',
'A4':M+' AND TITLE_ABS:("laterality" OR "asymmetry" OR "lateralization" OR "bias") AND TITLE_ABS:("performance prediction" OR "BCI performance" OR "BCI control" OR "classification bias" OR "resting state")',
'B1':P+' AND TITLE_ABS:("data leakage" OR "leakage" OR "confounds" OR "inflated accuracy") AND TITLE_ABS:("trial order" OR "stimulus sequence" OR "temporal" OR "block design" OR "overlapping windows" OR "overlapping epochs" OR "P300" OR "speller")',
'B2':P+' AND TITLE_ABS:("P300" OR "speller" OR "spelling BCI") AND TITLE_ABS:("stimulus order" OR "target order" OR "counterbalancing" OR "randomization" OR "target sequence" OR "flash sequence" OR "flashing sequence" OR "stimulus scheduling" OR "presentation order")',
'B3':P+' AND TITLE_ABS:("sequence learning" OR "counterbalanc*" OR "stimulus schedule" OR "sequence effects") AND TITLE_ABS:("classifier" OR "classification" OR "decoding")',
'C1':M+' AND TITLE_ABS:("missing channel*" OR "bad channel*" OR "channel loss" OR "channel dropout" OR "electrode dropout" OR "missing electrode*" OR "channel reconstruction")',
'D1':M+' AND TITLE_ABS:("dataset" OR "data set" OR "open data") AND TITLE_ABS:("eyes open" OR "resting" OR "multi-session" OR "multisession" OR "longitudinal" OR "multi-day")',
'D2':'TITLE_ABS:("P300" OR "ERP speller" OR "spelling BCI") AND TITLE_ABS:("dataset" OR "data set" OR "open data") AND TITLE_ABS:("speller" OR "copy spelling" OR "brain computer interface")'
}
C={
'A5':'EEG BCI motor imagery estimation classifier bias unsupervised adaptation classifier output mean threshold shift class bias',
'A6':'EEG motor imagery brain computer interface resting state error asymmetry classification bias predict right left performance',
'B4':'EEG decoding dataset inflation stimulus order temporal leakage same training test sequence BCI P300 speller',
'B5':'position counterbalanced repeated stimuli equal order effect first order carryover experimental design constrained presentation order behavioral experiment',
'B6':'equitable edge coloring bipartite multigraph balanced schedules experimental design randomization variance optimality',
'B7':'P300 speller flashing sequence bias target selection presentation order target first row column paradigm',
'B8':'random permutation variance combinatorial central limit theorem Hoeffding sum matrix permutation',
'C2':'EEG brain computer interface missing electrodes channel failure covariance spatial interpolation motor imagery prediction'
}
T={'D3':'titles.title:("motor imagery") AND types.resourceTypeGeneral:Dataset',
   'D4':'titles.title:("P300" OR "speller") AND types.resourceTypeGeneral:Dataset'}
H={'I1':'https://www.bbci.de/competition/iii/', 'I2':'https://www.bbci.de/competition/iii/desc_II.pdf',
   'I3':'https://www.bbci.de/competition/iii/true_labels/true_labels_II.txt',
   'I4':'https://www.bbci.de/competition/ii/', 'I5':'https://www.bbci.de/competition/iv/results/',
   'I6':'https://www.bbci.de/competition/iii/results/'}


def extract(key,content):
    if key in H:return 1,[]
    z=json.loads(content)
    if key in E:
        return z['hitCount'],[(r.get('doi',''),r.get('title',''),r.get('pubYear',''),r.get('pmcid',''),r.get('abstractText',''))
                             for r in z['resultList']['result']]
    if key in C:
        return z['message']['total-results'],[(r.get('DOI',''),r.get('title',[''])[0],r.get('issued',{}).get('date-parts',[['']])[0][0]if r.get('issued',{}).get('date-parts',[[]])[0]else'','',r.get('abstract',''))for r in z['message']['items']]
    a=[j['attributes']for j in z['data']]
    return z['meta']['total'],[(r['doi'],r['titles'][0]['title'],r.get('publicationYear',''),'',next((v['description']for v in r.get('descriptions',[])if v.get('descriptionType')=='Abstract'),''))for r in a]


def url(k):
    if k in E:return 'https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urlencode(dict(query=E[k],format='json',pageSize=250,resultType='core'))
    if k in C:return 'https://api.crossref.org/works?'+urlencode({'query.bibliographic':C[k],'rows':50,'select':'DOI,title,abstract,issued'})
    if k in T:return 'https://api.datacite.org/dois?'+urlencode({'query':T[k],'page[size]':250})
    return H[k]


def worker(k):
    f=D/(k+('.json'if k not in H else Path(H[k]).suffix or '.html'))
    for i in range(2):
        try:
            if not f.exists():
                r=requests.get(url(k),timeout=45);r.raise_for_status()
                extract(k,r.content)
                f.write_bytes(r.content)
            b=f.read_bytes()
            count,rows=extract(k,b)
            return dict(key=k,total=count,seen=len(rows),url=url(k),file=f.name,date=datetime.fromtimestamp(f.stat().st_mtime,timezone.utc).date(),
                        sha256=hashlib.sha256(b).hexdigest(),status='read'),rows
        except Exception as exc:err=str(exc)[:80]
    return dict(key=k,url=url(k),status=err),[]


def run():
    D.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3)as pool:
        refs=[];search=[]
        for meta,rows in pool.map(worker,E|C|T|H):
            k=meta['key'];print(k,meta.get('total',meta['status']),len(rows),flush=True)
            search.append(meta)
            for i,(doi,title,year,pmc,abstract)in enumerate(rows):
                refs.append(dict(key=k,rank=i+1,doi=doi.lower(),year=year,pmc=pmc,title=title,abstract=abstract))
    pd.DataFrame(refs).to_csv(D/'documents.csv',index=False)
    pd.DataFrame(search).to_csv(ROOT/'catalog/impact_queries.csv',index=False)


if __name__=='__main__':run()
