"""Bounded S621-623 mechanism check and source discovery, no account needed."""
from pathlib import Path
import requests
import json
import hashlib
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
from first_order import BASE,ROOT

LOC=BASE/'s622source'
SEARCH=[
    '(TITLE_ABS:"P300" OR TITLE_ABS:"P3") AND (TITLE_ABS:"speller" OR TITLE_ABS:"spelling BCI") AND (TITLE_ABS:"AUC" OR TITLE_ABS:"ROC" OR TITLE_ABS:"single-trial classification" OR TITLE_ABS:"character accuracy")',
    '(TITLE_ABS:"P300" OR TITLE_ABS:"event-related potential" OR TITLE_ABS:"ERP") AND TITLE_ABS:"speller" AND (TITLE_ABS:"incidence" OR TITLE_ABS:"equivalence" OR TITLE_ABS:"projection" OR TITLE_ABS:"representation" OR TITLE_ABS:"null space" OR TITLE_ABS:"template" OR TITLE_ABS:"codeword" OR TITLE_ABS:"codebook" OR TITLE_ABS:"coding theory")',
    '(TITLE_ABS:"P300 speller" OR TITLE_ABS:"P3 speller" OR TITLE_ABS:"P300-based speller") AND (TITLE_ABS:"datasets" OR TITLE_ABS:"database" OR TITLE_ABS:"data set" OR TITLE_ABS:"public" OR TITLE_ABS:"dataset")',
    '(TITLE_ABS:"P300" OR TITLE_ABS:"event-related potential" OR TITLE_ABS:"ERP") AND TITLE_ABS:"speller" AND (TITLE_ABS:"bound" OR TITLE_ABS:"ranking" OR TITLE_ABS:"error-correcting" OR TITLE_ABS:"confidence" OR TITLE_ABS:"prediction model" OR TITLE_ABS:"performance prediction")',
    '(TITLE_ABS:"brain-computer" OR TITLE_ABS:"BCI") AND TITLE_ABS:"motor imagery" AND (TITLE_ABS:"electrode dropout" OR TITLE_ABS:"missing channels" OR TITLE_ABS:"missing electrodes" OR TITLE_ABS:"channel loss" OR TITLE_ABS:"missing sensors" OR TITLE_ABS:"bipolar derivation")',
    '(TITLE_ABS:"brain-computer" OR TITLE_ABS:"BCI") AND TITLE_ABS:"motor imagery" AND (TITLE_ABS:"resting state" OR TITLE_ABS:"resting EEG") AND (TITLE_ABS:"calibration" OR TITLE_ABS:"predictor" OR TITLE_ABS:"prediction" OR TITLE_ABS:"transfer learning")']
EXTERNAL=['P300 speller','P300 spelling EEG','P300 BCI competition']
PUBLIC={'comp3.html':'https://www.bbci.de/competition/iii/',
        'comp2.html':'https://www.bbci.de/competition/ii/',
        'comp3.pdf':'https://www.bbci.de/competition/iii/desc_II.pdf',
        'comp3ans.txt':'https://www.bbci.de/competition/iii/true_labels/true_labels_II.txt'}


def retrieve(job):
    f,u=job
    LOC.mkdir(exist_ok=True)
    path=LOC/f
    if not path.exists():
        try:
            r=requests.get(u,timeout=(12,42))
            if r.status_code!=200:return f,r.status_code
            if len(r.content)>18000000:return f,'large'
            if f.endswith('.json'):r.json()
            path.write_bytes(r.content)
        except Exception as e:return f,type(e).__name__
    return f,path.stat().st_size


def run():
    LOC.mkdir(exist_ok=True)
    jobs={f'pm{i}.json':'https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+
         urlencode(dict(query=q,format='json',pageSize=500,resultType='core'))for i,q in enumerate(SEARCH)}
    for i,x in enumerate(EXTERNAL):
        jobs[f'dc{i}.json']='https://api.datacite.org/dois?'+urlencode({'query':'titles.title:("'+x+'") AND types.resourceTypeGeneral:Dataset','page[size]':100})
        jobs[f'z{i}.json']='https://zenodo.org/api/records?'+urlencode({'q':'metadata.title:"'+x+'" AND resource_type.type:dataset','size':50})
    jobs.update(PUBLIC)
    (LOC/'queries.json').write_text(json.dumps(jobs,indent=2))
    with ThreadPoolExecutor(5)as pool:
        for f,z in pool.map(retrieve,jobs.items()):print(f,z,flush=True)
    for f in sorted(LOC.glob('*.json')):
        if f.name=='queries.json':continue
        d=json.loads(f.read_text())
        if f.name.startswith('pm'):print(f.name,d['hitCount'],len(d['resultList']['result']))
        if f.name.startswith('dc'):print(f.name,len(d['data']))
        if f.name.startswith('z'):print(f.name,d['hits']['total'])


if __name__=='__main__':run()
