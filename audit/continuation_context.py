"""S770. Focused prior-method and dataset inventory. No individual records."""
import json,hashlib
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,requests
from first_order import BASE,ROOT
import impact_prior as u
E={
 'T01':'TITLE_ABS:("dynamic stopping" OR "adaptive stopping" OR "early stopping" OR "early termination") AND TITLE_ABS:("P300" OR "ERP speller" OR "brain-computer interface")',
 'T02':'TITLE_ABS:("speller" OR "P300" OR "brain computer interface") AND TITLE_ABS:("informative censoring" OR "selection bias" OR "data leakage" OR "survivorship" OR "right censoring" OR "leakage" OR "censoring")',
 'T03':'TITLE_ABS:("dynamic stopping" OR "dynamic data collection" OR "dynamic stimulus selection" OR "adaptive stimulus selection") AND TITLE_ABS:("online" OR "dataset" OR "offline") AND TITLE_ABS:("speller" OR "EEG" OR "P300")',
 'T04':'TITLE_ABS:("P300 speller" OR "ERP speller" OR "spelling BCI" OR "P300-based") AND TITLE_ABS:("predict" OR "AUC" OR "channel coding" OR "codebook" OR "adaptive" OR "performance prediction")',
 'T05':'TITLE_ABS:("brain-computer interface" OR "EEG") AND TITLE_ABS:("stimulus order" OR "temporal leakage" OR "label leakage" OR "spurious decoding" OR "data leakage")',
 'T06':'TITLE_ABS:("P300" OR "BCI") AND TITLE_ABS:("dynamic stopping" OR "dynamic data collection" OR "stopping time" OR "variable length") AND TITLE_ABS:("accuracy" OR "bias" OR "censoring")',
 'T07':'TITLE_ABS:("difference estimator" OR "prediction-powered inference" OR "model-assisted" OR "two-phase sampling" OR "generalized difference estimator") AND TITLE_ABS:("prediction" OR "predictions" OR "control variate" OR "audit sampling")',
 'T08':'TITLE_ABS:("double sampling" OR "double-sampling" OR "two-phase sampling") AND TITLE_ABS:("loss to follow-up" OR "informative" OR "missing outcomes" OR "dependent censoring" OR "censoring")',
 'T09':'TITLE_ABS:("spelling" OR "speller") AND TITLE_ABS:("P300" OR "EEG") AND TITLE_ABS:("dataset" OR "benchmark" OR "open access" OR "data set")',
 'T10':'TITLE_ABS:("early exit" OR "adaptive computation" OR "early classification of time series") AND TITLE_ABS:("selection bias" OR "selective prediction" OR "calibration" OR "censoring")'
}
C={'TC1':'P300 speller stimulus layout fixed exposure prediction character reading AUC Bayes adaptive stimulus design',
   'TC2':'P300 speller dynamic stopping stopping accuracy stopping time bias target leakage data censoring selection',
   'TC3':'generalized difference estimator model assisted sampling two phase active evaluation prediction powered inference audit Neyman allocation',
   'TC4':'P300 bci codebooks error correcting codes row column prediction Hamming stimulation pattern codeword matrix'}
DAT={'TS1':'"P300" AND "dynamic stopping"','TS2':'"P300" AND "speller"','TS3':'"brain computer interface" AND "dynamic stopping"','TS4':'"adaptive" AND "ERP" AND "speller"'}
D=BASE/'s770lit'


def search(k):
    if k in DAT:
        query=DAT[k]
        addr='https://api.datacite.org/dois?'+urlencode({'query':query,'resource-type-id':'dataset','page[size]':100})
        f=D/(k+'.json')
        if not f.exists():
            try:
                a=requests.get(addr,timeout=60);a.raise_for_status();a.json();f.write_bytes(a.content)
            except Exception as exc:return dict(key=k,url=addr,status=type(exc).__name__,query=query),[]
        q=json.loads(f.read_bytes());docs=[]
        for d in q['data']:
            z=d['attributes']
            t=' '.join(s['title']for s in z.get('titles',[]));summary=' '.join(s['description'] for s in z.get('descriptions',[]))
            docs.append([z['doi'],t,z.get('publicationYear',''),'',summary])
        return dict(key=k,url=addr,status='read',total=q['meta']['total'],returned=len(docs),query=query,
                    sha256=hashlib.sha256(f.read_bytes()).hexdigest()),docs
    meta,docs=u.fetch(k)
    return dict(meta,query=(E|C)[k]),docs


def main():
    D.mkdir(exist_ok=True);u.D=D;u.E=E;u.C=C;u.LINKS={}
    rows=[];docs=[]
    with ThreadPoolExecutor(3)as pool:
        for x,y in pool.map(search,E|C|DAT):
            rows.append(x)
            for r,(doi,title,year,pmc,abstract)in enumerate(y):
                docs.append(dict(key=x['key'],rank=r+1,doi=(doi or '').lower(),title=title,
                     year=year,pmc=pmc,abstract=abstract))
    pd.DataFrame(rows).to_csv(ROOT/'catalog/stop_queries.csv',index=False)
    pd.DataFrame(docs).to_csv(D/'records.csv',index=False)
    print(pd.DataFrame(rows)[['key','total','returned','status']].to_string(index=False))


if __name__=='__main__':main()
