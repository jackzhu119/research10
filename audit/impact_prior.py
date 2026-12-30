"""Focused nearest-method search, using public article and dataset indices.
Record accessibility separately from technical relevance. This search cannot
establish priority and is not a systematic review.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from urllib.parse import urlencode
import json,hashlib,requests
import pandas as pd
from first_order import ROOT,BASE

D=BASE/'impact_search'/'targeted'
P='TITLE_ABS:(EEG OR electroencephalograph* OR "brain-computer interface")'
MI='TITLE_ABS:("motor imagery" OR "motor-imagery" OR MI-BCI)'
B='TITLE_ABS:("P300" OR "P3 speller" OR "P3-based" OR "ERP speller" OR "P300 speller")'
E={
 'EA1':P+' AND '+MI+' AND TITLE_ABS:("bias adaptation" OR "bias update" OR "bias correction" OR "bias shift" OR "adaptive bias" OR "classifier bias" OR "prediction bias" OR "classifier output")',
 'EA2':P+' AND '+MI+' AND TITLE_ABS:("decoding asymmetry" OR "performance asymmetry" OR "hand-specific" OR "class-specific" OR "class-wise" OR "class-dependent" OR "class imbalance" OR "directional bias")',
 'EA3':P+' AND '+MI+' AND TITLE_ABS:("resting" OR "pre-task") AND TITLE_ABS:("cross-session" OR "inter-session" OR "session-to-session" OR "transfer learning" OR "calibration" OR "alignment" OR "classifier bias")',
 'EB1':B+' AND '+P+' AND TITLE_ABS:("label proportions" OR "cross-validation" OR "data leakage" OR "information leakage" OR "data splitting" OR "split strategy" OR "temporal leakage" OR "target probability")',
 'EB2':P+' AND TITLE_ABS:("temporal leakage" OR "segment-based leakage" OR "data leakage" OR "data leakages" OR "leakage-free") AND TITLE_ABS:(window* OR overlap* OR epoch* OR "trial-wise" OR "cross-validation" OR "consecutive")',
 'EC1':P+' AND TITLE_ABS:("missing electrodes" OR "missing channel" OR "missing channels" OR "electrode loss" OR "sensor dropout" OR "channel reconstruction" OR "channel loss" OR "electrode failure" OR "electrode dropout")',
 'EC2':P+' AND TITLE_ABS:("covariance completion" OR "matrix completion" OR "missing sensors" OR "incomplete covariance" OR "channel imputation" OR "missing data" OR "sensor failure") AND TITLE_ABS:(Riemannian OR spatial OR BCI OR EEG)',
 'ED1':MI+' AND '+P+' AND TITLE_ABS:("repeated sessions" OR "across days" OR "multiple days" OR "multisession" OR "multi-session" OR "multiday" OR "longitudinal" OR "recording sessions" OR "cross-day") AND TITLE_ABS:("open" OR "dataset" OR "database")',
}
C={
 'XA1':'resting state motor imagery cross session BCI classifier bias pretask estimate drift laterality weak hand errors sign',
 'XA2':'Cross-Session Non-Stationarity in Motor-Imagery BCI Geometric Structure Decoder-Relevant Shift Past-Only Benchmark',
 'XB1':'EEG P300 speller flash sequence decoding target labels leakage cross validation stimulus groups',
 'XB2':'learning from label proportions ERP P300 brain computer interface overlapping trials known bags',
 'XB3':'leakage label proportions small aggregate counts label reconstruction prediction classification privacy',
 'XB4':'relational decomposition prime factorization independence partition categorical joint probability distribution marginal statistical independence',
 'XC1':'BCI Riemannian covariance classification missing EEG channels incomplete data missing electrodes',
 'XC2':'EEG motor imagery robust common spatial patterns electrode failure missing channels reconstruction',
 'XC3':'EEG decoding missing channels conditional expectation gaussian covariance matrix interpolation noise residual variance',
 'XC4':'missing features quadratic discriminant classification Gaussian conditional expectation second moment adaptive prediction',
}
LINKS={
 'za':'https://zenodo.org/api/records/25149256',
 'zb':'https://api.datacite.org/dois/10.12751/g-node.r1qcqe',
 'zc':'https://gin.g-node.org/doi/Stroke_Control_Rest_MI_EEG_Dataset/raw/master/README',
 'zd':'https://api.nemar.org/datasets/nm000166',
 'ze':'https://api.figshare.com/v2/articles/35493598/versions/1',
 'zf':'https://api.datacite.org/dois/10.82901/nemar.nm000569.v1.0.7',
 'zg':'https://api.datacite.org/dois/10.17632/vyczny2r4w.1',
 'zh':'https://api.crossref.org/works/10.1016/j.dsp.2023.103950',
 'zi':'https://api.crossref.org/works/10.1088/1741-2552/aace8c',
}


def lookup(k):
    if k in E:
        return 'https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urlencode(dict(query=E[k],format='json',pageSize=250,resultType='core'))
    if k in C:
        return 'https://api.crossref.org/works?'+urlencode({'query.bibliographic':C[k],'rows':60,'select':'DOI,title,abstract,issued'})
    return LINKS[k]


def fetch(k):
    path=D/(k+('.txt'if k=='zc'else'.json'))
    u=lookup(k)
    for _ in range(2):
        try:
            if not path.exists():
                z=requests.get(u,timeout=(20,55))
                z.raise_for_status()
                if k!='zc':z.json()
                path.write_bytes(z.content)
            b=path.read_bytes()
            rows=[]
            if k in E:
                z=json.loads(b)
                total=z['hitCount']
                for v in z['resultList']['result']:
                    rows.append([v.get(h,'')for h in ('doi','title','pubYear','pmcid','abstractText')])
            elif k in C:
                z=json.loads(b)['message']
                total=z['total-results']
                for v in z['items']:
                    year=v.get('issued',{}).get('date-parts',[[]])[0]
                    rows.append([v.get('DOI',''),str((v.get('title')or [''])[0]),year[0]if year else'','',v.get('abstract','')])
            else:total=1
            return dict(key=k,total=total,returned=len(rows)if k not in LINKS else 1,url=u,date=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).date(),
                       sha256=hashlib.sha256(b).hexdigest(),status='read'),rows
        except Exception as e:s=str(e)[:100]
    return dict(key=k,url=u,status=s),[]


def run():
    D.mkdir(exist_ok=True,parents=True)
    queries=[];records=[]
    with ThreadPoolExecutor(3)as q:
        for r,a in q.map(fetch,list(E|C|LINKS)):
            queries.append(r)
            for i,(doi,title,year,pmc,abstract)in enumerate(a):
                records.append(dict(key=r['key'],rank=i+1,doi=doi.lower(),title=title,year=year,pmc=pmc,abstract=abstract))
    pd.DataFrame(queries).to_csv(ROOT/'catalog/impact_targeted.csv',index=False)
    pd.DataFrame(records).to_csv(D/'documents.csv',index=False)
    print(len(queries),len(records),sum(r['status']=='read'for r in queries))


if __name__=='__main__':run()
