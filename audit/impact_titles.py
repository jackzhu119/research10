"""Small follow-up of specifically named nearest methods using Crossref titles."""
from urllib.parse import urlencode
import pandas as pd
import impact_prior as u
from first_order import BASE,ROOT

Q={
    'T1':'QEBVerif Quantization Error Bound Verification of Quantized Neural Networks',
    'T2':'Neural Network Quantization Equivalence Verification',
    'T3':'Riemannian covariance matrix EEG embedded motor imagery',
    'T4':'Riemannian Geometry on Microcontrollers',
    'T5':'Detecting the impact of subject characteristics on machine learning-based diagnostic applications',
    'T6':'A survey on the multiple knapsack problem',
    'T7':'Optimal multi-way number partitioning',
    'T8':'stratified group cross validation',
    'T9':'Evaluation of EEG classification performance using cross-validation',
    'T10':'Leakage in P300 based brain computer interfaces cross-validation',
    'T11':'Classification with missing features',
    'T12':'Progressive precision quantization inference classification early exit'
}

def lookup(k):
    return 'https://api.crossref.org/works?'+urlencode({'query.title':Q[k],'rows':9,'select':'DOI,title,abstract,issued'})

def main():
    u.D=BASE/'impact_search'/'titles'
    u.D.mkdir(exist_ok=True,parents=True)
    u.E={};u.C=Q;u.LINKS={};u.lookup=lookup
    summary=[];docs=[]
    for k in Q:
        meta,rows=u.fetch(k)
        summary.append(dict(**meta,query=Q[k]))
        for j,(doi,title,year,pmc,abstract)in enumerate(rows):
            docs.append(dict(key=k,rank=j+1,doi=doi.lower(),year=year,pmc=pmc,title=title,abstract=abstract))
    pd.DataFrame(summary).to_csv(ROOT/'catalog/impact_titles.csv',index=False)
    pd.DataFrame(docs).to_csv(u.D/'documents.csv',index=False)
    print(len(docs),[r['key']for r in summary if r['status']!='read'])

if __name__=='__main__':main()
