"""Relevant method descriptions and primary comparison data. Public metadata."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from first_order import BASE,ROOT
import hashlib,pandas as pd
import impact_prior as u
E={'D1':'AUTH:"Chandravadia" AND (TITLE_ABS:P300 OR TITLE_ABS:"flashing paradigms")',
   'D2':'AUTH:"Celik" AND (TITLE_ABS:BciPy OR (TITLE_ABS:"eye" AND TITLE_ABS:BCI) OR TITLE_ABS:"fusion" AND TITLE_ABS:EEG)',
   'D3':'TITLE_ABS:("P300 speller" OR "spelling BCI") AND TITLE_ABS:("error detection" OR "error correction" OR "confidence" OR "rejection" OR "speller performance estimation" OR "error-related potential")',
   'D4':'TITLE_ABS:("P300 speller" OR "P300-based BCI") AND TITLE_ABS:("eye gaze" OR "eye tracker" OR "eye tracking" OR "fixation" OR "covert attention")',
   'D5':'TITLE_ABS:("bigP3BCI" OR ("Mainsah" AND "P300") OR ("dynamic stopping" AND "P300"))',
   'D6':'TITLE_ABS:("P300" OR "brain-computer interface") AND TITLE_ABS:("detecting errors" OR "error prediction" OR "acceptance" OR "reject option" OR "error detection") AND TITLE_ABS:("confidence" OR "output" OR "selection")',
   'D7':'TITLE_ABS:("stimulus layout" OR "checkerboard" OR "combinatorial") AND TITLE_ABS:("P300" OR "speller")',
   'D8':'TITLE_ABS:("data leakage" OR "data splitting") AND TITLE_ABS:("epochs" OR "overlap" OR "overlapping" OR "temporal") AND TITLE_ABS:("EEG" OR "brain computer")'}
C={'D9':'Celik sensor fusion BCI typing letter gaze Tobii BciPy Matrix P300 multi-modal',
   'D10':'Chandravadia Comparing P300 flashing paradigms in online typing with language models',
   'D11':'predicting EEG speller selection failure by comparing confidence classifier output reject errors no feedback ERP',
   'D12':'performance prediction P300 speller AUC single trial to character metrics Thomas Speier classifier'}
LINKS={'D13':'https://api.crossref.org/works/10.3217/978-3-99161-050-2-196',
       'D14':'https://api.datacite.org/dois/10.3217/978-3-99161-050-2-196',
       'D15':'https://api.crossref.org/works/10.1101/2022.06.24.22276882'}


def main():
    u.D=BASE/'s750papers'
    u.D.mkdir(exist_ok=True)
    u.E=E;u.C=C;u.LINKS=LINKS
    queries=[];docs=[]
    with ThreadPoolExecutor(4)as pool:
        for meta,rows in pool.map(u.fetch,list(E|C|LINKS)):
            queries.append(dict(**meta,query=(E|C|LINKS)[meta['key']]))
            for j,(doi,title,year,pmc,abstract)in enumerate(rows):
                docs.append(dict(query=meta['key'],rank=j+1,doi=doi.lower(),year=year,
                                 pmc=pmc,title=title,abstract=abstract))
    d=pd.DataFrame(docs)
    pd.DataFrame(queries).to_csv(u.D/'requests.csv',index=False)
    d.to_csv(u.D/'records.csv',index=False)
    for r in d[d['query'].isin(['D1','D2'])].itertuples():print(r.Index,r.doi,r.pmc,str(r.title)[:105])
    print(len(d),[v['key']for v in queries if v['status']!='read'])


if __name__=='__main__':main()
