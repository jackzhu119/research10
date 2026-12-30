"""Additional title/subject-specific probes keyed to direct predecessors."""
import impact_closest as s
from pathlib import Path

s.E={
'U1':'TITLE_ABS:("predictor" OR "predictors" OR "predict") AND TITLE_ABS:("SMR-based BCI" OR "motor imagery BCI" OR "motor imagery-based BCI")',
'U2':'(TITLE_ABS:"sensorimotor rhythm" OR TITLE_ABS:"motor imagery") AND (TITLE_ABS:"pretrial" OR TITLE_ABS:"pre-trial" OR TITLE_ABS:"prestimulus") AND (TITLE_ABS:"performance" OR TITLE_ABS:"predict")',
'U3':'TITLE_ABS:("EEG" OR "BCI") AND TITLE_ABS:("label leakage" OR "data leakage" OR "temporal leakage") AND TITLE_ABS:("ERP" OR "P300" OR "event-related potential" OR "temporal correlation" OR "stimuli")',
'U4':'TITLE_ABS:"pattern submodels" OR TITLE_ABS:"pattern submodel" OR (TITLE_ABS:"missing predictors" AND TITLE_ABS:"submodels")',
'U5':'(TITLE_ABS:"motor imagery" OR TITLE_ABS:"brain-computer interface") AND (TITLE_ABS:"bad channels" OR TITLE_ABS:"channel failure" OR TITLE_ABS:"missing electrodes" OR TITLE_ABS:"faulty electrodes")',
'U6':'(TITLE_ABS:"brain computer interface" OR TITLE_ABS:"brain-computer interface") AND (TITLE_ABS:"trial-to-trial" OR TITLE_ABS:"trial-by-trial" OR TITLE_ABS:"trial-wise") AND (TITLE_ABS:"predict" OR TITLE_ABS:"prediction" OR TITLE_ABS:"forecast")',
'U7':'(TITLE_ABS:"MOABB" OR TITLE_ABS:"P300 speller") AND (TITLE_ABS:"validation" OR TITLE_ABS:"leakage" OR TITLE_ABS:"evaluation" OR TITLE_ABS:"benchmark")',
}
s.C={}
if __name__=='__main__':
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    u=s.u
    u.D=s.BASE/'impact_search'/'direct'
    u.D.mkdir(exist_ok=True,parents=True)
    u.E=s.E;u.C={};u.LINKS={}
    with ThreadPoolExecutor(3)as ex:
        summary=[];docs=[]
        for k,(meta,rows)in zip(u.E,ex.map(u.fetch,u.E)):
            summary.append(dict(**meta,query=u.E[k]))
            for j,(doi,title,year,pmc,abstract)in enumerate(rows):
                docs.append(dict(key=k,rank=j+1,doi=doi.lower(),year=year,pmc=pmc,title=title,abstract=abstract))
    pd.DataFrame(summary).to_csv(s.ROOT/'catalog/impact_direct.csv',index=False)
    d=pd.DataFrame(docs);d.to_csv(u.D/'documents.csv',index=False)
    print(pd.DataFrame(summary)[['key','total','returned','status']].to_string(index=False))
