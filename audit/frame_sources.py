"""Focused comparator scan for S739/S740. No claim of a systematic review."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from first_order import BASE,ROOT
import impact_prior as u

E={
 'R1':'TITLE_ABS:("P300" OR "P3 speller" OR "ERP speller") AND TITLE_ABS:("electrode selection" OR "channel selection" OR "channel subset" OR "reduced channel" OR "sparse montage") AND TITLE_ABS:("subject" OR "individual" OR "user" OR "inter-session" OR "cross-session" OR "session")',
 'R2':'TITLE_ABS:("bipolar" OR "single channel" OR "single-channel" OR "two-electrode" OR "two-channel" OR "few electrodes") AND TITLE_ABS:("P300 speller" OR "P300 BCI" OR "P300-based" OR "ERP speller" OR "P3 speller")',
 'R3':'TITLE_ABS:(EEG OR electroencephalography OR "brain-computer interface") AND TITLE_ABS:("subject-specific" OR "user-specific" OR "individualized" OR "personalized") AND TITLE_ABS:("montage selection" OR "electrode placement" OR "channel selection") AND TITLE_ABS:("common" OR "universal" OR "transfer" OR "population" OR "across subjects")',
 'R4':'TITLE_ABS:("motor imagery" OR "sensorimotor rhythms" OR "noninvasive BCI") AND TITLE_ABS:("resting-state" OR "resting state" OR "pre-task" OR "baseline EEG") AND TITLE_ABS:("performance prediction" OR "across days" OR "cross-session" OR "inter-session" OR "performance variation" OR "intra-individual" OR "BCI performance")',
 'R5':'TITLE_ABS:("P300" OR "BCI" OR "EEG") AND TITLE_ABS:("electrode selection" OR "channel selection" OR "channel reduction" OR "bipolar channel") AND TITLE_ABS:("cross dataset" OR "cross-dataset" OR "across datasets" OR "inter-dataset" OR "cap design" OR "transferability")',
 'R6':'TITLE_ABS:("EEG" OR "ERP" OR "brain-computer interface") AND TITLE_ABS:("stimulus design" OR "stimulus sequence" OR "trial order" OR "temporal leakage") AND TITLE_ABS:("bias" OR "spurious" OR "overestimate" OR "confounds" OR "confounding" OR "decoding bias" OR "inflated accuracy")'
}
C={
 'R7':'P300 speller practical electrode selection subject specific versus common optimal channels different sessions personalized generic pair',
 'R8':'portable EEG BCI one bipolar derivation single channel P300 electrode placement wearable selection multiple users montage',
 'R9':'EEG motor imagery BCI predicting asymmetric classification performance intersession variability resting state changes day',
 'R10':'EEG ERP stimulus presentation sequence shortcut bias leakage speller order classification validation subject'
}


def main():
    u.D=BASE/'s741prior'
    u.D.mkdir(parents=True,exist_ok=True)
    u.E=E;u.C=C;u.LINKS={}
    queries=[];docs=[]
    with ThreadPoolExecutor(3)as pool:
        for meta,rows in pool.map(u.fetch,list(E|C)):
            queries.append(dict(**meta,query=(E|C)[meta['key']]))
            for j,(doi,title,year,pmc,abstract)in enumerate(rows):
                docs.append(dict(query=meta['key'],rank=j+1,doi=doi.lower(),year=year,
                                 pmc=pmc,title=title,abstract=abstract))
    d=pd.DataFrame(docs)
    pd.DataFrame(queries).to_csv(ROOT/'catalog/frame_queries.csv',index=False)
    d.to_csv(u.D/'records.csv',index=False)
    print(d.groupby('query').size())
    print(len(d),d[d.doi!=''].doi.nunique(),[v['key']for v in queries if v['status']!='read'])


if __name__=='__main__':main()
