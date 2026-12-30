"""Focused near-neighbour search for two-site transfer and cost of calibration.
See impact_prior for response integrity and cache policy."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import impact_prior as u
from first_order import BASE,ROOT
P=u.P+' AND '+u.B+' AND '
S='TITLE_ABS:("channel selection" OR "electrode selection" OR "few-channel" OR "channel reduction" OR "single channel" OR "single-channel" OR "low-channel")'
E={
 'R1':u.P+' AND TITLE_ABS:("channel selection" OR "electrode selection" OR "sensor selection") AND TITLE_ABS:("channel loss" OR "electrode loss" OR failure OR failures OR failover OR "channel dropout" OR "bad channels" OR backup OR "channel drop" OR "bad electrodes")',
 'R2':u.P+' AND TITLE_ABS:("electrode failure" OR "channel failure" OR "loss of electrodes" OR "missing channels" OR "faulty electrodes") AND TITLE_ABS:("BCI" OR "brain-computer" OR classification)',
 'R3':P+'TITLE_ABS:("sequence" OR "stimulus order" OR "flash order" OR "copy spelling") AND TITLE_ABS:("confound" OR "bias" OR "leakage" OR "evaluation" OR "calibration")',
 'R4':u.P+' AND TITLE_ABS:("stimulus order" OR "stimulus sequence" OR "stimulus presentation") AND TITLE_ABS:(confound* OR leakage OR "overestimation" OR "spurious" OR "block design")',
}
C={
 'N1':'robust electrode selection P300 BCI faulty channels channel loss dropout',
 'N2':'robust sensor selection under sensor failure worst case sensor failure maximum minimum redundancy',
 'N3':'resilient sensor selection under sensor failures maximization target tracking',
 'N4':'speller BCI confound stimulus order P300 copy-spelling benchmark data leakage',
 'N5':'electrode failure EEG evoked potentials P300 robust channels signal reconstruction',
}
def main():
    u.D=BASE/'impact_search'/'resilient'
    u.D.mkdir(exist_ok=True,parents=True)
    u.E=E;u.C=C;u.LINKS={}
    summary=[];docs=[]
    with ThreadPoolExecutor(3)as pool:
        for meta,rows in pool.map(u.fetch,list(E|C)):
            summary.append(dict(**meta,query=(E|C)[meta['key']]))
            for j,(doi,title,year,pmc,abstract)in enumerate(rows):
                docs.append(dict(key=meta['key'],rank=j+1,doi=doi.lower(),year=year,pmc=pmc,title=title,abstract=abstract))
    pd.DataFrame(summary).to_csv(ROOT/'catalog/impact_resilient.csv',index=False)
    pd.DataFrame(docs).to_csv(u.D/'documents.csv',index=False)
    print(len(docs),[r['key']for r in summary if r['status']!='read'])


if __name__=='__main__':main()
