"""Focused near-neighbour search for two-site transfer and cost of calibration.
See impact_prior for response integrity and cache policy."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import impact_prior as u
from first_order import BASE,ROOT
P=u.P+' AND '+u.B+' AND '
S='TITLE_ABS:("channel selection" OR "electrode selection" OR "few-channel" OR "channel reduction" OR "single channel" OR "single-channel" OR "low-channel")'
E={
 'X1':u.P+' AND TITLE_ABS:("Procrustes" OR "orthogonal alignment" OR "rotation matrix") AND TITLE_ABS:(transfer OR calibration OR cross-subject OR cross-session)',
 'X2':P+'TITLE_ABS:("temporal alignment" OR "latency correction" OR "domain alignment" OR "spatial alignment" OR "aligning" OR "cross-device" OR "cross-hardware")',
 'X3':P+'TITLE_ABS:("virtual reality" OR "screen" OR "VR headset") AND TITLE_ABS:("latency" OR "transfer learning" OR "calibration" OR "delay")',
 'X4':P+'TITLE_ABS:("classifier transfer" OR "adaptive classifier" OR "cross-subject" OR "subject independent" OR "subject-independent") AND TITLE_ABS:(linear OR "linear discriminant" OR LDA OR template OR "weighted average")',
}
C={
 'Q1':'linear discriminant EEG P300 ensemble of classifiers calibration free speller',
 'Q2':'Cattan P300 virtual reality screen EEG amplifier latency delay',
 'Q3':'orthogonal procrustes transfer classifier coefficients ERP alignment EEG',
}
def main():
    u.D=BASE/'impact_search'/'transfer'
    u.D.mkdir(exist_ok=True,parents=True)
    u.E=E;u.C=C;u.LINKS={}
    summary=[];docs=[]
    with ThreadPoolExecutor(3)as pool:
        for meta,rows in pool.map(u.fetch,list(E|C)):
            summary.append(dict(**meta,query=(E|C)[meta['key']]))
            for j,(doi,title,year,pmc,abstract)in enumerate(rows):
                docs.append(dict(key=meta['key'],rank=j+1,doi=doi.lower(),year=year,pmc=pmc,title=title,abstract=abstract))
    pd.DataFrame(summary).to_csv(ROOT/'catalog/impact_transfer.csv',index=False)
    pd.DataFrame(docs).to_csv(u.D/'documents.csv',index=False)
    print(len(docs),[r['key']for r in summary if r['status']!='read'])


if __name__=='__main__':main()
