"""Focused near-neighbour search for two-site transfer and cost of calibration.
See impact_prior for response integrity and cache policy."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import impact_prior as u
from first_order import BASE,ROOT
P=u.P+' AND '+u.B+' AND '
S='TITLE_ABS:("channel selection" OR "electrode selection" OR "few-channel" OR "channel reduction" OR "single channel" OR "single-channel" OR "low-channel")'
E={
 'C1':P+S,
 'C2':P+'TITLE_ABS:("bipolar" OR "differential electrode" OR "bipolar derivation" OR "electrode pair" OR "two electrodes" OR "two channels")',
 'C3':P+'TITLE_ABS:("cross-session" OR "session-to-session" OR "intersession" OR "between sessions" OR "inter-session" OR "transfer learning") AND TITLE_ABS:(calibration OR channel* OR electrode*)',
 'C4':u.P+' AND '+S+' AND TITLE_ABS:("cross-session" OR "between sessions" OR "inter-session" OR "intersession" OR "across sessions" OR "session-to-session") AND TITLE_ABS:("BCI" OR "brain-computer" OR "brain computer")',
 'C5':u.P+' AND TITLE_ABS:(quantization OR quantisation OR "precision scaling" OR "mixed precision") AND TITLE_ABS:(Riemannian OR covariance OR "progressive" OR "brain-computer")',
 'C6':P+'TITLE_ABS:("optimal montage" OR "individual montage" OR "subject-specific montage" OR "sparse montage" OR "channel subset" OR "electrode subset" OR "individual channels" OR "reduced electrodes")',
}
C={
 'P1':'subject specific channel selection P300 Speller EEG across sessions electrode selection',
 'P2':'single bipolar channel P300 brain computer interface optimal electrode pair',
 'P3':'inter-session stability channel selection P300 BCI electrodes subset selection',
 'P4':'progressive precision refinement inference bandwidth edge model transmission quantization',
 'P5':'EEG covariance riemannian classifier low precision embedded motor imagery',
 'P6':'P300 Speller EEG channel selection calibration time transfer previous day electrode selection',
}
def main():
    u.D=BASE/'impact_search'/'practical'
    u.D.mkdir(exist_ok=True,parents=True)
    u.E=E;u.C=C;u.LINKS={}
    summary=[];docs=[]
    with ThreadPoolExecutor(3)as pool:
        for meta,rows in pool.map(u.fetch,list(E|C)):
            summary.append(dict(**meta,query=(E|C)[meta['key']]))
            for j,(doi,title,year,pmc,abstract)in enumerate(rows):
                docs.append(dict(key=meta['key'],rank=j+1,doi=doi.lower(),year=year,pmc=pmc,title=title,abstract=abstract))
    pd.DataFrame(summary).to_csv(ROOT/'catalog/impact_practical.csv',index=False)
    pd.DataFrame(docs).to_csv(u.D/'documents.csv',index=False)
    print(len(docs),[r['key']for r in summary if r['status']!='read'])


if __name__=='__main__':main()
