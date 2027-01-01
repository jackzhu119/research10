"""S770 follow-up. Named mechanisms and practical comparators for S774-80."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from first_order import BASE,ROOT
import impact_prior as u
from continuation_context import search
import continuation_context as v

P='TITLE_ABS:("speller" OR "copy spelling" OR "copy-spelling" OR "ERP spelling" OR "P300 spelling")'
S='TITLE_ABS:("SSVEP" OR "c-VEP" OR "brain computer interface" OR "brain-computer interface" OR EEG)'
E={
 'P01':P+' AND TITLE_ABS:("language model" OR "word prediction" OR "n-gram" OR trigram OR "hidden Markov" OR "prior probability")',
 'P02':P+' AND TITLE_ABS:("memorization" OR "stimulus order" OR "trial order" OR "word order" OR "letter order" OR "leakage" OR "test set" OR "training text" OR "test text")',
 'P03':S+' AND TITLE_ABS:("temporal confound" OR "confounding effect" OR "spurious" OR "leakage" OR "inflated") AND TITLE_ABS:("stimulus" OR "sequence" OR "temporal correlation" OR "trial" OR "decoding accuracy")',
 'P04':S+' AND TITLE_ABS:("previous trials" OR "trial history" OR "sequence regularity" OR "sequential bias" OR "predictable sequences") AND TITLE_ABS:(BCI OR "speller" OR "decoding" OR "predictability")',
 'P05':'TITLE_ABS:("language model" OR "language prior" OR "context" OR "n-gram") AND TITLE_ABS:("speech neuroprosthesis" OR "brain-to-text" OR "speech BCI" OR "speech brain-computer")',
 'P06':'TITLE_ABS:("brain-to-text" OR "EEG-to-text" OR "brain to text" OR "speech neuroprosthesis") AND TITLE_ABS:("leakage" OR "memorization" OR "shuffl*" OR "generalization" OR "overlap" OR "language only" OR "unseen" OR "noise")',
 'P07':'TITLE_ABS:("c-VEP" OR "SSVEP" OR "code-modulated visual") AND TITLE_ABS:("trial order" OR "class order" OR "trial sequence" OR "data leakage" OR "temporal leakage" OR "bias" OR "confound")',
 'P08':'TITLE_ABS:("sequence" OR "covariate") AND TITLE_ABS:("temporal leakage" OR "confound regression" OR "confound-isolating" OR "shortcut learning" OR "feature reliance") AND TITLE_ABS:("cross validation" OR "cross-validation" OR "classification" OR "brain")',
 'P09':'TITLE_ABS:("brain-computer interface" OR "BCI") AND TITLE_ABS:("classifier bias" OR "classification bias" OR "inter-session bias" OR "bias correction" OR "feedback bias") AND TITLE_ABS:("resting" OR "motor imagery" OR "calibration")',
 'P10':S+' AND TITLE_ABS:("channel failure" OR "electrode disconnection" OR "electrode failure" OR "sensor dropout" OR "missing channels") AND TITLE_ABS:("decoding" OR "brain computer" OR BCI OR "calibration" OR "classification")'
}
C={'PC1':'P300 BCI speller language model same text training overlap test sentence memorization target prediction letter history',
   'PC2':'EEG BCI classification order confound trial order fixed stimulus sequence predictable labels bias leakage benchmark spelling',
   'PC3':'neural decoding test sentences unseen repeated overlap EEG to text test leakage noise language model control',
   'PC4':'permutation model reliance distribution shift refit retraining feature importance removal and retrain LOCO',
   'PC5':'cross participant EEG speller BCI previous stimuli prior context classification template matching language model word prediction'}
T={'PS1':'EEG online P300 language model speller','PS2':'P300 speller error correction online copy spelling',
   'PS3':'visual speller code modulated visual evoked potentials sequence BCI calibration'}
D=BASE/'s770context'


def main():
    D.mkdir(exist_ok=True)
    u.D=v.D=D;u.E=v.E=E;u.C=v.C=C;u.LINKS={};v.DAT=T
    rows=[];docs=[]
    with ThreadPoolExecutor(3)as pool:
        for x,y in pool.map(search,E|C|T):
            rows.append(x)
            for i,(doi,title,year,pmc,z)in enumerate(y):
                docs.append(dict(key=x['key'],rank=i+1,doi=(doi or '').lower(),title=title,
                    year=year,pmc=pmc,abstract=z))
    pd.DataFrame(rows).to_csv(ROOT/'catalog/context_queries.csv',index=False)
    pd.DataFrame(docs).to_csv(D/'records.csv',index=False)
    print(pd.DataFrame(rows)[['key','total','returned','status']].to_string(index=False))


if __name__=='__main__':main()
