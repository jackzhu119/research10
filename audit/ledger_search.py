"""Nearest precedents for interpreting the S673/674 ledger controls."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from first_order import BASE,ROOT
import impact_prior as u

E={
'L1':'TITLE_ABS:("covariate-adjusted ROC" OR "covariate adjusted ROC" OR "covariate-adjusted AUC" OR "conditional ROC curve") AND TITLE_ABS:(stratif* OR adjust* OR match* OR control*)',
'L2':'TITLE_ABS:("cross-validation" OR "cross validation") AND TITLE_ABS:("cross-validation bias" OR "stratification bias" OR "label leakage" OR "leave-pair-out" OR "class ratio") AND TITLE_ABS:(AUC OR ROC OR ranking OR discrimination)',
'L3':'TITLE_ABS:("AUC" OR "ROC") AND TITLE_ABS:("stratified AUC" OR "stratum-adjusted" OR "within-stratum" OR "within-strata" OR "stratified concordance" OR "matched-pair ROC")',
'L4':'TITLE_ABS:(P300 OR EEG OR "brain-computer interface") AND TITLE_ABS:("label proportions" OR "aggregate labels" OR "class proportions" OR "trial proportions" OR "proportion learning" OR "target prevalence" OR "label quota")',
'L5':'TITLE_ABS:("inverse probability weighted" OR "Horvitz-Thompson" OR "inverse sampling probability") AND TITLE_ABS:("area under the ROC" OR "area under the curve" OR "weighted AUC") AND TITLE_ABS:(sampling OR pairs OR bias)',
}
C={
'L6':'covariate adjusted ROC matched case controls Pepe covariate specific AUC matching',
'L7':'AUC bias stratification stratified cross validation leave pair out class proportion Quota labels leakage',
'L8':'EEG P300 speller AUC inflation leakage class ratio target quota stimulus train cross validation contamination',
'L9':'reconstruct classification performance unknown monotone calibration within strata AUC confounding target frequency',
'L10':'model independent re evaluation test data leakage bias correction performance metrics without retraining leakage contamination predictions',
}


def main():
    u.D=BASE/'impact_search'/'ledger'
    u.D.mkdir(exist_ok=True,parents=True)
    u.E=E;u.C=C;u.LINKS={}
    with ThreadPoolExecutor(3)as ex:
        summary=[];docs=[]
        for k,(meta,rows)in zip(E|C,ex.map(u.fetch,E|C)):
            summary.append(dict(**meta,query=(E|C)[k]))
            for j,(doi,title,year,pmc,abstract)in enumerate(rows):
                docs.append(dict(key=k,rank=j+1,doi=doi.lower(),year=year,pmc=pmc,title=title,abstract=abstract))
    pd.DataFrame(summary).to_csv(ROOT/'catalog/impact_ledger.csv',index=False)
    t=pd.DataFrame(docs)
    t.to_csv(u.D/'documents.csv',index=False)
    print(len(t),len(t.drop_duplicates('title')),sum(r['status']=='read'for r in summary))


if __name__=='__main__':main()
