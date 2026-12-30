"""Targeted supplement on repeated entities, group-based evaluation and rounding.
Indexed title/abstract discovery with bounded query returns. No priority claim.
"""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from first_order import BASE,ROOT
import impact_prior as u

E={
'V1':'TITLE_ABS:("group leakage" OR "identity confounding" OR "subject leakage" OR "identity leakage" OR "cluster leakage" OR "sample leakage") AND TITLE_ABS:(validation OR AUC OR classifier*)',
'V2':'TITLE_ABS:("data leakage" OR "optimistic bias") AND TITLE_ABS:("record-wise" OR "record level" OR "subject-wise" OR "repeated measurements" OR "repeated measures" OR "same individual" OR "same subject" OR "same patient") AND TITLE_ABS:(EEG OR brain OR subject OR participant OR wearable)',
'V3':'TITLE_ABS:(quantiz* OR quantis*) AND TITLE_ABS:("robustness verification" OR "error bound" OR "equivalence verification" OR "rounding error") AND TITLE_ABS:(decoder OR classification OR classifier OR "neural network")',
'V4':'TITLE_ABS:(EEG OR BCI) AND TITLE_ABS:(quantization OR quantisation OR "low precision" OR "fixed point") AND TITLE_ABS:("tangent space" OR Riemannian OR CSP OR "common spatial pattern")'
}
C={
'V5':'identity confounding repeated measures cross validation AUC record-wise bias perfect predictor repeated individuals leakage grouped split',
'V6':'label leakage entity repetition same identity AUC train test subjects repeated records analytical probability',
'V7':'quantization error bounds floating point machine learning classifier robustness error certification equivalence verification low precision',
'V8':'EEG BCI fixed point quantization error bounds common spatial pattern classifiers Riemannian tangent space embedded motor imagery',
'V9':'matrix analysis differential matrix logarithm exponential metric increasing Riemannian Frobenius positive definite exponential inequality Bhatia',
'V10':'certifying rounded model classifier label robustness perturbation rounding coefficients decision error bounds edge quantization float16',
'V11':'P300 speller BCI cross validation grouped single trial events leave one character out train test epochs evaluation leakage',
'V12':'machine learning leakage training test duplicates entity overlap optimistic bias theory analytical AUC validation duplicate records'
}


def main():
    u.D=BASE/'impact_search'/'verification'
    u.D.mkdir(exist_ok=True,parents=True)
    u.E=E;u.C=C;u.LINKS={}
    with ThreadPoolExecutor(1)as ex:
        summary=[];docs=[]
        for k,(meta,rows)in zip(E|C,ex.map(u.fetch,E|C)):
            summary.append(dict(**meta,query=(E|C)[k]))
            for j,(doi,title,year,pmc,abstract)in enumerate(rows):
                docs.append(dict(key=k,rank=j+1,doi=doi.lower(),year=year,pmc=pmc,title=title,abstract=abstract))
    pd.DataFrame(summary).to_csv(ROOT/'catalog/impact_verification.csv',index=False)
    d=pd.DataFrame(docs);d.to_csv(u.D/'documents.csv',index=False)
    print(len(d),len(d.drop_duplicates('title')),sum(r['status']=='read'for r in summary))
    print(pd.DataFrame(summary)[['key','total','returned','status']].to_string(index=False))


if __name__=='__main__':main()
