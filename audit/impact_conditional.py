"""Targeted 10B comparisons for S731-732. Metadata; no priority claim."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import impact_prior as u
from first_order import BASE,ROOT
E={
 'F1':'TITLE_ABS:("trial order" OR "counterbalancing" OR "stimulus sequence" OR "stimulus order") AND TITLE_ABS:("cross-validation" OR "cross validation" OR "spurious decoding" OR "confounded decoding" OR "classification bias" OR "cross-subject decoding")',
 'F2':'TITLE_ABS:("leave-one-out" OR "leave-one-subject-out" OR "stratified cross-validation") AND TITLE_ABS:("stratification bias" OR "negative bias" OR "class distribution" OR "distributional bias" OR "below chance" OR "pessimistic bias")',
 'F3':'TITLE_ABS:("permuted blocks" OR "restricted randomization" OR "restricted randomisation" OR "block randomisation") AND TITLE_ABS:(guess* OR predictab* OR conceal* OR "selection bias")',
 'F4':'TITLE_ABS:("Latin squares" OR "Latin square" OR "balanced sequences" OR counterbalanc*) AND TITLE_ABS:("sequence prediction" OR "order effects" OR "carryover effects" OR "sequential confounds") AND TITLE_ABS:(stimulus OR design OR stimuli OR cognitive)',
 'F5':'TITLE_ABS:("data leakage" OR "cross-validation bias" OR "information leakage") AND TITLE_ABS:(stratifi* OR "fold assignment" OR "sampling bias") AND TITLE_ABS:("class prior" OR "label frequency" OR "class balance" OR "folds")'
}
C={
 'F6':'cross-validation distributional bias anti correlation prior shift stratified leave-one-out machine learning',
 'F7':'decoding confounds counterbalancing cross-validation training test negative correlations stimulus multivariate pattern analysis experimental design',
 'F8':'balance predictability randomization designs imbalance selection bias random allocation guessed assignments clinical trial',
 'F9':'optimal constrained randomization counterbalancing stimuli sequences serial position independent subjects psychology experiment order',
 'F10':'balanced sampling controlled rounding probability matrices convex order unbiased rounding of integer random variables'
}
def main():
    u.D=BASE/'s731prior'
    u.D.mkdir(exist_ok=True,parents=True)
    u.E=E;u.C=C;u.LINKS={}
    summary=[];docs=[]
    with ThreadPoolExecutor(3)as pool:
        for meta,rows in pool.map(u.fetch,list(E|C)):
            summary.append(dict(**meta,query=(E|C)[meta['key']]))
            for j,(doi,title,year,pmc,abstract)in enumerate(rows):
                docs.append(dict(key=meta['key'],rank=j+1,doi=doi.lower(),year=year,pmc=pmc,title=title,abstract=abstract))
    pd.DataFrame(summary).to_csv(ROOT/'catalog/impact_conditional.csv',index=False)
    pd.DataFrame(docs).to_csv(u.D/'documents.csv',index=False)
    print(len(docs),[r['key']for r in summary if r['status']!='read'])

if __name__=='__main__':main()
