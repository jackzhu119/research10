"""Targeted nearest-method check for 10B. Preserve query, dates and response hashes."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from first_order import BASE,ROOT
import impact_prior as u

E={
 'Q1':'TITLE_ABS:("P300 speller" OR "P3 speller" OR "visual speller" OR "ERP speller" OR "BCI speller") AND TITLE_ABS:("confidence" OR "error prediction" OR "error detection" OR "error monitoring" OR "reliability" OR "reject" OR "uncertainty")',
 'Q2':'TITLE_ABS:(BCI OR "brain-computer interface") AND TITLE_ABS:("P300" OR "ERP speller") AND TITLE_ABS:("spelling accuracy" OR "character accuracy" OR "symbol accuracy" OR "selection accuracy") AND TITLE_ABS:("AUC" OR "prediction" OR "cross-validation" OR "online")',
 'Q3':'TITLE_ABS:("trial overlap" OR "window overlap" OR "overlapping epochs" OR "overlapping segments" OR "overlapping windows") AND TITLE_ABS:(EEG OR electroencephalography OR BCI) AND TITLE_ABS:(validation OR leakage OR bias OR similarity OR split)',
 'Q4':'TITLE_ABS:("checkerboard" OR "combinatorial" OR "row-column") AND TITLE_ABS:(BCI OR "brain-computer interface") AND TITLE_ABS:(P300 OR speller OR ERP)',
 'Q5':'TITLE_ABS:(BciPy OR "Celik") AND TITLE_ABS:("eye tracking" OR "eyetracking" OR "gaze" OR "fusion") AND TITLE_ABS:(BCI OR P300 OR typing)',
 'Q6':'TITLE_ABS:("P300" OR "ERP speller" OR "BCI speller") AND TITLE_ABS:(sequence OR order OR timing OR schedule) AND TITLE_ABS:("leakage" OR "confound" OR "bias" OR "target probability") AND TITLE_ABS:(BCI OR speller)',
 'Q7':'TITLE_ABS:("overlapping" OR "redundancy" OR "duplicate") AND TITLE_ABS:("validation" OR "benchmark" OR "leakage") AND TITLE_ABS:("time series" OR "EEG") AND TITLE_ABS:("recover" OR "reconstruction" OR "grouping" OR "cluster")',
}
C={'Q8':'EEG leakage detection overlapping windows segmentation recover groups trial similarity P300 cross-validation hidden time dependence',
 'Q9':'EEG P300 word speller spelling BCI confidence error detection classifier scores confidence rejection online reliability output',
 'Q10':'P300 speller predicted character accuracy performance relationship flash AUC single-trial cross-validation EEG metrics',
 'Q11':'Celik multimodal sensor fusion EEG eye tracking typing calibration matrix BciPy OpenNeuro',
 'Q12':'ERP BCI spelling row column checkerboard combinatorial layout design stimulus timing optimization Speier BCI2000',
 'Q13':'P300 BCI speller leakage trial order target stimulus sequence block level non-neural confounds decoding EEG',
 'Q14':'tree partition prescribed equal-size connected components linear algorithm tree partitioning balanced clustering spanning tree',
 'Q15':'electroencephalography epoch data leakage reconstruction overlap detection raw matching similarity windows fingerprint audit',
}


def main():
    u.D=BASE/'s748prior'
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
    pd.DataFrame(queries).to_csv(ROOT/'catalog/decision_queries.csv',index=False)
    d.to_csv(u.D/'records.csv',index=False)
    print(len(d),[v['key']for v in queries if v['status']!='read'])
    if len(d):print(d[d.doi!=''].doi.nunique())


if __name__=='__main__':main()
