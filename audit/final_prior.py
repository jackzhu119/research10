"""Final narrow prior-art checks of claims in existing lines. No new experiment."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import impact_prior as m
from first_order import ROOT,BASE

E={
'Z1':'TITLE_ABS:(filter* AND ("non-causal" OR "acausal" OR "causality" OR "temporal smearing") AND (electroencephalograph* OR EEG OR ERP))',
'Z2':'TITLE_ABS:(("brain computer interface" OR "brain-computer interface" OR EEG) AND ("trial order" OR "temporal confound" OR "stimulus sequence" OR "trial sequence") AND (generalization OR memorization OR decoding OR bias OR leakage) )',
'Z3':'TITLE_ABS:(("P300" OR "P3-based") AND (speller OR "brain computer interface") AND ("stimulus order" OR "character order" OR "stimulus timing" OR "selection bias" OR "confounding"))',
'Z4':'TITLE_ABS:(("motor imagery" OR "motor-imagery") AND (asymmetry OR "left and right" OR "class-specific") AND ("resting state" OR "resting-state") AND (predict* OR calibration) )',
'Z5':'TITLE_ABS:((EEG OR electroencephalography OR "brain-computer interface") AND ("quantization" OR "quantisation" OR "mixed precision") AND ("verification" OR "error bound" OR "certified" OR "progressive"))'}
C={
'Z6':'progressive refinement on demand low precision classifier provably exact prediction margin certified quantization bandwidth progressive inference early exit',
'Z7':'progressive precision computation neural inference quantized weights bit serial exact early termination classification dynamic precision quantization',
'Z8':'P300 BCI speller channel selection cross session calibration size number of trials transfer learning reduced channels',
'Z9':'online P300 speller evaluation bias dynamic stopping bias data leakage overlapping epoch classifier stimuli brain computer interface',
'Z10':'P300 speller evaluation corpus template prediction train test same sentences prior context prompts neural evidence leakage'}
def run():
    m.D=BASE/'finalPrior'
    m.D.mkdir(exist_ok=True)
    m.E,m.C,m.LINKS=E,C,{}
    rows=[];search=[]
    with ThreadPoolExecutor(3)as pool:
        for meta,items in pool.map(m.fetch,list(E|C)):
            search.append(dict(**meta,query=(E|C)[meta['key']]))
            for j,(doi,title,year,pmc,abstract)in enumerate(items):
                rows.append(dict(query=meta['key'],rank=j+1,doi=doi.lower(),title=title,year=year,pmc=pmc,abstract=abstract))
    pd.DataFrame(search).to_csv(ROOT/'catalog/final_queries.csv',index=False)
    pd.DataFrame(rows).to_csv(m.D/'records.csv',index=False)
    print(pd.DataFrame(search)[['key','returned','status']])
if __name__=='__main__':run()
