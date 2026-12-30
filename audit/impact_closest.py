"""Refine the closest available comparisons for S676, S682 and S689.
Discovery searches, not exhaustive bibliometrics. No study effects pooled.
"""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from first_order import BASE,ROOT
import impact_prior as u

MI='TITLE_ABS:("motor imagery" OR "sensorimotor rhythm" OR "MI-BCI") AND TITLE_ABS:(EEG OR "brain computer" OR BCI)'
BCI='TITLE_ABS:("brain computer interface" OR "brain-computer interface" OR BCI)'
P='TITLE_ABS:(P300 OR P3b OR speller OR spelling OR xDAWN)'
E={
'P1':MI+' AND TITLE_ABS:("single trial" OR "single-trial" OR "trial-wise" OR "trial-by-trial" OR "next trial" OR "upcoming trial") AND TITLE_ABS:("predicting performance" OR "error prediction" OR "pre-stimulus" OR "prestimulus" OR "pre-cue" OR "error potential" OR "trial outcome" OR "prediction of performance")',
'P2':BCI+' AND TITLE_ABS:("error prediction" OR "predict errors" OR "predicting errors" OR "predictive error" OR "predicting BCI" OR "predicting trial" OR "classifier confidence" OR "error probability") AND TITLE_ABS:(imagery OR rest OR "non-task" OR "calibration-free" OR "calibration free")',
'P3':MI+' AND TITLE_ABS:("resting state" OR "resting-state" OR "task-free" OR prestimulus OR "pre-stimulus") AND TITLE_ABS:("trial-wise" OR "class-wise" OR "session-wise" OR "trial-by-trial" OR "predicting trial" OR "next trial" OR "trial level" OR "task difficulty" OR "predictive performance")',
'P4':P+' AND TITLE_ABS:(EEG OR BCI) AND TITLE_ABS:("leave-one-character" OR "character-wise" OR "leave-one-letter" OR "letter-wise" OR "leave-one-selection" OR "epoch-wise" OR "trial-level split" OR "trial-wise cross-validation" OR "grouped cross-validation" OR "data leakage" OR leakage OR "optimistic bias")',
'P5':P+' AND TITLE_ABS:(EEG OR BCI) AND TITLE_ABS:("overlap" OR "overlapping") AND TITLE_ABS:(validation OR evaluation OR bias OR classification OR decoding)',
'P6':BCI+' AND TITLE_ABS:("channel loss" OR "missing channels" OR "channel drop*" OR "electrode failure" OR "electrode loss" OR "defective electrodes") AND TITLE_ABS:(training OR retrain* OR test* OR generalization OR interpolation OR robust*)',
'P7':'TITLE_ABS:("predictive models" OR "pattern classification" OR "classifiers" OR "classification model") AND TITLE_ABS:("missing features" OR "missing predictors" OR "test-time missingness") AND TITLE_ABS:("reduced model" OR "pattern submodel*" OR "model bank" OR "submodels" OR "pattern-specific" OR retraining)',
'P8':'TITLE_ABS:(BCI OR EEG) AND TITLE_ABS:("classifier bias" OR "decision bias" OR "error rate" OR recalibration) AND TITLE_ABS:("resting state" OR "trial-to-trial" OR "trial by trial" OR "pre-stimulus state" OR "pre-trial") AND TITLE_ABS:(predict* OR performance)'
}
C={
'P9':'EEG motor imagery BCI single trial success error prediction prestimulus resting state performance across sessions prediction accuracy variability',
'P10':'brain computer interface directional classifier bias resting state motor imagery left right class asymmetry single trial prediction',
'P11':'EEG benchmark leakage P300 speller training overlapping ERP xDAWN character grouped cross validation event locked',
'P12':'target label quota leakage evaluation P300 speller character counting known number positives cross validation test label leakage',
'P13':'EEG brain computer interface missing electrodes model bank test time missing features ensemble channel dropout classifiers retraining',
'P14':'predictive models missing predictors simplified submodels reduced classifier pattern submodels test time missing features'
}


def main():
    u.D=BASE/'impact_search'/'closest'
    u.D.mkdir(exist_ok=True,parents=True)
    u.E=E;u.C=C;u.LINKS={}
    with ThreadPoolExecutor(3)as ex:
        summary=[];docs=[]
        for k,(meta,rows)in zip(E|C,ex.map(u.fetch,E|C)):
            summary.append(dict(**meta,query=(E|C)[k]))
            for j,(doi,title,year,pmc,abstract)in enumerate(rows):
                docs.append(dict(key=k,rank=j+1,doi=doi.lower(),year=year,pmc=pmc,title=title,abstract=abstract))
    pd.DataFrame(summary).to_csv(ROOT/'catalog/impact_closest.csv',index=False)
    d=pd.DataFrame(docs)
    d.to_csv(u.D/'documents.csv',index=False)
    print(len(d),len(d.drop_duplicates('title')),sum(r['status']=='read'for r in summary))
    print(pd.DataFrame(summary)[['key','total','returned','status']].to_string(index=False))


if __name__=='__main__':main()
