"""Participant-level summaries for fixed, end-to-end interventions S476-477."""
import json
from collections import Counter
import numpy as np
import pandas as pd

from first_order import ROOT,tab
from whole_input import REPEATS,TAGS,DEVS,folder,dest
from bci_audit import top
from appliance_eeg import idx,interval
from composition_scores import sign_test
from marker_inference import adjust
from rotation_decomposition import save


HEADS=['neural','explicit','hidden','whole']
ARMS={476:['clock','disjoint'],477:['real','reflected','restored']}
PARS=['exact','inverse']


def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)


def scores(x,person,answer):
    p=top(x)
    hit=p[np.arange(len(answer)),answer]
    s=pd.Series(hit).groupby(person).mean()
    return s.to_numpy(),p


def summarize(stage,tag):
    real=stage==477
    arms=ARMS[stage]
    nrep=1 if real else REPEATS
    base=read(dest(tag,None))
    f,p,y=(base[k]for k in ['fold','person','y'])
    people=np.unique(p)
    labels=[x[:2] for x in people] if tag=='LCD' else ['all']*len(people)
    I=idx(tag,labels,seed=stage)
    assert len(set(zip(p,f)))==len(people)
    meta=dict(tag=tag,people=len(people),n=len(p),draws=nrep,k=base['real_neural'].shape[1])
    totals={k:Counter()for k in arms}
    stats={k:np.empty((nrep,len(HEADS),len(people))) for k in arms}
    for i in range(nrep):
        q=base if real else read(dest(tag,i))
        for k in ['person','fold','y']:np.testing.assert_array_equal(q[k],base[k])
        assert int(q['draw'])==(-1 if real else i)
        before=None
        for arm in arms:
            rows=totals[arm]
            rows['decisions']+=len(y)
            rows['stimuli']+=int(q['stimuli'])
            rows['edges']+=int(q[arm+'_edges'].sum())
            rows['whole_edges']+=int(q[arm+'_whole_edges'].sum())
            # In the reflected and disjoint conditions the reference is zero links.
            rows['nodes_different_from_design_reference']+=int(q[arm+'_clock_errors'].sum())
            tops={}
            for j,model in enumerate(HEADS):
                pred=q[arm+'_'+model]
                values,tops[model]=scores(pred,p,y)
                stats[arm][i,j]=values
                rows[model+'_ties']+=int((tops[model].max(1)<1).sum())
            rows['hidden_vs_neural']+=int((tops['hidden']!=tops['neural']).any(1).sum())
            rows['hidden_vs_whole']+=int((tops['hidden']!=tops['whole']).any(1).sum())
            if before is None:before=tops
            for model in HEADS:
                rows[model+'_changed_vs_first_arm']+=int((tops[model]!=before[model]).any(1).sum())
            if real and arm=='real':
                ref=pd.read_csv(ROOT/'results/S475/accuracy.csv')
                for m,key in [('neural','eeg'),('explicit','joint_explicit'),('hidden','joint_hidden')]:
                    r,=ref[(ref.tag==tag)&(ref.model==key)].itertuples()
                    assert abs(r.estimate-stats[arm][i,HEADS.index(m)].mean())<1.e-9
    acc=[];effects=[];qc=[]
    for arm in arms:
        qc.append(dict(tag=tag,arm=arm,**totals[arm]))
        for j,model in enumerate(HEADS):
            values=stats[arm][:,j]
            acc.append(dict(**meta,arm=arm,model=model,
                   **interval(values.mean(0),I),draw_min=values.mean(1).min(),draw_max=values.mean(1).max()))
    for j,model in enumerate(HEADS):
        v=stats[arms[0]][:,j]-stats[arms[1]][:,j]
        person=v.mean(0)
        pos,neg,pr=sign_test(person)
        effects.append(dict(**meta,model=model,left=arms[0],right=arms[1],pos=pos,neg=neg,
                 tie=len(person)-pos-neg,p=pr,**interval(person,I),draw_min=v.mean(1).min(),
                 draw_max=v.mean(1).max()))
    # The private replay contains anonymized cluster counts only. No event IDs,
    # exercise labels, response times, participant names or network scores.
    unit,n=np.unique(p,return_counts=True)
    assert np.array_equal(unit,people)
    obj=dict(stratum=np.unique(labels,return_inverse=True)[1].reshape(-1),n=n)
    for arm in arms:
        obj[arm]=stats[arm]*n
    save(folder(real)/'histograms'/(tag+'.npz'),**obj)
    return acc,effects,qc


def precision():
    rows=[];counts=[]
    for tag in DEVS:
        f=read(folder(True)/(tag+'_precision.npz'))
        base=read(dest(tag,None))
        audit=json.loads(f['qa'].item())
        counts.append(dict(tag=tag,**audit))
        for name in PARS:
            for model in HEADS:
                x=f[name+'_'+model]
                values,choice=scores(x,base['person'],base['y'])
                r=top(base['real_'+model])
                floating=top(base[('reflected_' if name=='exact' else 'restored_')+model])
                diff=(choice!=r).any(1).sum()
                drift=(choice!=floating).any(1).sum()
                assert diff==audit[name+'_'+model+'_vs_real'] and drift==audit[name+'_'+model+'_vs_float']
                rows.append(dict(tag=tag,arm=name,model=model,decisions=len(x),people=len(values),
                           estimate=values.mean(),vs_real=diff,vs_float=drift))
    tab(477,'precision',rows)
    tab(477,'strict_signs',counts)


def report(stage):
    acc=[];effects=[];checks=[]
    for tag in TAGS:
        v,e,c=summarize(stage,tag)
        acc.extend(v);effects.extend(e);checks.extend(c)
    primary=[d.copy()for d in effects if d['model']=='hidden']
    assert len(primary)==4
    for row,v in zip(primary,adjust([q['p']for q in primary])):row.update(holm=v)
    tab(stage,'primary',primary)
    tab(stage,'accuracy',acc)
    tab(stage,'effects',effects)
    tab(stage,'checks',checks)
    print(stage,pd.DataFrame(primary).round(6).to_string(index=False))
    if stage==477:
        cert=[];replay=[]
        for tag in TAGS:
            q=read(dest(tag,None))
            v=json.loads(q['evidence'].item())
            replay.extend(v.pop('views'))
            cert.append(dict(tag=tag,**v))
        tab(477,'waveforms',cert)
        tab(477,'frozen',replay)
        precision()


if __name__=='__main__':
    import sys
    if not __debug__:raise RuntimeError('enable assertions')
    for phase in sys.argv[1:]:report(int(phase))
