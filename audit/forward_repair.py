"""S716. Re-analyze recorded rankings without inputs, models or model refits.
Stage one uses calibration folds and scores ONLY. Stage two joins forward
assessments after the selection table has been frozen.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from forward_design import (NREP,NF,GROUPS,ALL,ARMS,ROSTER,NAMES,BASE,ROOT,DIR,SCORES,save,tab,digest,
       path,table,verify)
from count_selection import METRICS,view,credit,Ledger
from repeated_slots import combined,order
from forward_evaluation import OUT as STUDY
from forward_command import OUT as FUTURE,SCENARIOS
from impact_value import finish,stats

OUT=BASE/'s716selection'
FORCE=('within','between')
SUP=[a+'_'+b for a in FORCE for b in ('pairs','wins','ties')]
CONDITIONS=list(SCENARIOS)
WEIGHTS=['all','first']


def score_stream(y,fold,cycle,n,k,x):
    z=Ledger(y,fold,cycle,n,k)
    prior=order(z.r,z.r+z.s)
    raw=combined(np.zeros_like(prior),x)
    # Only within-fold ranks are used by the audit. Prioritization is a
    # controlled generator, not supplied as an indicator to selection.
    exposed=combined(prior,x)
    ordinary,a,b=[view(z,w)for w in [x,raw,exposed]]
    for key in SUP:
        assert ordinary[key]==a[key]==b[key]
    for k0 in METRICS:
        assert a[k0]==ordinary[k0]or np.isnan(a[k0])and np.isnan(ordinary[k0])
    return a,b


def history(job):
    # Do not read any subsequent score, answer, or signal file.
    g,i,v=job
    with np.load(path(job))as f:
        plans=f['fold'][:,0];n,k=f['n'].item(),f['k'].item()
        y=f['train'].astype(int)
    with np.load(path(job,SCORES))as f:
        idx=f['ids'][:,0];offset=f['offset'];score=f['validation']
    cycles=np.arange(len(y))//n
    scores=np.empty((NREP,2,2,len(METRICS)))
    details=np.empty((NREP,2,2,len(SUP)),np.int64)
    support=[]
    for j,fold in enumerate(plans):
        buffered=np.full((2,len(y)),np.nan)
        for b,bank in enumerate(idx[j]):
            buffered[:,fold==b]=score[:,offset[bank]:offset[bank+1]]
        assert np.isfinite(buffered).all()
        for h,x in enumerate(buffered):
            a,b=score_stream(y,fold,cycles,n,k,x)
            scores[j,h]=[[r[z]for z in METRICS]for r in (a,b)]
            details[j,h]=[[r[z]for z in SUP]for r in (a,b)]
        support.append([a[key]for key in ['forced','plain_pairs','omit_pairs','within_pairs','between_pairs']])
    s=np.array(support,np.int64)
    ok=np.all(s[:,3:]>0)
    assert np.array_equal(details[:,:,0],details[:,:,1])
    policy=np.full((2,len(CONDITIONS),len(METRICS)),np.nan)
    for j0,results in enumerate([scores.mean(0),scores[0]]):
        for j,options in enumerate(SCENARIOS.values()):
            for k0,tag in enumerate(METRICS):
                a=[credit([results[0,q,k0],results[1,r,k0]])for q,r in options]
                if all(t is not None for t in a):policy[j0,j,k0]=np.mean(a)
        if ok:
            assert np.isfinite(policy[j0]).all()
            for key in ['matched','estimate']:
                v=policy[j0,:,METRICS.index(key)]
                assert (v==v[0]).all()
    save(path(job,OUT),policy=policy,scores=scores,details=details,support=s,columns=METRICS,
         access=CONDITIONS,draws=WEIGHTS,ok=ok)
    return dict(dataset=g,histories=1,calls=NREP,events=len(y)*NREP,forced=s[:,0].sum(),
                all_pairs=s[:,1].sum(),omit_pairs=s[:,2].sum(),within=s[:,3].sum(),between=s[:,4].sum(),
                unsupported=int(not ok),unchanged_integer_checks=details[:,:,0].size)


def build():
    verify();verify(SCORES)
    with ProcessPoolExecutor(4)as p:
        d=pd.DataFrame(p.map(history,ALL))
    t=d.groupby('dataset').sum().reset_index()
    tab(716,'support',t)
    tab(716,'seal',table(OUT))
    print(t.sum(numeric_only=True).to_dict())


def get(job):
    g,i,v=job
    with np.load(path(job,OUT))as z:
        pol=z['policy'];ok=z['ok'].item();s=z['scores']
        assert z['columns'].tolist()==list(METRICS)and z['access'].tolist()==CONDITIONS
    if not ok:return []
    with np.load(path(job,FUTURE))as z:
        target=z['assessment'];commands=z['full'][:,:,-1].mean(1)
        ordinary=z['selector'][0];whole=z['selector'][2]
    with np.load(path(job,STUDY))as z:
        np.testing.assert_array_equal(s[:,:,0,0],z['V'][:,0].mean(1))
        np.testing.assert_array_equal(s[:,:,1,0],z['Q'][:,0].mean(1))
    np.testing.assert_array_equal(ordinary,pol[0,:,0])
    out=[]
    for j0,mode in enumerate(WEIGHTS):
        for j,access in enumerate(CONDITIONS):
            for k,metric in enumerate(METRICS):
                chosen=pol[j0,j,k];base=pol[j0,j,0]
                # In the one-exposed regime agreement is a mean over the
                # two assignments. Equality of fractional preferences can
                # otherwise conceal opposite choices.
                indices=[CONDITIONS.index(t)for t in ('only_0','only_1')]if access=='one'else[j]
                same_eeg=np.mean([pol[j0,q,k]==pol[j0,0,0]for q in indices])
                same_group=np.mean([pol[j0,q,k]==whole[q]for q in indices])
                restored=np.mean([pol[j0,q,k]==pol[j0,0,k]for q in indices])
                out.append(dict(dataset=g,subject=i,visit=v,draws=mode,access=access,metric=metric,
                   choose_second=chosen,match_raw=same_eeg,match_command=same_group,invariant=restored,
                   future_auc=target[0]+chosen*np.diff(target)[0],future_command=commands[0]+chosen*np.diff(commands)[0],
                   gain_auc=(chosen-base)*np.diff(target)[0],gain_command=(chosen-base)*np.diff(commands)[0],
                   vs_whole_command=(chosen-whole[j])*np.diff(commands)[0],
                   vs_whole_auc=(chosen-whole[j])*np.diff(target)[0]))
    return out


def main():
    checks=[(716,'seal',OUT),(715,'seal',FUTURE),(713,'forward_seal',STUDY)]
    for stage,key,f in checks:assert table(f)==pd.read_csv(ROOT/f'results/S{stage}/{key}.csv').to_dict('records')
    d=pd.DataFrame([r for job in ALL for r in get(job)])
    keys=['dataset','draws','access','metric']
    r=d.drop(columns='visit').groupby(keys+['subject']).mean(numeric_only=True).reset_index()
    t=r.drop(columns='subject').groupby(keys).mean().reset_index()
    tab(716,'performance',t)
    p=[]
    for g in GROUPS:
        use=r[(r.dataset==g)&(r.access=='one')&(r.draws=='all')&(r.metric=='estimate')]
        if len(use):
            for key in ('gain_auc','gain_command'):
                p.append(dict(dataset=g,metric=key,**stats(use[key].to_numpy(),716)))
    assert len(p)==12
    finish(716,p)
    print(t.query('draws=="all" and access=="one" and metric=="estimate"')[['dataset','match_raw','match_command','gain_auc','gain_command']].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='select':build()
    elif sys.argv[1]=='check':main()
    else:raise ValueError('Use select or check')
