"""S525/S527/S529. Separate within-fold and within-decision event ranking."""
from itertools import product
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from held_overlap import OUT,ARMS,K
from fit_forecasts import load,CHECK,OUT as FORE
from overlap_exclusion import predicted
from protected_projection import credit
from typing_packets import digest
from appliance_eeg import interval,idx

MODES={**{s:'event'for s in ARMS},'new_roles':'event','component_held':'inferred_block','protocol_held':'marked_block'}


def mixed(b):
    return b.any()and not b.all()


def stats(y,excluded,part,g,scores):
    """All candidate comparisons share the same held fold with the true positive."""
    assert len(y)==len(excluded)==len(part)==len(g)
    effect=~excluded
    methods=dict(component=effect)
    for k,z in scores.items():
        # Strictly lexicographic, also for negative or very large physiological scores.
        a=np.asarray(z,float)
        if not np.isfinite(a).all():raise ValueError('wave')
        methods[k]=a
        methods[k+'_joint']=np.unique(a,return_inverse=True)[1]+len(y)*effect
    d={}
    for task,u in methods.items():
        c,n=credit(u,y)
        d['pooled_'+task]=c/n
    if not np.any(excluded[y]):
        np.testing.assert_allclose(d['pooled_component'],.5+.5*excluded[~y].mean(),rtol=0,atol=1.e-14)
    a=[];w=[]
    for k in np.unique(part):
        yes=part==k
        b=y[yes]
        if mixed(b):
            v=[]
            for _,u in methods.items():
                c,n=credit(u[yes],b)
                v.append(c/n)
            a.append(v)
    for i in np.flatnonzero(y):
        j=np.flatnonzero((g==g[i])&(part==part[i])&~y)
        if len(j):
            w.append([np.mean((z[i]>z[j])+.5*(z[i]==z[j]))for z in methods.values()])
    for key,rows in [('fold',a),('inquiry',w)]:
        d['folds'if key=='fold'else 'inquiry_sets']=len(rows)
        values=np.mean(rows,axis=0) if rows else np.full(len(methods),np.nan)
        d.update({key+'_'+name:v for name,v in zip(methods,values)})
    return d


def report(y,g,t,ind,part,raw,span=236,compute=True):
    exposure,direct,cluster=ind.T
    assert (direct<=cluster).all()and (cluster<=exposure).all()
    r=dict(events=len(y),negatives=(~y).sum(),positives=y.sum(),queries=len(np.unique(g)),
           exposed=exposure.sum(),excluded=cluster.sum(),wrong=cluster[y].sum(),
           paired=mixed(y),direct=direct.sum(),direct_wrong=direct[y].sum())
    if not mixed(y):return r
    methods={'direct':(~direct).astype(float),**raw}
    u=stats(y,cluster,part,g,methods)
    u={q:v for q,v in u.items()if not q.endswith('_direct_joint')}
    if compute:
        h=predicted(t,g,y,span,K)
        u['theory']=.5+.5*h[~y].mean()
    return {**r,**u}


def one(r,root,modes):
    f=r.file;c=load('clock',f)
    g,t=c['group'][c['valid']],c['t'][c['valid']]
    with np.load(root/'calls'/f'{f:03d}.npz')as h:d=dict(h)
    actual=load('answers',f)['target'][c['valid']]
    raw={}
    if r.phase=='copy':
        with np.load(FORE/'pred'/f'{f:03d}.npz')as z:raw={k:z[k]for k in ['same','past']}
    for arm,fold in modes.items():
        y=d['surrogate']if arm=='new_roles'else actual
        scores=raw if arm in ('recorded','protocol_held','component_held')else {}
        res=report(y,g,t,d[arm],d[fold],scores,compute=arm in ('recorded','shared_noise','new_roles'))
        yield dict(person=r.person,mode=r.mode,phase=r.phase,file=f,arm=arm,**res)


def aggregate(z,experiment):
    rows=[];coverage=[];effects=[]
    for (phase,arm),d in z.groupby(['phase','arm']):
        for mode,h in [('both',d),*d.groupby('mode')]:
            label=dict(phase=phase,arm=arm,mode=mode)
            fields=['events','positives','negatives','queries','exposed','excluded','wrong','direct','direct_wrong','folds','inquiry_sets']
            totals=h[fields].sum().to_dict()

            coverage.append(dict(**label,files=len(h),eligible=h.paired.sum(),
                       scored=h.folds.gt(0).sum(),within=h.inquiry_sets.gt(0).sum(),**totals))
            for outcome in ['fold','pooled','inquiry']:
                keys=[k for k in h if k!='inquiry_sets' and k.startswith(outcome+'_')and h[k].notna().any()]
                if outcome=='pooled'and h.theory.notna().any():keys.append('theory')
                ok=h[keys].notna().all(1)
                if not ok.any():continue
                a=h.loc[ok].groupby(['person','mode'])[keys].mean().groupby('person').mean()
                a.columns=[k.removeprefix(outcome+'_')for k in a]
                base=dict(**label,scope=outcome,people=len(a),files=int(ok.sum()))
                rows.append(dict(**base,**a.mean().to_dict()))
                if mode=='both'and arm=='recorded'and outcome=='fold':
                    contrasts={'exclusion_over_half':a.component-.5}
                    if phase=='copy':contrasts.update(joint_vs_same=a.same_joint-a.same,joint_vs_past=a.past_joint-a.past)
                    for k,b in contrasts.items():
                        s=b.to_numpy()
                        signs=np.array(list(product([-1.,1.],repeat=len(s))))
                        I=idx('both',[0]*len(a),seed=experiment)
                        effects.append(dict(**base,contrast=k,**interval(s,I),positive=(s>1.e-12).sum(),
                                     negative=(s< -1.e-12).sum(),p=np.mean(np.abs(signs@s)>=abs(s.sum())-1.e-12)))
    tab(experiment,'coverage',coverage);tab(experiment,'auc',rows);tab(experiment,'effects',effects)
    x=pd.DataFrame(rows)
    print(x[(x['mode']=='both')&((x.arm=='recorded')|x.scope.eq('fold'))].round(6).to_string(index=False))
    print(pd.DataFrame(effects).round(6).to_string(index=False))


def run(root=OUT,experiment=525,choices=MODES):
    check=pd.read_csv(ROOT/f'results/S{experiment}/seal.csv')
    assert digest(list((root/'calls').glob('*.npz')))==check.iloc[-1].to_dict()
    d=pd.read_csv(CHECK/'files.csv')
    z=pd.DataFrame([entry for r in d.itertuples()for entry in one(r,root,choices)])
    z.to_csv(root/'file_scores.csv.gz',index=False)
    aggregate(z,experiment)


if __name__=='__main__':run()
