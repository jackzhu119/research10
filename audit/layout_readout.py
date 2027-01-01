"""S757. Score only after all forecasts have been sealed.
Accuracy at fixed budget is compared within participant, never across cohorts.
"""
from collections import defaultdict
import numpy as np,pandas as pd
from scipy.stats import binomtest,rankdata
from panel_clock import inputs,frame,truth
from layout_equal import (BASE,ROOT,tab,digest,verify,sequence,LAYOUTS,OUT,seal,name,split_max)
from rest_compare import holm

STORE=BASE/'s757measured'


def rankauc(y,x):
    """Positive-vs-negative rank credit and eligible pair count."""
    y=np.asarray(y,bool);x=np.asarray(x)
    n=int(y.sum());m=len(y)-n
    if min(n,m)==0:return np.nan,0
    return (rankdata(x)[y].sum()-n*(n+1)/2)/(m*n),m*n


def stratified(y,x,size):
    z=[]
    for v in np.unique(size):
        k=size==v
        a,m=rankauc(y[k],x[k])
        if m:z.append((a,m))
    return sum(a*m for a,m in z)/sum(m for a,m in z)if z else np.nan


def recall(y,x):
    n=int(y.sum())
    if not n:return np.nan
    cut=np.partition(x,len(x)-n)[len(x)-n]
    high=x>cut;tie=x==cut
    return (np.sum(y[high])+np.sum(y[tie])*(n-high.sum())/tie.sum())/n


def read(g,out=OUT,phase=None,exclude=()):
    bank=defaultdict(dict);jobs=[a for a in sequence(g,phase)if a["index"]not in exclude]
    for a in jobs:
        y,_=truth(a)
        for j,t in enumerate(y):
            key=(a['condition'],a['phase'],a['ordinal'],j)
            assert a['person']not in bank[key]
            bank[key][a['person']]=t
    actions=[];events=defaultdict(list)
    for a in jobs:
        c=a['condition'];i=a['person'];ph=a['phase']
        info=frame(a);v=inputs(a)
        y,flags=truth(a)
        with np.load(name(a,out))as z:
            cols=z['head'].tolist();use=z['keep'];p=z['decision']
            margins=z['margins'];n=z['positions']
        assert cols[-1]=='counts'and cols[0]=='common'
        assert len(n)==len(y)==len(info)
        u=v['mask'][use];m=u.sum(1).astype(int)
        b=flags[use];j0=v['trial'][use]
        np.testing.assert_array_equal(b,u[np.arange(len(u)),y[j0]])
        np.testing.assert_array_equal(n,np.bincount(j0))
        scores=np.vstack([margins,m])
        for l,key in enumerate(cols):
            events[ph,i,c,key].append(np.stack([b,scores[l],m],1))
        starts=info['first'].values
        ends=info['last'].values
        period=np.diff(v['tick'])[np.diff(v['trial'])==0]
        assert len(np.unique(period))==1
        step=period[0]
        np.testing.assert_array_equal(ends-starts,(info.exposures.values-1)*step)
        for j,t in enumerate(y):
            row=info.iloc[j];q=(j0==j);dur=int(row.exposures)
            peers=[x for k,x in bank[c,ph,a['ordinal'],j].items()if k!=i]
            prior=split_max(np.bincount(peers,minlength=p.shape[-1]))[t]
            if ph=='Test':
                assert row.valid and row.override==0 and not row.coordinate_mismatch
                issued=row.code
                actual=float(issued==t)
            else:
                issued=-1;actual=np.nan
            nxt=(starts[j+1]-starts[j])/256 if j+1<len(y)else np.nan
            pause=nxt-dur*step/256
            x=p[:,q,t]
            common=dict(phase=ph,person=i,condition=c,ordinal=a['ordinal'],file=a['index'],command=j,
                nflash=dur,used=int(q.sum()),targets=int(b[q].sum()),candidates=p.shape[2],
                gap=step/256,intervals=dur-1,protocol=3.5+dur*step/256,
                display_time=dur*step/256,selection_latency=(row.selected_at-starts[j])/256,
                next_onset=nxt,pause=pause,template=prior,peers=len(peers),logged=actual)
            for l,key in enumerate(cols):
                s=x[l]
                u0=scores[l,q]
                r,m0=rankauc(b[q],u0)
                actions.append(dict(**common,head=key,mean_prefix=s.mean(),last=s[-1],
                  first=s[0],replicate=p[l,q,issued][-1]if issued>=0 else np.nan,
                  within=r,recall=recall(b[q],u0),identifiable=int(m0>0)))
    summaries=[]
    for (ph,i,c,key),w in events.items():
        y,h,m=np.concatenate(w).T
        z,n=rankauc(y,h)
        summaries.append(dict(phase=ph,person=i,condition=c,head=key,events=len(y),rate=y.mean(),
             auc=z,pairs=n,conditional_auc=stratified(y,h,m)))
    return pd.DataFrame(actions),pd.DataFrame(summaries)


def means(d,e):
    a=d.groupby(['phase','person','condition','head'],as_index=False)
    t=a[['mean_prefix','last','first','within','recall','template','replicate','nflash','used',
        'logged','protocol','display_time','selection_latency','next_onset','pause','identifiable']].mean()
    t=t.merge(e,validate='one_to_one',on=['phase','person','condition','head'])
    t['per_min']=60*t.logged/t.protocol
    t['wrong_per_min']=60*(1-t.logged)/t.protocol
    return t


def paired(x,seed=757):
    assert np.isfinite(x).all()
    w,l=int((x>1e-12).sum()),int((x< -1e-12).sum())
    ix=np.random.default_rng(seed).integers(len(x),size=(20000,len(x)))
    lo,hi=np.quantile(np.asarray(x)[ix].mean(1),[.025,.975])
    return dict(n=len(x),change=x.mean(),lo=lo,hi=hi,wins=w,losses=l,ties=len(x)-w-l,
                p=binomtest(w,w+l).pvalue if w+l else 1.)


def compare(t,ph,head,metric,intervention,reference,seed=757):
    h=t[(t.phase==ph)&(t['head']==head)]
    p=h.pivot(index='person',columns='condition',values=metric)[[intervention,reference]]
    assert p.notna().all().all()
    a,b=p.to_numpy().T
    return dict(phase=ph,intervention=intervention,reference=reference,head=head,metric=metric,
            left=a.mean(),right=b.mean(),**paired(a-b,seed))


def correct(q):
    for r,val in zip(q,holm([t['p']for t in q])):r['holm']=val


def aggregate(d,t):
    a=d[d['head']=='common'];totals=[]
    for (ph,c),g in a.groupby(['phase','condition']):
        h=t[(t.phase==ph)&(t.condition==c)&(t['head']=='common')]
        totals.append(dict(phase=ph,condition=c,people=g.person.nunique(),files=g.file.nunique(),
                commands=len(g),valid_target=g.identifiable.sum(),n_ticks=g.nflash.sum(),
                n_markers=h.nflash.mean(),intervals=h.nflash.mean()-1,
                issued=g.logged.sum()if ph=='Test'else np.nan,accuracy=h.logged.mean(),
                logged_delay=h.selection_latency.mean(),cycle=h.protocol.mean(),
                observed_intervals=g.pause.notna().sum(),pause_min=g.pause.min(),pause_max=g.pause.max(),
                actual_cycle=h.next_onset.mean(),correct_min=h.per_min.mean(),wrong_min=h.wrong_per_min.mean()))
    return totals


def main():
    verify('J')
    assert seal()==pd.read_csv(ROOT/'results/S757/seal_J.csv').to_dict('records')[0]
    d,e=read('J');t=means(d,e)
    assert len(t)==20*2*2*4
    STORE.mkdir(exist_ok=True)
    d.to_csv(STORE/'commands.csv',index=False);t.to_csv(STORE/'people.csv',index=False)
    tests=[];secondary=[]
    for ph in ('Train','Test'):
        primary=('mean_prefix','last')if ph=='Train'else('logged','per_min')
        for h in ['common','PB','RC','counts']:
            cols=['mean_prefix','last','auc','conditional_auc','within','recall']
            if h=='common':cols+=['template']+(['logged','per_min','nflash','selection_latency',
                              'wrong_per_min','replicate']if ph=='Test'else[])
            for k in cols:
                r=compare(t,ph,h,k,'PB','RC')
                if h=='common'and k in primary:tests.append(r.copy())
                r.pop('p');secondary.append(r)
    assert len(tests)==4
    correct(tests);timing=aggregate(d,t)
    for k,z in [('primary',tests),('contrast',secondary),('clocks',timing),
                 ('readout',[digest(list(STORE.glob('*')))])]:tab(757,k,z)
    print(pd.DataFrame(tests).round(6).to_string(index=False))
    print(pd.DataFrame(timing).round(5).to_string(index=False))
    print(pd.DataFrame(secondary).query("phase=='Train' and (head=='common' or metric=='mean_prefix')")[
         ['head','metric','left','right','change','wins','losses','ties']].round(5).to_string(index=False))


if __name__=='__main__':main()
