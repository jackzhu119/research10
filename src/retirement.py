"""S25: diagnostic coefficients and local expiry contrast, without modifying labels."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from validate_routes import read,calib
from null_projection import split
from reconstruct import cache_record
from stats_common import describe,holm
PAIRS=list(combinations(range(4),2))
def retirement(s,n):
    # E matches the first n values of a ring of 750, not the end of the trial.
    if len(s)<750+n:return np.full(2,np.nan)
    assert 2*n<750
    old=s[-750-n:-750].sum(0)
    retiring=s[-750:-750+n].sum(0)
    adjacent=s[-750+n:-750+2*n].sum(0)
    return (retiring-.5*(old+adjacent))/1500
def clocks(k,x):
    seq=[np.empty((0,2)) for _ in range(4)]
    m=[];ret=[]
    for r,t in zip(k,x):
        idx=r[4]-1; n=r[6]//40
        if len(m)>=25:assert all(len(h) for h in seq)
        m.append(np.stack([s[-750:].mean(0) if len(s) else np.full(2,np.nan) for s in seq]))
        ret.append(retirement(seq[idx],n))
        assert np.isfinite(t[:n]).all()
        seq[idx]=np.r_[seq[idx],t[:n]]
    return np.stack(m),np.stack(ret)
def scan(base,people,visits):
    raw=[];events=[]
    for p in people:
        for v in visits:
            if not (base/f'spectral/V{v:02d}/S{p:02d}.npz').exists():cache_record(base,p,v)
            key,signal,vel=read(base,p,v)
            for j in (0,1):
                sl=slice(75*j,75*(j+1))
                k,x,y=key[sl],signal[sl],vel[sl]
                assert np.all(np.diff(k[:,0])==1) and np.all(np.unique(k[:,2],return_counts=True)[1]==25)
                means,exit_signal=clocks(k,x)
                for d,axis in enumerate('xy'):
                    g,_=calib(x[:25,:,d],y[:25,:,d])
                    sd=np.nanstd(y[:25,:,d])
                    design=-g*means[:,:,d]/sd
                    residual=(y[:,:,d]-g*x[:,:,d])/sd
                    assert sd>0
                    for window,h in [('prefix',25),('all',151)]:
                        sub=residual[:,:h]
                        supported=np.isfinite(sub).sum(1)
                        q=np.nansum(sub,axis=1)/np.maximum(supported,1)
                        for i in range(25,len(k)):
                            if not supported[i]:continue
                            r=k[i];goal=r[4]
                            row=dict(person=p,visit=v,axis=axis,window=window,run=r[2],goal=goal)
                            raw.append(dict(**row,y_res=q[i],**dict(zip('RLUD',design[i]))))
                            if i%25==24 or not supported[i+1] or not np.isfinite(exit_signal[i,d]):continue
                            assert k[i+1,2]==r[2]
                            route='H' if goal<=2 else 'V'
                            effect=g*exit_signal[i,d]/sd
                            delta=design[i+1]-design[i]
                            events.append(dict(**row,route=route,contrast=effect,
                               real=q[i+1]-q[i],H=delta[:2].mean(),V=delta[2:].mean(),fixed=0.))
    return pd.DataFrame(raw),pd.DataFrame(events)
def constants():
    # A perfect 30 s response with nonzero variation only on the tested bin.
    a=np.zeros((800,2));a[50:100]=1.
    np.testing.assert_allclose(retirement(a,50),1/30)
    for j in (0,100):
        a[:]=0;a[j:j+50]=1.
        np.testing.assert_allclose(retirement(a,50),-1/60)
    assert np.isnan(retirement(a[:-1],50)).all()

def coefficients(a):
    result=[];ranks=[]
    for p,d in a.groupby('person'):
        colsx=['R','L','U','D']
        x=d[colsx].values.copy()
        # y_res is named separately from column R (right target).
        y=d.y_res.values
        for pair in PAIRS:
            name=''.join(colsx[i] for i in pair)
            mse=np.mean((y-x[:,pair].mean(1))**2)
            ranks.append(dict(person=p,pair=name,mse=mse))
        groups=['visit','run','goal']
        z=d[colsx+['y_res']]-d.groupby(groups)[colsx+['y_res']].transform('mean')
        b,_,rank,s=np.linalg.lstsq(z[colsx].values,z.y_res.values,rcond=None)
        if rank<4:continue
        h,t=b[:2].sum(),b[2:].sum()
        result.append(dict(person=p,**dict(zip(colsx,b)),H_sum=h,V_sum=t,H_minus_V=h-t,total=h+t,condition=s.max()/s.min()))
    rank=pd.DataFrame(ranks).pivot(index='person',columns='pair',values='mse')
    return pd.DataFrame(result).set_index('person'),rank

def retirement_scores(ev):
    rows=[]
    for (person,route),d in ev.groupby(['person','route']):
        e=d.contrast.values
        if e@e==0:continue
        row={'person':person,'route':route,'count':len(e)}
        for kind in ('real','H','V','fixed'):
            r=d[kind].values
            row[kind+'_product']=np.mean(e*r)
            row[kind+'_cosine']=e@r/np.sqrt((e@e)*(r@r)) if r@r>0 else np.nan
        rows.append(row)
    r=pd.DataFrame(rows)
    a=r.pivot(index='person',columns='route')
    return r,a
def analyze(base,out,temporal=False):
    constants();performance=[];support=[];order=[];simulation=[]
    groups=[('V10-11',split()[1],[10,11])] if temporal else [('V5-7',range(1,63),[5,6,7]),('V8-9',split()[1],[8,9])]
    for group,people,visits in groups:
        raw,events=scan(base,people,visits)
        for (axis,window),d in raw.groupby(['axis','window']):
            tags=dict(cohort=group,axis=axis,window=window)
            fit,rank=coefficients(d)
            ev=events[(events.axis==axis)&(events.window==window)]
            rec,q=retirement_scores(ev)
            primary=group in ('V8-9','V10-11') and window=='prefix'
            count=rec.groupby('route')['count'].sum()
            support.append(dict(**tags,trials=len(d),people=d.person.nunique(),full_rank=len(fit),H_edges=count['H'],V_edges=count['V'],
                       both=int(q['real_cosine'].notna().all(axis=1).sum()),max_condition=fit.condition.max()))
            for col in fit:
                performance.append(dict(**tags,metric='coef_'+col,primary=primary and col=='H_minus_V',**describe(fit[col])))
            for pair in rank:
                x=rank[pair];r=rank.RL
                order.append(dict(**tags,pair=pair,mse=x.mean(),median=x.median(),wins=(x==rank.min(1)).sum(),
                                  relative_benefit_of_RL=(100*(x-r)/(x+r)).mean()))
            for metric in ('product','cosine'):
                for case in ['real','H','V','fixed']:
                    c=q[case+'_'+metric]
                    for label,x in [('H',c.H),('V',c.V),('H_minus_V',c.H-c.V)]:
                        x=x.dropna()
                        if len(x)<2:continue
                        if case=='real':
                            performance.append(dict(**tags,metric='retired_'+metric+'_'+label,primary=primary and metric=='cosine' and label in ['H','H_minus_V'],**describe(x)))
                        else:
                            simulation.append(dict(**tags,source=case,measure=metric,clock=label,n=len(x),mean=x.mean(),positive=int((x>0).sum())))
    out.mkdir(exist_ok=True,parents=True)
    a=pd.DataFrame(performance)
    assert a.primary.sum()==6
    a.loc[a.primary,'holm']=holm(a.loc[a.primary,'p'])
    a.to_csv(out/'estimates.csv',index=False)
    pd.DataFrame(support).to_csv(out/'support.csv',index=False)
    pd.DataFrame(order).to_csv(out/'pairs.csv',index=False)
    pd.DataFrame(simulation).to_csv(out/'simulation.csv',index=False)
    print(a[a.primary][['axis','metric','n','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
    print(a[(a.window=='prefix')&a.metric.isin(['coef_R','coef_L','coef_U','coef_D','retired_cosine_H','retired_cosine_V'])].pivot(index=['cohort','axis'],columns='metric',values='estimate').round(4).to_string())

if __name__=='__main__':analyze(Path(sys.argv[1]),Path(sys.argv[2]),'--temporal' in sys.argv[3:])
