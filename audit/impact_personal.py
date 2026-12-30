"""S655. Expose current task answers only after scoring the frozen inputs.
A past recording may also serve as the outcome of the preceding interval.
"""
import numpy as np,pandas as pd
from impact_value import stats,finish
from impact_inputs import SETS,BASE,B,ALL,LATE,TS,VIEWS,roster,target,tab,save,check_seal
from personal_quiet import hand_stats,warning
from rest_compare import auc


def adjacent(k):
    if k.startswith("C2-"):
        with np.load(TS/'truth'/(k+'.npz'))as z:return z['can']
    with np.load(VIEWS/'inputs'/(k+'.npz'))as z:
        if 'run'in z.files:return np.diff(z['run'])==0
        return np.diff(z['ordinal'])==1


def metric(y,s,can):
    p=s>0
    m=hand_stats(y,p);m['auc']=auc(y,s)
    ix=can&(np.diff(y)!=0)
    if not ix.any():raise ValueError('Missing opposing pair')
    ok=(p==y)
    a=(ok[:-1]&ok[1:])[ix].mean()
    b=(~ok[:-1]&~ok[1:])[ix].mean()
    out=(np.diff(p)!=0)[ix].mean()
    assert abs(a+b-out)<1.e-12
    assert abs(m['ba']-abs(m['gap'])/2-m['lower'])<1.e-12
    m.update(both_right=a,both_wrong=b,signed=a-b,switch=out,abs_gap=abs(m['gap']))
    return m


def evaluate(z,y,can,start):
    if start not in (0,20):raise ValueError()
    at=slice(start,None);q=y[at]
    data={}
    for method in ['raw','absolute','change','aligned']+(['delayed']if start else []):
        v=z[method]if method=='delayed'else z[method][at]
        a=metric(q,v,can[at])
        ref=z['raw'][at]
        a.update(flip=np.mean((v>0)!=(ref>0)),corrected=np.mean(((v>0)==q)&((ref>0)!=q)),
                 broken=np.mean(((v>0)!=q)&((ref>0)==q)))
        if method in ('absolute','change','delayed'):
            assert a['auc']==data['raw_auc']
            np.testing.assert_allclose(v,ref-(z['raw'][:20].mean()if method=='delayed'else z['state_'+method]),atol=1.e-12)
        data.update({method+'_'+k:f for k,f in a.items()})
    for label,score in [('absolute',z['state_absolute']),('change',z['state_change']),
                         ('vote20',np.sum(z['state_after']>0)-10),
                         ('delta_vote',int(np.sum(z['state_after']>0))-int(np.sum(z['state_before']>0)))]:
        w=warning(data['raw_gap'],np.sign(score))
        data.update({label+'_'+k:f for k,f in w.items()})
    if start:
        w=warning(data['raw_gap'],np.sign(z['raw'][:20].mean()))
        data.update({'delayed_'+k:f for k,f in w.items()})
    return data


def aggregate(panel,grouped,start,seed=655):
    arr=[]
    for bundle in grouped:
        if not bundle:raise ValueError("No eligible visit for person")
        arr.append(pd.DataFrame([evaluate(z,y,c,start)for z,y,c in bundle]).mean())
    s=pd.DataFrame(arr)
    assert np.isfinite(s.values).all()
    info=dict(panel=panel,window='tail'if start else'full',people=len(s),updates=sum(map(len,grouped)),
              events=sum(len(y)-start for b in grouped for z,y,c in b))
    levels=[]
    for method in ['raw','absolute','change','aligned']+(['delayed']if start else []):
        row={k.removeprefix(method+'_'):s[k].mean()for k in s if k.startswith(method+'_')}
        levels.append(dict(**info,method=method,**row))
    forecast=[]
    for method in ['change','absolute','vote20','delta_vote']+(['delayed']if start else []):
        a=stats(s[method+'_gain'],seed)
        forecast.append(dict(**info,method=method,hit=s[method+'_hit'].mean(),gain=a['mean'],
                             low=a['lo'],high=a['hi'],regret=s[method+'_regret'].mean()))
    comp=[]
    for endpoint,ref in [('gain','random'),('lower','raw'),('lower','aligned'),('ba','raw')]:
        baseline=0. if ref=='random'else s[ref+'_'+endpoint]
        control=float(np.mean(baseline))
        v=s['change_'+endpoint]
        comp.append(dict(**info,metric=endpoint,method='change',reference=ref,ours=v.mean(),
                         control=control,**stats(v-baseline,seed)))
    risk=[]
    for method in ['absolute','change','aligned']+(['delayed']if start else []):
        for endpoint in ['lower','ba','signed']:
            delta=s[method+'_'+endpoint]-s['raw_'+endpoint]
            q=stats(delta,seed)
            risk.append(dict(**info,method=method,metric=endpoint,**{k:v for k,v in q.items()if k!='p_sign'},
                    worst=delta.min(),best=delta.max(),q10=delta.quantile(.1),q90=delta.quantile(.9)))
    save(BASE/f's{seed}value'/f'{panel}_{start}.npz',metrics=s.values,names=s.columns.to_numpy(dtype='U'))
    return levels,forecast,comp,risk


def panel_data(panel):
    check_seal(655,panel)
    data=[]
    for keys,valid in roster(panel.removesuffix('_late')):
        b=[]
        for k,ok in zip(keys[1:],valid):
            if not ok:continue
            with np.load(B/panel/(k+'.npz'))as z:s=dict(z)
            b.append((s,target(k),adjacent(k)))
        data.append(b)
    return data


if __name__=='__main__':
    res=[];alert=[];pri=[];risk=[];other=[]
    for panel in ALL+[LATE]:
        data=panel_data(panel)
        for start in [0,20]:
            r,w,c,t=aggregate(panel,data,start)
            res.extend(r);alert.extend(w);risk.extend(t)
            if panel in SETS and start==0:pri.extend(c)
            else:other.extend([{k:v for k,v in e.items()if k!='p_sign'}for e in c])
    assert len(pri)==8
    finish(655,pri)
    for k,v in [('performance',res),('forecast',alert),('secondary',other),('risk',risk)]:
        tab(655,k,v)
