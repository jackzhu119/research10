"""S646. Header-ordered S633, S634 carry, S635 previous and S643 cross-checks."""
import numpy as np,pandas as pd
from shu_chronology import order,seal,saved,key,TS,PEOPLE,BASE,ROOT,read,tab
from shu_readout import outcome,success
from rest_compare import assess,holm
from visit_match import weights,estimate,crossed

OUT=BASE/'s646results'
EPS=1.e-11


def readout(g,i):
    cases=[];personal=[];schedule=[]
    q=order(g,i)
    if not q['chronological']:return [],[],[]
    with np.load(saved(g,i),allow_pickle=False)as z:
        assert np.array_equal(z['order'],q['order'])
        assert np.array_equal(z['pairs'],np.asarray(q['forward'],int).reshape(-1,3))
        for t,(a,b,c)in enumerate(q['forward']):
            prior=key(g,i,a+1);k=key(g,i,b+1)
            y,eligible,_=outcome(k)
            v=read(k);past=read(prior)
            base=dict(panel=g,person=i,slot=t,dates=int(c))
            for h in ('intact','masked'):
                sig=v[h+'_task']
                earlier=z[f'{t}_{h}']
                np.testing.assert_allclose(earlier,sig-past[h+'_first'][:,None],rtol=0,atol=EPS)
                current=sig-v[h+'_first'][:,None]
                for method,x in [('previous',earlier),('current',current),('zero',sig)]:
                    cases.append(dict(**base,head=h,method=method,**success(y,eligible,x)))
            for method,x in [('current',v['own']),('previous',z[f'{t}_carry']),('shape',z[f'{t}_spatial'])]:
                target=v['teacher']>0
                personal.append(dict(**base,method=method,agree=((x>0)==target).mean(),**success(y,eligible,x)))
            with np.load(TS/'truth'/(k+'.npz'))as r:
                test=np.isin(r['labels'],[1,2])
                block=r['entire_block'][test];rank=r['rank'][test]
                valid=r['complete_block'][test]
                p=z[f'{t}_order'][block,rank]*valid
                assert p.shape==y.shape
            points=np.where(p==0,.5,(p>0)==y)
            schedule.append(dict(**base,usable=(p!=0).mean(),events=len(y),hits=points.sum(),
                 accuracy=points.mean(),eeg=((v['intact_task'][0]>v['intact_first'][0])==y).mean()))
    return cases,personal,schedule


def comparison(df,primary):
    rows=[];tests=[]
    metrics=['opposite','same','all','ba','lower']
    by=['panel']+(['head']if primary else[])
    if not primary:metrics+=['agree']
    for mode,z in [('across_dates',df[df.dates==1]),('adjacent',df)]:
        for desc,u in z.groupby(by):
            vals=dict(zip(by,desc))
            means=u.groupby(['person','method'],as_index=False)[metrics].mean()
            a={h:t.set_index('person')for h,t in means.groupby('method')}
            for k,q in a.items():
                if k=='current':continue
                assert a['current'].index.equals(q.index)
                for m in metrics:
                    r=a['current'][m];v=q[m]
                    stats=assess((r-v).values,646)
                    rec=dict(**vals,scope=mode,reference=k,measure=m,visits=len(u[u.method==k]),
                             current=r.mean(),control=v.mean(),**stats)
                    if primary and mode=='across_dates'and vals['panel']==2 and m=='opposite':tests.append(rec)
                    else:rec.pop('p_sign')
                    rows.append(rec)
    if primary:
        assert len(tests)==4
        for r,pv in zip(tests,holm([m['p_sign']for m in tests])):r['holm']=pv
        tab(646,'primary',tests)
        print(pd.DataFrame(tests)[['head','reference','n','visits','current','control','mean','lo','hi','holm']].round(6).to_string(index=False))
    tab(646,'calibration'if primary else'carry',rows)


def reorder(raw,ok,orderings):
    """Map both recipient and donor ordinal axes to recording time."""
    size=len(ok)
    raw=np.asarray(raw)
    if raw.ndim!=4 or raw.shape[0]!=raw.shape[1]or raw.shape[2]!=raw.shape[3]:
        raise ValueError('Invalid shape')
    if len(set(ok))!=size or min(ok)<0 or max(ok)>=len(raw):
        raise ValueError('Invalid series')
    ordering=np.asarray(orderings)
    if ordering.shape!=(size,raw.shape[2])or not np.all(np.sort(ordering,axis=1)==np.arange(raw.shape[2])):
        raise ValueError('Expected one permutation per person')
    z=raw[np.ix_(ok,ok)]
    ids=np.arange(size)
    b=z[ids[:,None,None,None],ids[None,:,None,None],
        ordering[:,None,:,None],ordering[None,:,None,:]]
    assert b.shape==z.shape
    return b


def matching():
    # A time-order permutation must be applied to both the subject and donor
    # axes. A same-person visit still receives exactly the same own baseline.
    with np.load(BASE/'s643cases/shu.npz')as u:
        raw=u['table'][0,0]
    n=len(raw)
    good=np.array([order(2,i+2)['chronological']for i in range(n)])
    ok=np.where(good)[0]
    orderings=np.array([order(2,i+2)['order']for i in ok])
    index=np.ix_(ok,ok)
    size=len(ok)
    if size<2:raise ValueError('Too few people for temporal comparison')
    x=raw[index]
    b=reorder(raw,ok,orderings)
    levels=pd.read_csv(ROOT/'results/S646/primary.csv')
    series=levels.query("head=='masked' and reference=='previous'").iloc[0]
    forward=[]
    for ix,i in enumerate(ok):
        use=[v+1 for v,(_,_,c)in enumerate(order(2,i+2)['forward'])if c]
        if use:forward.append([b[ix,ix,use,use].mean(),b[ix,ix,use,np.array(use)-1].mean()])
    assert len(forward)==series['n']
    np.testing.assert_allclose(np.mean(forward,axis=0),[series.current,series.control],rtol=0,atol=EPS)
    a,p=weights(size,[643,1])
    summary=[]
    stored=pd.read_csv(ROOT/'results/S643/contrasts.csv')
    saved=stored[(stored.study=='shu')&(stored.sites=='six')&(stored.metric=='opposite')].set_index('contrast')
    for label,z in [('numbered',x),('file_time',b)]:
        for name,t in crossed(z).items():
            stats=estimate(t,a,p)
            if label=='numbered'and size==n:
                for h in ['own','peer','effect','lo','hi','p']:
                    np.testing.assert_allclose(saved.loc[name,h],stats[h],atol=EPS,rtol=0)
            if label=='file_time':
                np.testing.assert_allclose(t.diagonal(),crossed(x)[name].diagonal(),atol=EPS,rtol=0)
            summary.append(dict(label=label,contrast=name,people=size,**stats))
    tab(646,'matching',summary)


def score():
    seal()
    OUT.mkdir(exist_ok=True)
    data=[];loss=[];stimulus=[]
    for g,n in PEOPLE.items():
        for i in range(2,n+1):
            d,h,s=readout(g,i)
            data.extend(d);loss.extend(h);stimulus.extend(s)
    primary,states,order_rows=map(pd.DataFrame,[data,loss,stimulus])
    for name,f in [('rest',primary),('loss',states),('prior',order_rows)]:
        f.to_csv(OUT/(name+'.csv'),index=False)
    comparison(primary,True);comparison(states,False)
    result=[]
    for label,x in [('across_dates',order_rows[order_rows.dates==1]),('adjacent',order_rows)]:
        for g,v in x.groupby('panel'):
            r=v.groupby('person').mean(numeric_only=True)
            result.append(dict(panel=g,scope=label,n=len(r),visits=len(v),events=v.events.sum(),
                  hits=v.hits.sum(),usable=r.usable.mean(),schedule=r.accuracy.mean(),eeg=r.eeg.mean()))
    tab(646,'schedule',result)
    matching()


if __name__=='__main__':score()
