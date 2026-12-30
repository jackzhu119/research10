"""S646. Do not equate the numbered visit with a chronological predecessor.
The ledger with BDF timestamps remains private. There is no test-label API
in the chronological pairing or calibration logic. The separate schedule
control is allowed to read the preceding visit's stimulus order.
"""
from datetime import datetime,timedelta
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sys,json
import numpy as np,pandas as pd
from shu_predict import (keys,key,PEOPLE,EV,TS,BASE,ROOT,data,read,save,aggregate,seal as baseline_seal,
                       load_head,Replay,subset,measured,MOTOR,tab)
from shu_schedule import matrix

HOME=BASE/'s646carry'
FORMAT='%d.%m.%y%H.%M.%S'


def timeline(signal,events,secs):
    if len(signal)!=3 or len(events)!=3 or len(secs)!=3 or min(secs)<=0:
        raise ValueError('Expected three visits of positive duration')
    def rank(xs):
        ids=sorted(range(3),key=xs.__getitem__)
        return ids,all(xs[i]+timedelta(seconds=int(secs[i]))<xs[j]for i,j in zip(ids,ids[1:]))
    order,a=rank(signal)
    event_order,b=rank(events)
    agree=order==event_order
    ok=bool(a and b and agree)
    later=[int(signal[j-1]+timedelta(seconds=secs[j-1])<signal[j])for j in (1,2)]
    records=[(i,j,signal[j].date()!=signal[i].date()and events[j].date()!=events[i].date())
              for i,j in zip(order,order[1:])]if ok else []
    return dict(order=order,peers=event_order,chronological=ok,agree=int(agree),signal_ok=int(a),event_ok=int(b),
               ordinal_forward=sum(later),same_numbering=int(order==[0,1,2]),reversed=int(order==[2,1,0]),
               dates=len({d.date()for d in signal}),forward=records,
               clock_gap=max(abs((x-y).total_seconds())for x,y in zip(signal,events)))


@lru_cache(90)
def order(g,i):
    signal=[];event=[];length=[]
    for v in (1,2,3):
        k=key(g,i,v);u=json.loads((TS/'meta'/(k+'.json')).read_text())
        signal.append(datetime.strptime(u['time'],FORMAT))
        with (EV/(k+'.bdf')).open('rb')as f:t=f.read(184)[168:184].decode('ascii')
        event.append(datetime.strptime(t,FORMAT))
        length.append(int(u['secs']))
    return timeline(signal,event,length)


def saved(g,i):
    return HOME/f'C{g}-{i:03d}.npz'


def predict(job):
    g,i=job
    z=order(g,i)
    head=load_head(7)
    results={'order':np.array(z['order']),'pairs':np.array(z['forward'],dtype='i8').reshape(-1,3)}
    for r,(a,b,newdate)in enumerate(z['forward']):
        current=key(g,i,b+1);last=key(g,i,a+1)
        u=read(current);v=read(last);x=data(current)
        prev=Replay.prepare(head,data(last)['first'],rest_ready=True)
        reference=np.concatenate([x['first'],x['task']])
        outcomes=[];shapes=[]
        for site in MOTOR:
            p=subset(MOTOR,[s for s in MOTOR if s!=site])
            reduced=measured(reference,p)
            margin=prev.activate(site).predict(reduced)
            outcomes.append(margin[20:])
            shapes.append(margin[20:]-margin[:20].mean()+u['mean'])
        if b==a+1:
            np.testing.assert_allclose(outcomes,u['previous'],atol=1.e-11,rtol=0)
            np.testing.assert_allclose(shapes,u['past_shape'],atol=1.e-11,rtol=0)
        results[f'{r}_carry']=np.stack(outcomes)
        results[f'{r}_spatial']=np.stack(shapes)
        results[f'{r}_order']=matrix(last,g)
        for h in ['intact','masked']:
            results[f'{r}_{h}']=u[h+'_task']-v[h+'_first'][:,None]
    save(saved(g,i),**results)
    return int(z['chronological'])


def forecast(g):
    jobs=[(g,i)for i in range(1,PEOPLE[g]+1)]
    with ProcessPoolExecutor(2)as p:valid=list(p.map(predict,jobs))
    print(g,len(valid),sum(valid),flush=True)


def audit():
    rows=[]
    for g,n in PEOPLE.items():
        for group,cohort in [('held',range(2,n+1)),('pilot',[1])]:
            q=[order(g,i)for i in cohort]
            pairs=[r for j in q for r in j['forward']]
            rows.append(dict(panel=g,group=group,persons=len(q),valid=sum(z['chronological']for z in q),
              order_agreement=sum(z['agree']for z in q),overlap_signal=sum(1-z['signal_ok']for z in q),
              overlap_event=sum(1-z['event_ok']for z in q),max_abs_seconds=max(z['clock_gap']for z in q),
              same_order=sum(z['same_numbering']for z in q),reversed=sum(z['reversed']for z in q),
              numbered_forward=sum(z['ordinal_forward']for z in q),
              numbered_people=sum(z['ordinal_forward']>0 for z in q),
              dates3=sum(z['dates']==3 for z in q),
              adjacent=len(pairs),different_dates=sum(int(t)for i,j,t in pairs),
              date_people=sum(any(t for i,j,t in z['forward'])for z in q)))
    tab(646,'clocks',rows)


def seal(write=False):
    ledger=[]
    for g,n in PEOPLE.items():
        for field,sources in [('prediction',[saved(g,i)for i in range(1,n+1)]),
                              ('header',[TS/'meta'/(k+'.json')for k in keys(g)]),
                              ('event',[EV/(k+'.bdf')for k in keys(g)])]:
            ledger.append(dict(panel=g,field=field,**aggregate(sources)))
    if write:
        audit()
        tab(646,'seal',ledger)
    else:
        baseline_seal()
        assert ledger==pd.read_csv(ROOT/'results/S646/seal.csv').to_dict(orient='records')


if __name__=='__main__':
    if sys.argv[1]=='seal':seal(True)
    else:forecast(int(sys.argv[1]))
