"""S520. Every ordered panel, all candidate assignments, no EEG relabeling."""
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import numpy as np
import pandas as pd
from first_order import BASE,tab
from priority_assignment import select
from fit_forecasts import load
from calibration_design import evaluate
from ordered_panels import candidate,solve,certify,verify_book
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s520out'


def run_one(j):
    real=j>=0
    if real:
        p=load('display',j)['code'].reshape(55,14).astype(int)
        presence=load('answers',j)['target'].reshape(55,14).any(1)[None]
    else:
        p,presence=candidate(np.random.default_rng([520,1,-j]))
    rows=[];book=np.full((len(presence),55,14),-1,int)
    assert presence.sum(1).min()==presence.sum(1).max()==50
    for g,ok in enumerate(presence):
        t=monotonic()
        source='frozen_order' if real else 'prospective'
        method,y=solve(p[ok],28,abs(j)*13+g+520)
        row=dict(schedule=j,pattern=g,source=source,status=method,seconds=monotonic()-t)
        if y is None:
            rows.append(row);continue
        book[g,ok]=y
        d,c,v=certify(p[ok],y,28)
        assert d.min()>=14 and v.min()==3 and v.max()==4
        if not real:assert d.min()>=22 and d.max()<=28 and c.min()==1 and c.max()==2
        res=evaluate(p,ok,book[g],False)
        rows.append({**row,**res})
    success=np.all(book[presence]>=0)
    if success and not real:
        verify_book(p,presence,book,28)
        # Absolute ranks indexed by visible position, across 154 draws.
        counts=(p[None,:,:,None]==book[:,:,None,:]).sum(axis=(0,3))
        assert (counts==10).all()
    save(OUT/'tables'/f'case{j}.npz',display=p,present=presence,table=book)
    return rows


def run():
    x=select();idx=list(x[x.default].index)+list(range(-1,-33,-1))
    records=[]
    with ProcessPoolExecutor(3)as pool:
        for i,rows in enumerate(pool.map(run_one,idx),1):
            records.extend(rows)
            if i%8==0:print(i,len(records),flush=True)
    t=pd.DataFrame(records)
    t['witness']=t.status.isin(['joint','residual'])
    t.to_csv(OUT/'verification.csv.gz',index=False)
    tab(520,'seal',[digest(list((OUT/'tables').glob('*.npz')))])
    tab(520,'status',t.groupby(['source','status']).size().reset_index(name='patterns'))
    z=t.groupby('source').agg(cases=('schedule','nunique'),patterns=('status','size'),
            solved=('witness','sum'),assignments=('columns','sum'),marked=('issues','sum'),
            min_occur=('min_display','min'),max_occur=('max_display','max'),
            min_requested=('smallest_load','min'),max_requested=('largest_load','max'),
            min_slot=('time_min','min'),max_slot=('time_max','max'),max_error=('error','max')).reset_index()
    z['all_patterns']=z.source.map(t.groupby(['source','schedule']).witness.all().groupby(level=0).sum())
    tab(520,'ordered',z)
    print(z.to_string(index=False))
    print(t.groupby('source').seconds.describe())


if __name__=='__main__':run()
