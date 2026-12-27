"""Budget continuation for S520. Keep original witnesses and all constraints.

Iteration changes search order only. Read back and independently count
slots, symbols and all row marginals on every input, including the first run.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from ordered_calibration import OUT
from ordered_panels import solve
from rotation_decomposition import save
from typing_packets import digest
from fit_forecasts import load

EXTRA=BASE/'s520extra'


def more(j):
    with np.load(OUT/'tables'/f'case{j}.npz')as d:
        p,mask=d['display'],d['present'][0]
        assert not (d['table']>=0).any()
    for step in range(1,33):
        status,y=solve(p[mask],28,abs(j)*13+520+step*100000)
        if y is not None:
            plan=np.full_like(p,-1)
            plan[mask]=y
            save(EXTRA/f'case{j}.npz',table=plan[None])
            return dict(schedule=j,status=status,step=step)
        if status=='INFEASIBLE':break
    return dict(schedule=j,status=status,step=step)


def independent(p,masks,b,real):
    """Direct counts with integer arithmetic and plain Python sets."""
    n,m=p.shape
    assert p.shape==(55,14)
    assert len(masks)==len(b)==(1 if real else 11)
    if not real:assert all(sum(x)==10 for x in masks.T.tolist())
    worst=[29,0,55,0]
    for mask,table in zip(masks,b):
        assert sum(mask)==50
        for present,row,prompt in zip(mask,p,table):
            if present:assert sorted(row)==sorted(prompt)and len(set(prompt))==14
            else:assert all(v==-1 for v in prompt)
        count=np.bincount(p[mask].ravel(),minlength=28)
        for draw in table.T:
            d=[0]*28;slots=[0]*14
            for on,row,prompt in zip(mask,p.tolist(),draw):
                if not on:continue
                d[prompt]+=1;slots[row.index(prompt)]+=1
            assert all(abs(m*q-v)<m for q,v in zip(d,count))
            assert min(d)==1 and max(d)<=(3 if real else 2)
            assert min(slots)==3 and max(slots)==4
            worst=[min(worst[0],min(d)),max(worst[1],max(d)),min(worst[2],min(slots)),max(worst[3],max(slots))]
    return worst


def run():
    assert digest(list((OUT/'tables').glob('*.npz')))==pd.read_csv(ROOT/'results/S520/seal.csv').iloc[0].to_dict()
    t=pd.read_csv(OUT/'verification.csv.gz')
    ix=t.loc[t.status=='UNKNOWN','schedule'].to_list()
    assert len(ix)==3 and min(ix)>=0
    EXTRA.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3)as pool:r=pd.DataFrame(list(pool.map(more,ix)))
    r.to_csv(EXTRA/'continuation.csv',index=False)
    reports=[]
    for j in t.schedule.unique():
        with np.load(OUT/'tables'/f'case{j}.npz')as f:
            p=f['display'];a=f['present'];b=f['table']
        if j>=0:
            np.testing.assert_array_equal(p,load('display',j)['code'].reshape(55,14))
            np.testing.assert_array_equal(a[0],load('answers',j)['target'].reshape(55,14).any(1))
        if j in ix and (EXTRA/f'case{j}.npz').exists():
            with np.load(EXTRA/f'case{j}.npz')as f:b=f['table']
        solved=(b[a]>=0).all()
        c=independent(p,a,b,j>=0) if solved else [np.nan]*4
        reports.append(dict(source='frozen_order' if j>=0 else 'prospective',
                solves=solved,patterns=len(a),first=int(j not in ix),draws=int(solved)*len(a)*14,
                min_symbol=c[0],max_symbol=c[1],min_slot=c[2],max_slot=c[3]))
    g=pd.DataFrame(reports).groupby('source').agg(schedules=('first','size'),initial=('first','sum'),verified=('solves','sum'),
            patterns=('patterns','sum'),draws=('draws','sum'),min_symbol=('min_symbol','min'),
            max_symbol=('max_symbol','max'),min_slot=('min_slot','min'),max_slot=('max_slot','max')).reset_index()
    tab(520,'recheck',g);print(g.to_string(index=False))
    print(r.groupby('status').step.describe())


if __name__=='__main__':run()
