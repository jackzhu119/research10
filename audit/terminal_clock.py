"""S760. Sealed, answer-free stimulus masks on native hardware clocks."""
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
import external_alert as kb
import panel_clock as panel
from typing_packets import digest
from rotation_decomposition import save
from stop_clock import clocks,VIEWS

OUT=BASE/'s760plans'
PANELS='JHMK'
CAP={'J':73,'H':169,'I':121}


def jobs(g):
    if g in 'JHI':return panel.rows(g)
    sets=[]
    for (k,i,v,c),d in kb.tasks():
        if g!=k:continue
        for phase,records in d.items():
            for a in records:
                sets.append(dict(panel=g,person=i,session=v,condition=c,phase=phase,record=a,index=len(sets)))
    return sets


def source(r):
    g=r['panel']
    if g in 'JHI':
        m=panel.inputs(r)
        clock=panel.frame(r)[['first','last','end']]
    else:
        group,j,h=r['record']
        with np.load(kb.VIEW/group/f'{j:03d}-s.npz')as a:m=dict(a)
        clock=pd.read_csv(kb.TRACE/group/f'{j:03d}.csv',usecols=['start','last','end']).rename(columns={'start':'first'})
    assert m['rate']==256
    d=m['mask'];t=m['tick'].astype(int);idx=m['trial']
    assert np.all(idx>=0)and (np.diff(idx)>=0).all()
    for row in clock.itertuples():
        sel=idx==row.Index
        u=t[sel]
        assert u[0]==row.first and u[-1]==row.last
        yield d[sel],u,int(row.end)


def name(a,out=OUT):
    return out/(a['panel']+'-'+str(a['index']).zfill(4)+'.npz')


def entry(r):
    planned=[];evidence=[]
    for m,t,end in source(r):
        k,z,p=clocks(m,t,end,256)
        other=np.flatnonzero(t+208<=end)
        np.testing.assert_allclose(p.sum(1),1.,rtol=0,atol=1.e-13)
        width=int(m[k].sum())if k>=0 else m.shape[1]
        planned.append((k,z,p,len(m),width))
        evidence.append(dict(panel=r['panel'],condition=r['condition'],phase=r['phase'],
                actions=1,flashes=len(t),short=int(k<0),slack=end-t[-1],
                max_step=int(np.diff(t).max())if len(t)>1 else 0,
                min_step=int(np.diff(t).min())if len(t)>1 else 0,
                depth=len(t)-k if k>=0 else -1,
                hardware_difference=int((other[-1]if len(other)else -1)!=k)))
    k,z,p,n,w=map(np.stack,zip(*planned))
    save(name(r),k=k,member=z,vote=p,length=n,width=w,views=VIEWS)
    return evidence


def snapshot(g):
    return digest([name(a)for a in jobs(g)])


def check(groups=PANELS):
    for g in groups:
        if g in 'JHI':panel.verify(g)
        else:
            item=kb.input_hash(g)
            assert item==pd.read_csv(ROOT/'results/S749/inputs.csv').set_index('panel').loc[[g]].reset_index().iloc[0].to_dict()


def run(groups=PANELS,num=760):
    check(groups)
    tasks=sum((jobs(g)for g in groups),[])
    with ProcessPoolExecutor(3)as pool:d=pd.DataFrame([v for u in pool.map(entry,tasks)for v in u])
    z=d.groupby(['panel','phase','condition']).agg(dict(actions='sum',flashes='sum',short='sum',
            min_step='min',max_step='max',slack=['min','max'],depth=['min','max'],hardware_difference='sum'))
    z.columns=['actions','flashes','short','min_step','max_step','min_slack','max_slack',
               'min_depth','max_depth','hardware_difference']
    z=z.reset_index()
    if num==760:assert z.loc[z.phase=='Test','actions'].sum()==5478
    tab(num,'timing',z.to_dict('records'))
    tab(num,'seal',[dict(**snapshot(g),panel=g)for g in groups])
    print(z.to_string(index=False))


if __name__=='__main__':run()
