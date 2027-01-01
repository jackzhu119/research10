"""S785-6. Unchanged clinical readout at the achieved hardware cadence."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import os,sys
import numpy as np,pandas as pd
from clinical_train import keys,native,CAL,BASE,ROOT,tab,digest
from posterior_edf import RAW,sha
from device_panels import parse_edf,eeg_view,save
from panel_clock import features,train,margin
from terminal_access import coefficients,METHODS,BUDGET,split_max,attach
from stop_clock import clocks,VIEWS

PLAN=BASE/'s785plans'
READ=BASE/'s785read'
NUM={'F':785,'N':786}
ARMS={'F':['Dyn','DynBigram','Static'],'N':['Dry','Wet']}


def roster(g):
    dd=defaultdict(lambda:defaultdict(list))
    for phase,ll in enumerate([keys(g),native(g)]):
        for j,(p,h)in enumerate(ll):
            _,u,i,v,l,c,_=p.split('/')
            assert u=='Study'+g and l==['Train','Test'][phase]
            if phase:assert c in ARMS[g]
            d=int(i.split('_')[-1]),int(v[2:]),c if g=='N'else 'all'
            dd[d][phase].append((g,j,p,h,c,phase))
    all_jobs=[]
    for (i,v,c),z in sorted(dd.items()):
        assert len(z[0])==(3 if g=='F'else 5)
        assert len(z[1])==(6 if g=='F'else 5)
        all_jobs.append((g,i,v,c,z[0],z[1]))
    return all_jobs


def path(g,j):return PLAN/g/f'{j:04}.npz'


def seal(g):return digest([path(g,j)for j,r in enumerate(native(g))])


def read(item):
    g,j,p,h,c,held=item
    raw=(RAW if held else CAL)/p
    blob=raw.read_bytes()
    assert sha(blob)==h
    dates=[];signal,obs,y=parse_edf(blob,dates)
    keep=y['events']>0
    r=pd.DataFrame(dates)[keep].reset_index(drop=True)
    idx=obs['trial'];t=obs['tick'].astype(int)
    assert idx.min()>=0 and keep.any()
    u=(keep.cumsum()-1)[idx]
    x=eeg_view(signal,obs)
    assert x['supported'].all()and obs['rate']==256
    a,e=features(x['x']);m=obs['mask'].astype(int)
    assert m.shape==(len(a),36)
    np.testing.assert_array_equal(r.exposures,np.bincount(u))
    phase=r.end.to_numpy()
    display=r.display_at.to_numpy()
    stop=np.where((display>=0)&(display<phase),display,phase)
    ok=t+154<=stop[u]
    assert (np.diff(ok.astype(int))[np.diff(u)==0]<=0).all()
    result=dict(x=a,t=t,m=m,j=u,keep=ok,end=phase,stop=stop)
    # Test roles and device choices never become features or stored predictions.
    if not held:
        assert (y['status'][keep]=='usable').all()
        np.testing.assert_array_equal(y['flags'],m[np.arange(len(t)),y['cue'][idx]])
        result['role']=y['flags'].astype(int)
    return result


def one(task):
    (g,i,v,c,tr,te),beta=task
    base=[read(x)for x in tr];model=train(base)
    tot=sum(b['keep'].sum()for b in base)
    rows=[]
    for r in te:
        g,k,_,_,c,_=r
        a=read(r);q=margin(model,a['x'])
        assert a['end'].shape==a['stop'].shape
        scores=[];mask=[];b=[];h=[];n=[];ticks=[];counts=[];states=[]
        for j,(end,stop)in enumerate(zip(a['end'],a['stop'])):
            sel=a['j']==j
            t=a['t'][sel];m=a['m'][sel];w=q[sel];ok=a['keep'][sel];length=len(t)
            assert (ok[:3]).all() and ok.sum()>=3 and (np.diff(t)>0).all()
            pos,z,p=clocks(m,t,int(end),256)
            assert pos>=0
            ix=np.flatnonzero(t+208<=end)[-1]
            assert ix==pos
            wfinal=w[ok]@m[ok]
            np.testing.assert_allclose(wfinal,np.sum(m[ok]*w[ok,None],0),rtol=0,atol=1.e-10)
            scores.append(np.stack([w[:3]@m[:3],wfinal]))
            mask.append(z);b.append(p);h.append(pos);n.append(length);ticks.append(t-t[0])
            counts.append(ok.sum())
            now=t[2]+154
            assert now<end
            states.append(dict(panel=g,person=i,visit=v,condition=c,file=k,action=j,
                train_rows=int(tot),flashes=length,retained=ok.sum(),width=int(m[pos].sum()),
                horizon=int(end-t[0]),gap=int(end-stop),position=pos,depth=length-pos,
                early=int(now-t[0]),unseen=int(t[pos]>now),step_min=int(np.diff(t).min()),
                step_max=int(np.diff(t).max()),slack=int(end-t[-1])))
        code=np.stack(mask);w=np.stack(scores).transpose(1,0,2)
        out=np.stack([np.stack([split_max(t)]+[split_max(attach(t,code[:,idx],beta))
                for idx in [3,2,0]])for t in w])
        save(path(g,k),trial=a['j'],masks=a['m'].astype(np.uint8),margins=q,ticks=np.concatenate(ticks),
             usable=a['keep'],end=a['end']-a['t'][np.r_[True,np.diff(a['j'])>0]],
             eligible=h,length=n,counts=counts,views=VIEWS,member=code,offer=np.stack(b),
             w=w,prob=out,coefficient=beta,methods=METHODS,budget=BUDGET)
        rows+=states
    return rows


def main():
    for g in 'FN':
        cohort=NUM[g]
        assert digest([CAL/p for p,h in keys(g)])==pd.read_csv(ROOT/f'results/S{cohort}/calibration.csv').iloc[0].to_dict()
        weights,_=coefficients(g)
        assert abs(weights[g]-2.02424701677)<1.e-10
        tasks=roster(g);assert len(tasks)==(30 if g=='F'else 16)
        assert len({i for _,i,*_ in tasks})==(10 if g=='F'else 8)
        with ProcessPoolExecutor(3)as pool:
            data=pd.DataFrame([r for a in pool.map(one,[(k,weights[g])for k in tasks])for r in a])
        assert len(data)==(1079 if g=='F'else 480)
        f=PLAN/(g+'.csv')
        data.to_csv(f,index=False)
        info=data.groupby(['panel','condition'],as_index=False).agg(
          people=('person','nunique'),files=('file','nunique'),commands=('file','size'),
          flashes=('flashes','sum'),supports=('retained','sum'),shortest=('flashes','min'),
          longest=('flashes','max'),earliest=('early','min'),latest=('early','max'),
          min_step=('step_min','min'),max_step=('step_max','max'),min_slack=('slack','min'),
          max_slack=('slack','max'),min_depth=('depth','min'),max_depth=('depth','max'),
          unseen=('unseen','sum'),max_gap=('gap','max'))
        info['beta']=weights[g]
        tab(cohort,'plan',info.to_dict('records'))
        tab(cohort,'seal',[dict(meta=digest([f])['sha256'],**seal(g))])
        print(info.to_string(index=False),flush=True)


if __name__=='__main__':main()
