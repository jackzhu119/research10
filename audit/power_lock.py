"""S665/666 pre-outcome forecasts. Reference labels: earliest visit only."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np,pandas as pd
from session_long import (BASE,L,PANELS,episodes,PROJ,aggregate,save,target,ROOT,tab,measured,MOTOR)
from power_state import Fitted,PowerState,HEADS,powers,Conditional
from rest_mdm import interpolate

FORECAST=BASE/'s665forecast'
FAULT=BASE/'s666scores'
METHODS=['conditional','mean','spline','refit']
CHECKS=['conditional','mean','spline','refit','direct_power','direct_action','unpacked']
STORAGE=['quiet_after','delta','earlier','vote_change','vote_now']


def load(session):
    with np.load(L/(session+'.npz'))as f:
        assert f['sites'].tolist()==MOTOR and f['timing'].tolist()==[500,2500]
        return {k:f[k]for k in ['quiet','x','direct']}


def filenames(folder,panel):
    return [folder/(session+'.npz')for _,session in episodes(panel)]


def inspect(panel,s):
    src=pd.read_csv(ROOT/f'results/S{s}/seal.csv').set_index('panel').loc[panel]
    if s==664:files=[L/(k+'.npz')for t in episodes(panel)for k in t]
    else:files=filenames({665:FORECAST,666:FAULT}[s],panel)
    assert aggregate(files)=={k:src[k]for k in ('files','size','sha256')}


def six(head,kind,old,new,y,j):
    p=PROJ[j]
    m=new['direct'][j]
    a=measured(new['x'],p)
    state=Conditional.from_reference(p,new['quiet'].mean(0))
    sp=interpolate(j,'spline')
    refit=Fitted(old['direct'][j],y,measured(old['quiet'],p),kind)
    def run(z):
        return np.stack([head.score(state.lift(z,True)),head.score(state.lift(z,False)),
                      head.score(sp@z@sp.T),refit.score(z)])
    # Only the six physical task inputs are used for measurements.
    used=run(m)
    algebra=run(a)
    err=np.zeros(len(CHECKS));flips=np.zeros(len(CHECKS),int)
    err[:4]=abs(used-algebra).max(1)
    flips[:4]=((used>0)!=(algebra>0)).sum(1)
    if kind=='csp':
        keep=[k for u,k in enumerate(MOTOR)if j!=u]
        for r,res in enumerate([True,False]):
            fast=head.head.compile(new['quiet'],j,residual=res)
            compact=fast.compact()
            assert len(compact)==65
            fixed=PowerState.unpack(keep,compact)
            fast_z=fast.transform(m,keep)
            normal_z=powers(state.lift(m,res),head.head.f)
            err[4]=max(err[4],abs(fast_z-normal_z).max())
            short=fast.score(m,keep);replay=fixed.score(m,keep)
            err[5]=max(err[5],abs(short-used[r]).max())
            err[6]=max(err[6],abs(replay-short).max())
            flips[5]+=np.sum((short>0)!=(used[r]>0))
            flips[6]+=np.sum((replay>0)!=(short>0))
    return used,err,flips


def participant(panel,index,pairs,quiet):
    before,now=pairs[index]
    old,new=load(before),load(now)
    y=target(before)
    assert len(y)==len(old['x'])
    predictors=[];alarms=[];baselines=[];losses=[];errors=[];flips=[]
    for kind in HEADS:
        head=Fitted(old['x'],y,old['quiet'],kind)
        states=head.score(quiet.reshape(-1,6,6)).reshape(len(pairs),2,20)
        np.testing.assert_allclose(states[index,0],head.anchor,atol=1.e-10,rtol=0)
        future=head.score(new['quiet'])
        np.testing.assert_allclose(states[index,1],future,atol=1.e-10,rtol=0)
        delta=states[:,1].mean(-1)-states[:,0].mean(-1)
        alerts=np.array([future.mean(),delta[index],head.anchor.mean(),
                np.sum(future>0)-np.sum(head.anchor>0),np.sum(future>0)-10])
        v=head.score(new['x'])
        aligned=head.align(new['quiet'],new['x'])
        alarms.append(alerts)
        predictors.append(delta)
        baselines.append([v,v-delta[index]*20/52.,aligned])
        sites=[six(head,kind,old,new,y,j)for j in range(7)]
        a,b,c=[np.stack(z)for z in zip(*sites)]
        losses.append(a)
        errors.append(b)
        flips.append(c)
    # Later labels, performance and trial outcomes are never read here.
    save(FORECAST/(now+'.npz'),heads=HEADS,fields=STORAGE,alarm=alarms,peer=predictors,
          models=['raw','translated','aligned'],raw=baselines)
    save(FAULT/(now+'.npz'),methods=METHODS,heads=HEADS,checks=CHECKS,sites=MOTOR,
          scores=losses,errors=errors,flips=flips)
    return len(new['x']),np.stack(errors),np.stack(flips)


def lock(panel):
    inspect(panel,664)
    seq=episodes(panel)
    q=np.stack([[load(k)['quiet']for k in row]for row in seq])
    totals,dev,changes=zip(*[participant(panel,i,seq,q)for i in range(len(seq))])
    n=sum(totals)
    m=np.max(dev,axis=(0,2));b=np.sum(changes,axis=(0,2))
    check=[]
    for j,k in enumerate(HEADS):
        for l,field in enumerate(CHECKS):
            if l>3 and k!='csp':continue
            amount=n*7*(8 if l==4 else 2 if l>=5 else 1)
            check.append(dict(panel=panel,model=k,test=field,terms=amount,worst=m[j,l],flips=b[j,l]))
    assert m.max()<1.e-7 and not np.any(b)
    common=dict(panel=panel,people=len(seq),events=n)
    return (dict(**common,**aggregate(filenames(FORECAST,panel))),
            dict(**common,**aggregate(filenames(FAULT,panel))),check)


if __name__=='__main__':
    if len(sys.argv)>1:
        p=sys.argv[1]
        pairs=episodes(p)
        q=np.stack([[load(k)['quiet']for k in row]for row in pairs])
        u,v,w=participant(p,0,pairs,q)
        print(u,v.max(),w.sum())
    else:
        with ProcessPoolExecutor(3)as ex:
            a,b,c=zip(*ex.map(lock,PANELS))
        tab(665,'seal',a);tab(666,'seal',b)
        tab(666,'verification',[v for row in c for v in row])
