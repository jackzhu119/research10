"""Cross-person recovery of memory and routing with only unlabeled exit times."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from clock_exit import Epochs,profile,minimum,models,displacements,pairs,AGES,INIT,routes
from continuous_clock import mapping,signflip
from movement_blocks import blocks
from terminal_order import choices
from stats_common import describe,holm

ORDER=('native','reverse')
def prepare(base,ds,p):
    for b in blocks(base,ds,[p]):
        a=Epochs(b.run,b.command,b.n,[w.astype(float)@mapping().T for w in b.steps])
        yield a,b.actual

def cost(a):
    return np.stack([profile(a.prior(back)) for back in [False,True]])

def calibrate(job):
    base,ds,p=job
    return ds,p,np.mean([cost(a) for a,_ in prepare(base,ds,p)],axis=0)

def estimates(rows):
    out={};folds=[];minima=[];curves=[]
    for ds in sorted(set(r[0] for r in rows)):
        people=[p for d,p,a in rows if d==ds]
        data=np.stack([a for d,p,a in rows if d==ds])
        assert len(people)==len(set(people))
        order=routes(2 if data.shape[-2]==4 else 1)
        for k,name in enumerate(ORDER):
            x=data[:,k]
            avg=x.mean(0)
            for i,init in enumerate(INIT):
                for j,rule in enumerate(order):
                    z=avg[i,j];best=z==z.min()
                    tag=dict(dataset=ds,order=name,init=init,route=rule)
                    minima.append(dict(**tag,people=len(x),first=AGES[best].min(),last=AGES[best].max(),
                                  ties=best.sum(),minimum=z.min(),at250=z[246],at750=z[746],overall=z.min()==avg.min()))
                    curves.append(pd.DataFrame({**tag,'age':AGES,'dispersion':z}))
            for u,p in enumerate(people):
                fit=np.delete(x,u,axis=0).mean(axis=0)
                law,ties=minimum(fit);init,rule,m=law
                out.setdefault((ds,p),{})[name]=law
                folds.append(dict(dataset=ds,order=name,init=init,route=rule,age=m,ties=ties,
                     calibration=fit.min(),held=x[u,INIT.index(init),order.index(rule),m-4]))
    d=pd.DataFrame(folds).groupby(['dataset','order','init','route','age']).agg(people=('ties','size'),
                              max_ties=('ties','max'),calibration=('calibration','mean'),held=('held','mean')).reset_index()
    return out,dict(profiles=pd.concat(curves,ignore_index=True),minima=pd.DataFrame(minima),folds=d)

def prediction(a,laws):
    ix,q=models(a,laws)
    ans={};disp={}
    ok=(a.n[ix]<a.cap)&(a.n[ix]>a.missing)
    for name,mom in q.items():
        delta=displacements(a,ix,mom)
        assert np.isfinite(delta).all()
        disp[name]=pairs(abs(delta[ok]).max(axis=1,keepdims=True))[0]
        if a.dim==2:ans[name]=choices(delta)
        else:ans[name]=.5+.5*np.sign(delta)*np.array([1.,-1.])
    return ix,ans,disp

def record(a,actual,laws,ds,p,j,anchor='physical'):
    ix,ans,disp=prediction(a,laws)
    u=actual[ix];y=a.command[ix]
    result=[]
    for name,v in ans.items():
        row=np.arange(len(u))
        accuracy=np.where(u>0,100*v[row,np.maximum(u-1,0)],np.nan)
        result.append(pd.DataFrame(dict(dataset=ds,person=p,model=name,block=j,
                      edge=u,cmd=y,short=a.n[ix]<=a.missing,correct=accuracy,dispersion=disp[name],
                      goal=100*v[row,y-1],ties=(v>0).sum(1)>1,same=np.all(v==ans[anchor],axis=1))))
    return pd.concat(result,ignore_index=True)

def evaluate(job):
    base,ds,p,laws=job
    laws={**laws,'P':('carry','P',0),'own750':('carry','HV',750),
          'physical':('carry','HH',750) if ds=='Stieger' else ('fresh','HV',250)}
    return pd.concat([record(a,u,laws,ds,p,j) for j,(a,u) in enumerate(prepare(base,ds,p))],ignore_index=True)

def summary(events,primary,small):
    scores=[];tests=[]
    for ds,d in events.groupby('dataset'):
        by=d[d.edge>0].groupby(['person','model']).correct.mean().unstack()
        radius=d.groupby(['person','model','block']).dispersion.first().groupby(['person','model']).mean().unstack()
        for name,s in d.groupby('model'):
            v=by[name]
            a=s[s.edge>0];err=a[a.edge!=a.cmd]
            n=s[s.edge!=0].groupby('person').size()
            lo=a.groupby('person').correct.sum()/n
            hi=lo+100*(1-a.groupby('person').size()/n)
            scores.append(dict(dataset=ds,model=name,people=len(v),trials=len(s),known=len(a),unknown=sum(s.edge<0),
                short=sum(s.short),ties=sum(s.ties),same_anchor=sum(s.same),correct=v.mean(),minimum=v.min(),maximum=v.max(),
                mistakes=err.groupby('person').correct.mean().mean(),goal_on_errors=err.groupby('person').goal.mean().mean(),
                lower=lo.mean(),upper=hi.mean(),dispersion=radius[name].mean()))
        for key,table,better in [('reached',by,1.),('dispersion',radius,-1.)]:
            assert np.isfinite(table).all().all()
            for base in table.columns.drop('native'):
                x=better*(table.native-table[base])
                a=describe(x)
                tests.append(dict(dataset=ds,metric=key,base=base,primary=primary(ds,key,base),
                                  test_p=signflip(x) if small(ds) else a['p'],**a))
    e=pd.DataFrame(tests)
    for ds in e.dataset.unique():
        m=e.primary&e.dataset.eq(ds)
        if m.any():e.loc[m,'holm']=holm(e.loc[m,'test_p'])
    return dict(scores=pd.DataFrame(scores),tests=e)

def write(dest,out):
    dest.mkdir(exist_ok=True,parents=True)
    for name,d in out.items():d.to_csv(dest/(name+'.csv'),index=False)
    print(out['minima'].query('overall').round(6).to_string(index=False))
    print(out['folds'].round(6).to_string(index=False))
    print(out['scores'][['dataset','model','known','same_anchor','correct','minimum','mistakes','lower','upper','dispersion']].round(4).to_string(index=False))
    print(out['tests'].query('primary')[['dataset','metric','base','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))

def run(base,dest,workers):
    jobs=[(base,ds,p) for ds,n in [('Stieger',62),('Wang',8)] for p in range(1,n+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        law,out=estimates(list(pool.map(calibrate,jobs)))
        jobs=[(*job,law[job[1:]]) for job in jobs]
        data=pd.concat(pool.map(evaluate,jobs),ignore_index=True)
    primary=lambda ds,k,m:(k,m) in [('dispersion','reverse'),('reached','P')]
    out.update(summary(data,primary,lambda ds:ds=='Wang'))
    write(dest,out)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
