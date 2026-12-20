"""S90. Structural impossibility under hypothesized positive-amplitude initialization."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from repr_blocks import READERS,jobs
from physical_replay import replay,vertical_codes,states,impossible
from exit_balance import paths
from cursor import binding,render
from contact_fast import native
KEY=['dataset','axis','task']
OUT=['trials','valid','exact','closed_at_cap','hits','timeout','up','down','side','blocked',
     'blocked_hit','no_up_violations','cone_violations','ex','ey','shared']
COORD=['trials','ticks','present','matched','whole','missing','missing_match','error','up_steps',
       'cone_support','cone_break','imputed','physical_up','physical_outside']

def timing(b,m):
    ex,ey,c=states(b.axis,b.task,m.empty)
    up,down=vertical_codes(b.axis)
    y=b.command;u=b.actual;side,tick=m.prediction.T
    goal=np.where(y==up,'up',np.where(y==down,'down','side'))
    denied=impossible(b.axis,b.task,m.empty,b.command)
    prohibited=impossible(b.axis,b.task,m.empty,b.actual)
    warm=np.flatnonzero(~(ey if b.axis!='LR' else ex))
    phase=np.where(np.arange(len(y))==0,'first',
                   np.where((ey if b.axis!='LR' else ex),'still_empty',
                   np.where(np.arange(len(y))==(warm[0] if len(warm) else -1),'first_ready','later')))
    state=np.array(['ready','x_empty','y_empty','both_empty'])[ex.astype(int)+2*ey]
    return pd.DataFrame(dict(**b.meta(),run=b.run,order=np.arange(len(y))+1,n=b.n,cap=b.cap,
        phase=phase,state=state,goal=goal,command=y,actual=u,pred=side,tick=tick,
        trials=1,valid=m.ready,exact=(tick==b.n)&(side==u),closed_at_cap=b.n==b.cap,hits=y==u,
        timeout=u==0,up=u==up,down=u==down,side=(u>0)&(u!=up)&(u!=down),blocked=denied,blocked_hit=denied&(u==y),
        no_up_violations=ey&(u==up),cone_violations=prohibited&c,ex=ex,ey=ey,shared=c))

def coordinates(base,b,m):
    """Measured monotonicity and rendered position diagnostics, independently of endpoint accuracy."""
    if not m.ready.all():raise ValueError('Missing physical state in position test')
    obs=np.concatenate([x[1:] for x in paths(base,b,True)])+2047.5
    n=b.n;ix=m.index;start=np.r_[0,n.cumsum()[:-1]]
    first=np.zeros(len(ix),bool);first[start]=True
    finite=np.isfinite(obs);centered=obs-2047.5
    def add(a):return np.add.reduceat(a,start)
    def prev(x,center):
        t=np.roll(x,1);t[first]=center
        return t
    ex,ey,c=states(b.axis,b.task,m.empty)
    stack=[]
    for j in range(b.dim):
        raw,view,ahead=render(54.6*m.z[:,j],n)
        vertical=(b.axis=='UD' or b.axis=='2D' and j==1)
        seen=obs[:,j];support=finite[:,j];miss=~support
        e=abs(view-seen);ok=support&(e<=1.e-6)
        missing=~np.isfinite(view)&miss
        complete=np.logical_and.reduceat(ok|missing,start)
        upward=ey[ix]&(seen>prev(seen,2047.5)+1.e-6)&vertical
        upward_physical=ey[ix]&(m.z[:,j]>0)&vertical
        cone_support=c[ix]&finite.all(1)&vertical
        cone_break=cone_support&(abs(centered[:,0])+centered[:,-1]>1.e-6)
        outside=c[ix]&vertical&(abs(m.z[:,0])+m.z[:,-1]>1.e-12)
        stack.append(pd.DataFrame(dict(**b.meta(),run=b.run,order=np.arange(len(n))+1,
           coordinate=(['2X','2Y'][j] if b.dim==2 else b.axis),empty=m.empty[:,j],
           trials=1,ticks=n,present=add(support),matched=add(ok),whole=complete,
           missing=add(miss),missing_match=add(missing),error=add(np.where(np.isfinite(e),e,0.)),
           up_steps=add(upward),cone_support=add(cone_support),cone_break=add(cone_break),imputed=add(ahead>0),
           physical_up=add(upward_physical),physical_outside=add(outside))))
    return stack

def unit(job):
    base,ds,p,*correction=job
    events=[];xyz=[]
    for b in READERS[ds](base,p,*correction):
        m=replay(b)
        events.append(timing(b,m))
        if ds=='Stieger':xyz.extend(coordinates(base,b,m))
    return pd.concat(events,ignore_index=True),pd.concat(xyz,ignore_index=True) if xyz else None

def split(t):
    return np.where((t.dataset=='Stieger')&(t.person==1),'development','remaining')
def scores(t,cols,fields):
    return t.groupby(cols)[fields].sum().join(t.groupby(cols).person.nunique().rename('people')).reset_index()
def run(base,tmp,dest,j,correction=None):
    native();binding()
    with ProcessPoolExecutor(max_workers=j) as pool:
        v=list(pool.map(unit,[(*job,correction) if job[1]=='Stieger' else job for job in jobs(base) if job[1]!='Wang']))
    t,xyz=[pd.concat([r for r in a if r is not None],ignore_index=True) for a in zip(*v,strict=True)]
    t['partition']=split(t);xyz['partition']=split(xyz)
    tmp.mkdir(exist_ok=True,parents=True)
    t.to_csv(tmp/'events.csv.gz',index=False)
    xyz.to_csv(tmp/'axes.csv.gz',index=False)
    out=dict(tasks=scores(t,KEY+['run'],OUT),
             empty=scores(t,KEY+['partition','state','phase','goal'],OUT),
             positions=scores(xyz,['partition','coordinate','run','empty'],COORD))
    dest.mkdir(exist_ok=True,parents=True)
    for k,z in out.items():z.to_csv(dest/(k+'.csv'),index=False)
    g=scores(t[t.ey],KEY,OUT)
    print(g[['dataset','axis','task','trials','valid','exact','up','down','side','timeout','blocked','blocked_hit','cone_violations']].to_string(index=False))
    print(out['positions'].query("empty")[['partition','coordinate','trials','present','matched','whole','up_steps','cone_support','cone_break','physical_up','physical_outside']].to_string(index=False))
    q=scores(t[t.run==1],KEY,OUT)
    print(q[['dataset','axis','task','trials','valid','exact']].to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
