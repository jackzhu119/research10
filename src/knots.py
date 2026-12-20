"""S21. Test native linear interpolation, retain exact unrounded knot samples."""
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from public_files import rows
from matrixio import records
from stats_common import describe,holm
from reversal import products,R
def worker(job):
    root,base,p,v=job
    folder=base/f'V{v:02d}';folder.mkdir(parents=True,exist_ok=True)
    event=[];qc=Counter();points=[]
    for i,(r,t,x,y) in enumerate(records(root,p,v)):
        assert np.array_equal(t,np.arange(len(t))-2000)
        assert len(t)==len(x)==len(y) and t[4000]==2000
        e=int(r.resultind)-4001
        assert e>0 and e%40==0
        a=np.stack([x,y],axis=1)[4000:4000+e]
        assert a.shape==(e,2)
        task=int(r.tasknumber)
        end=np.full((152,2),np.nan)
        grid=np.r_[0,np.arange(39,e,40)]
        assert len(grid)<=len(end)
        k=a[grid]
        end[:len(k)]=k
        dim=[0] if task==1 else [1] if task==2 else [0,1]
        supported=k[1:,dim]
        fi=np.isfinite(supported)
        qc['coordinates']+=fi.size;qc['supported']+=int(fi.sum())
        qc['off_grid']+=int(np.sum(abs(supported*4095-np.rint(supported*4095))>1e-6))
        qc['unusual_origin']+=int(np.sum(k[0,dim]!=.5))
        # A linear interpolation has constant first differences except at knots.
        slope=np.diff(a[:,dim],axis=0)
        jump=np.diff(slope,axis=0)
        turn=np.flatnonzero(np.any(np.abs(jump)>1e-10,axis=1))+1
        qc['turns']+=len(turn)
        qc['unexpected_turns']+=int(np.sum(turn%40!=39))
        qc['tasks']+=1
        ycode=int(r.targetnumber);ucode=0 if np.isnan(r.targethitnumber) else int(r.targethitnumber)
        event.append([i,task,int(r.runnumber),int(r.trialnumber),ycode,ucode,e,int(r.artifact)])
        points.append(end)
    keys=np.array(event,int);points=np.stack(points)
    assert len(keys)==len(points)
    if v<=7:
        cache=base.parent/'central'/f'V{v:02d}/S{p:02d}.npz'
        if cache.is_file():
            with np.load(cache) as f:np.testing.assert_array_equal(keys,f['keys'])
            qc['eeg_order_check']=1
        else:qc['eeg_order_check']=0
    np.savez_compressed(folder/f'S{p:02d}.npz',keys=keys,points=points)
    return dict(visit=v,sessions=1,**qc)
def sensitivity(base,prior,out):
    data=[]
    for p in range(1,63):
        with np.load(base/f'V05/S{p:02d}.npz') as a:
            k=a['keys'];z=a['points']
        for (i,task,r,slot,y,u,h,flag),q in zip(k,z):
            if task==3:continue
            def sign(x):return 0 if x==0 else (1 if x%2 else -1)
            def extract(step):return np.sign(q[min(step,h//40),task-1]-.5)
            data.append(dict(person=p,session=5,axis='LR' if task==1 else 'UD',run=r,native_index=i,
                             Y=sign(y),U=sign(u),**{'40':extract(1),'1000':extract(25)}))
    t=pd.DataFrame(data)
    gr=t.groupby(R,sort=False);t['slot']=gr.cumcount()+1;t['previous_Y']=gr.Y.shift().fillna(0)
    assert len(t)==18600 and t[['40','1000']].notna().all().all()
    prior=pd.read_csv(prior,compression='gzip',dtype={'h':str})
    joined=prior[prior.h.isin(['40','1000'])].merge(t,on=R+['slot','Y','U','previous_Y'],validate='many_to_one')
    assert len(joined)==37200
    paired=[]
    for (axis,h),g in joined.groupby(['axis','h']):
        paired.append(dict(axis=axis,prior_ms=h,knot_ms=int(h)-1,compared=len(g),changed=int((g.sign!=g[h]).sum())))
    pd.DataFrame(paired).to_csv(out/'changes.csv',index=False)
    e=products(t)
    assert e.switch.sum()==13361
    scores=[]
    for axis,g in e[e.switch].groupby('axis'):
        z=g.groupby('person')[['f40','f1000','r40','r1000']].mean()
        for key,x in [('first',z.f40),('growth',z.f1000-z.f40),('asymmetry',z.f40-z.r40)]:
            scores.append(dict(axis=axis,contrast=key,pairs=len(g),**describe(x,seed=12122035)))
    summary=pd.DataFrame(scores)
    main=summary.contrast!='asymmetry'
    summary.loc[main,'holm']=holm(summary.loc[main,'p'])
    summary.to_csv(out/'replay.csv',index=False)
    print(paired)
    print(summary[['axis','contrast','estimate','lo','hi','holm']].round(5).to_string(index=False))
def main(root,base,out):
    out.mkdir(parents=True,exist_ok=True)
    jobs=[(root,base,p,v) for p,v in sorted(rows()) if v>=5]
    assert len(jobs)==350
    with ProcessPoolExecutor(max_workers=3) as pool:summary=pd.DataFrame(pool.map(worker,jobs))
    report=summary.groupby('visit').sum().astype(int)
    report.to_csv(out/'coordinates.csv')
    print(report.to_string())
    sensitivity(base,root/'S8/paths.csv.gz',out)
if __name__=='__main__':main(*map(Path,sys.argv[1:4]))
