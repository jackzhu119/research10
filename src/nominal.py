"""S17. EEG clock and signed conditional concordance, Stieger v1."""
import sys,json,re
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from stats_common import describe,holm
from stieger_eeg import rows,check
STAGES=['pre_early','pre_late','prepare_early','prepare_late','change']
ELECTRODES=['central','posterior','frontal']
BANDS=['11-13','8-30','18-26']

def read_files(base,visits):
    meta=rows()
    for (p,v),r in sorted(meta.items()):
        if v not in visits:continue
        f=base/f'V{v:02d}/S{p:02d}.npz'
        info=check(f,f.with_suffix('.json'),r)
        with np.load(f) as a:
            assert list(a['sensor_names'])==['C3','C4','P3','P4','F3','F4']
            k=a['keys']
            assert len(k)==r['trials'] and np.array_equal(k[:,0],np.arange(len(k)))
            yield p,v,k,a['power'],a['noisy'],info

def comparisons(k,axis):
    idx,task,run,slot,y,u,end,artifact=k.T
    a,b,t=(1,2,1) if axis=='x' else (3,4,2)
    req=np.isin(y,[a,b]);dim2=task==3
    off=(~req)&dim2
    w=(u==a).astype(int)-(u==b).astype(int)
    g=(y==a).astype(int)-(y==b).astype(int)
    assert np.all((task!=t)|req)
    left,right=np.where(np.triu((run[:,None]==run[None,:]),1))
    assert np.all(task[left]==task[right])
    prior=np.r_[False,(run[1:]==run[:-1])&(np.diff(idx)==1)&(np.diff(slot)==1)]
    late=pd.Series(slot).groupby(run).cumcount().to_numpy()>=12
    def matched(kind,ok,z,*cells):
        keep=ok[left]&ok[right]&(z[left]!=z[right])
        for c in cells:keep &= c[left]==c[right]
        i=left[keep];j=right[keep]
        return (kind,i,j,np.sign(z[i]-z[j]))
    yield matched('off',off,w,y)
    yield matched('off_clean',off&(artifact==0),w,y)
    yield matched('off_half',off,w,y,late)
    yield matched('off_prior_target',off&prior,w,y,np.roll(y,1))
    yield matched('off_sign',off&(w!=0),w,y)
    yield matched('goal_2d',dim2&req,g)
    yield matched('goal_1d',task==t,g)
    yield matched('previous_goal_1d',(task==t)&prior,np.roll(g,1),y)
    yield matched('previous_off_axis',off&prior&np.roll(off,1),np.roll(w,1),y,np.roll(y,1))

def measure(base,out,visits):
    counts=defaultdict(lambda:np.zeros((2,5,3,3),float));receipts=[];support=[]
    for p,v,k,power,flags,record in read_files(base,visits):
        receipts.append({f:record[f] for f in ['name','publisher_md5','sha256_original','bytes','trials','trialdata_compared','raw_nonfinite_trials','missing_central_powers']})
        assert np.sum(k[:,1]==3)==150
        for axis in 'xy':
            a=power[:,:,0::2,:];b=power[:,:,1::2,:]
            q=(b-a) if axis=='x' else (-a-b)
            q=np.concatenate([q,(q[:,3]-q[:,1])[:,None]],axis=1)
            for task,i,j,sign in comparisons(k,axis):
                if task=='off_clean' and flags[:2].any():continue
                if not len(i):continue
                stat=50*sign[:,None,None,None]*np.sign(q[i]-q[j])
                counts[p,axis,task]+=np.stack((np.nansum(stat,axis=0),np.isfinite(stat).sum(0)))
        support.append(dict(people=p,visits=v,marked=int(k[:,7].sum()),any_central=flags[:2].any(),records=len(k),twod=np.sum(k[:,1]==3),flagged2d=int(k[k[:,1]==3,7].sum())))
    table=[]
    for (p,axis,task),z in counts.items():
        for i,phase in enumerate(STAGES):
            for j,e in enumerate(ELECTRODES):
                for l,band in enumerate(BANDS):
                    if (j or l) and (task not in ('off','goal_2d','goal_1d','previous_off_axis','previous_goal_1d') or j*l):continue
                    n=z[1,i,j,l]
                    if n:table.append((p,axis,task,phase,e,band,int(n),z[0,i,j,l]/n))
    scores=pd.DataFrame(table,columns=['person','axis','task','phase','sensor','band','pairs','excess'])
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(receipts).to_csv(out/'source.csv',index=False)
    info=pd.DataFrame(support)
    coverage=info.groupby('visits').agg({'people':'nunique','records':'sum','twod':'sum','marked':'sum','flagged2d':'sum','any_central':'sum'})
    coverage.to_csv(out/'coverage.csv')
    print(coverage)
    fields=['axis','task','phase','sensor','band']
    estimates=[]
    for key,s in scores.groupby(fields):
        ax,t,h,e,b=key
        assert s.person.nunique()==len(s)
        if len(s)<2:continue
        main=t=='off' and h in ['pre_late','prepare_late'] and e=='central' and b=='11-13'
        estimates.append(dict(zip(fields,key),pairs=s.pairs.sum(),primary=main,**describe(s.sort_values('person').excess)))
    est=pd.DataFrame(estimates)
    assert est.primary.sum()==4
    est.loc[est.primary,'holm']=holm(est.loc[est.primary,'p'])
    est.to_csv(out/'estimates.csv',index=False)
    contrast=[]
    for key,s in scores[(scores.band=='11-13')&scores.task.isin(['off','goal_2d','previous_off_axis'])].groupby(['axis','task','phase']):
        x=s.pivot(index='person',columns='sensor',values='excess')
        for alt in ['posterior','frontal']:
            z=(x.central-x[alt]).dropna()
            if len(z)>1:contrast.append(dict(axis=key[0],task=key[1],phase=key[2],comparison='central_minus_'+alt,**describe(z)))
    pd.DataFrame(contrast).to_csv(out/'specificity.csv',index=False)
    print(est[est.primary][['axis','phase','pairs','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    return scores
if __name__=='__main__':measure(Path(sys.argv[1]),Path(sys.argv[2]),{int(i) for i in sys.argv[3:]})
