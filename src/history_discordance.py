"""S18. Disentangle associations with preceding requested and attained sides.
Matching on behavior can induce selection. These contrasts are not causal.
"""
from pathlib import Path
from collections import defaultdict
import sys,json
import numpy as np
import pandas as pd
from stats_common import describe,holm
from stieger_eeg import digest,check,rows
PHASES=['shared','unique','first_half_second','last_half_second','prepare_early','prepare_late']
def signed(codes,a,b):
    return (codes==a).astype(int)-(codes==b).astype(int)
def events(k,scores,noisy,axis,lag=1):
    idx,task,run,j,y,u,end,art=k.T
    a,b,dim=(1,2,1) if axis=='x' else (3,4,2)
    yy,uu=signed(y,a,b),signed(u,a,b)
    goal,actual=np.roll(yy,lag),np.roll(uu,lag)
    prior_y=np.roll(y,lag)
    within=np.r_[np.zeros(lag,dtype=bool),run[lag:]==run[:-lag]]
    assert np.all(j[within]-np.roll(j,lag)[within]==lag)
    one=within&(task==dim)
    two=within&(task==3)&(goal==0)&(yy==0)
    assert (np.abs(goal[one])==1).all()
    clean=(art==0)&(np.roll(art,lag)==0)&(not noisy[:2].any())
    secondhalf=pd.Series(j).groupby(run).cumcount().to_numpy()>=12
    left,right=np.where(np.triu((run[:,None]==run[None,:])&(y[:,None]==y[None,:]),1))
    score=scores[:,:,1]-scores[:,:,0] if axis=='x' else -scores[:,:,:2].sum(2)
    def contrasts(key,mask,label,*matches):
        ok=mask[left]&mask[right]&(label[left]!=label[right])
        for r in matches:ok &= r[left]==r[right]
        i,z=left[ok],right[ok]
        q=50*np.sign((score[i]-score[z])*(label[i]-label[z])[:,None])
        return key,np.stack([np.nansum(q,axis=0),np.isfinite(q).sum(0)])
    decided=one&(actual!=0)
    yield contrasts('requested',one,goal)
    yield contrasts('attained',decided,actual)
    yield contrasts('requested_given_attained',decided,goal,actual)
    yield contrasts('attained_given_requested',decided,actual,goal)
    yield contrasts('previous_off',two,actual,prior_y)
    if lag>1:return
    yield contrasts('requested_given_attained_clean',decided&clean,goal,actual)
    yield contrasts('attained_given_requested_clean',decided&clean,actual,goal)
    yield contrasts('requested_given_attained_half',decided,goal,actual,secondhalf)
    yield contrasts('attained_given_requested_half',decided,actual,goal,secondhalf)
    yield contrasts('requested_after_miss',decided&(goal!=actual),goal)
    yield contrasts('requested_after_correct',decided&(goal==actual),goal)
    yield contrasts('requested_with_timeouts',one,goal,actual)
    yield contrasts('requested_clean',one&clean,goal)
    yield contrasts('requested_current_clean',one&(art==0),goal)
    yield contrasts('previous_off_sign_only',two&(actual!=0),actual,prior_y)
def read(base,visits):
    for (p,v),meta in sorted(rows().items()):
        if v not in visits:continue
        folder=base/f'V{v:02d}'
        path=folder/f'S{p:02d}.npz';aux=folder/f'S{p:02d}-audit.npz'
        a=check(path,path.with_suffix('.json'),meta)
        b=json.loads(aux.with_suffix('.json').read_bytes())
        assert b['version']==2 and a['sha256_original']==b['sha256_original'] and digest(aux)==b['aux_sha256']
        with np.load(path) as x,np.load(aux) as y:
            k=x['keys']
            assert np.array_equal((y['overlap'][1:]!=0),np.diff(k[:,2])==0)
            yield p,v,k,x['noisy'],y['strict'],a,b
def analyze(base,out,visits,validation=6):
    result=[];coverage=[];proof=[]
    for p,v,k,noisy,scores,a,b in read(base,visits):
        coverage.append(dict(visit=v,**{s:b[s] for s in ['within','across','within_equal','within_equal_1000','across_equal_1000','across_supported_1000','unexpected_tail','overlap_values','max_abs_logpower_error']}))
        proof.append(dict(source=a['name'],bytes=a['bytes'],sha256_original=a['sha256_original'],trialdata_compared=a['trialdata_compared']))
        for axis in 'xy':
            for lag in [1,2,3]:
                for name,tab in events(k,scores,noisy,axis,lag):
                    for i,label in enumerate(PHASES):
                        n=tab[1,i]
                        if n:result.append((v,p,axis,lag,name,label,int(n),tab[0,i]/n))
    df=pd.DataFrame(result,columns=['visit','person','axis','lag','metric','phase','pairs','value'])
    out.mkdir(parents=True,exist_ok=True)
    cov=pd.DataFrame(coverage)
    summary=cov.groupby('visit').sum()
    summary['max_abs_logpower_error']=cov.groupby('visit').max_abs_logpower_error.max()
    summary['files']=cov.groupby('visit').size()
    summary.to_csv(out/'coverage.csv')
    pd.DataFrame(proof).to_csv(out/'source.csv',index=False)
    print(summary.to_string())
    rows_out=[]
    dims=['visit','axis','lag','metric','phase']
    for key,d in df.groupby(dims):
        v,ax,lag,metric,phase=key
        if len(d)<2:continue
        main=v==validation and lag==1 and ((phase=='shared' and metric=='attained_given_requested') or (phase=='unique' and metric=='requested_given_attained'))
        assert len(d)==d.person.nunique()
        rows_out.append(dict(zip(dims,key),primary=main,pairs=d.pairs.sum(),**describe(d.sort_values('person').value)))
    est=pd.DataFrame(rows_out)
    assert est.primary.sum()==4
    est.loc[est.primary,'holm']=holm(est.loc[est.primary,'p'])
    est.to_csv(out/'estimates.csv',index=False)
    print(est.loc[est.primary,['axis','metric','phase','pairs','n','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
if __name__=='__main__':analyze(Path(sys.argv[1]),Path(sys.argv[2]),{int(s) for s in sys.argv[3:]})
