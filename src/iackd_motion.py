"""S232. Kinematics within the same measured support as the EEG."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.signal import butter,sosfiltfilt
from iackd_clock import paths,KEY,FS
from iackd_factors import ROOT,cohorts,tests,estimates
from iackd_validate import files
from motion_ranks import correlations

PHASES=['A','H','R']
CHANNELS=['central','front','mu','high','temple','contra','ipsi','mean']
def speed(t,x,start):
    sos=butter(4,4,fs=100,output='sos')
    grid=np.arange(t[0],t[-1],.01)
    pos=sosfiltfilt(sos,np.interp(grid,t,x))
    times=start[:,None]+np.arange(101)/100
    p=np.interp(times,grid,pos,left=np.nan,right=np.nan)
    v=np.abs(np.diff(p,axis=1))*100
    w=np.hanning(101)[:-1]**2
    return np.column_stack([v@(w/w.sum()),abs(p[:,-1]-p[:,0]),v.mean(axis=1)])

def signals(base,k,h):
    p,_=files(base,k)
    cols={}
    with np.load(p)as z:
        names=z['phase'].tolist()
        for tag in PHASES:
            y=z['energy'][:,names.index(tag)]
            b=y[...,1]-y[...,0]
            side=1 if k[1]=='right' else -1
            cols.update({name+'_'+tag:v for name,v in dict(central=side*b[:,0,0],front=side*b[:,0,1],mu=side*b[:,1,0],
                   high=side*b[:,2,0],temple=side*b[:,0,4],contra=y[:,0,0,int(side<0)],ipsi=y[:,0,0,int(side>0)],
                   mean=y[:,0,0].mean(1)).items()})
    return pd.DataFrame(cols).assign(**dict(zip(KEY,k)),event=np.arange(len(h)))

def trajectories(args):
    base,k,offset,d=args
    file=paths(base/'phase',*k)[1]
    x=pd.read_csv(str(file)+'_leap.tsv',sep='\t',usecols=['time','x_mm'])
    a=speed(x.time.values-offset,x.x_mm.values,np.concatenate([d.start,d.touch,d.touch+1]))
    cols={}
    for name,w in zip(PHASES,np.split(a,3)):
        for label,r in zip(['velocity','displacement','travel'],w.T):cols[label+'_'+name]=r
    return d[KEY+['trial']].assign(**cols)

def outcome(b,metric):
    a=b.copy();connections={}
    for k in [metric]+CHANNELS:a[k+'_D']=a[k+'_A']-a[k+'_R']
    for channel in CHANNELS:
        for phase in PHASES+['D']:
            connections[channel+'_'+phase]=(metric+'_'+phase,channel+'_'+phase)
        connections[channel+'_cross']=(metric+'_R',channel+'_A')
        connections[channel+'_change']=(metric+'_R',channel+'_D')
    t=correlations(a,KEY+['ds','dc'],connections)
    t['specificity']=t.central_R-t.front_R
    t['relative']=-t.central_change
    return t.assign(metric=metric)

def main(base):
    out=ROOT/'results/S232';out.mkdir(exist_ok=True)
    private=base/'s232';private.mkdir(exist_ok=True)
    x=pd.read_csv(base/'s227/features.csv',float_precision='round_trip')
    q=pd.read_csv(base/'s225/runs.csv');raw=pd.read_csv(base/'s224/raw.csv')
    off=q[q.half=='fit'].set_index(KEY).offset
    items=[(base,k,off.loc[k],g)for k,g in raw.groupby(KEY)]
    with ProcessPoolExecutor(3)as pool:kin=pd.concat(pool.map(trajectories,items),ignore_index=True)
    kin.to_csv(private/'motion.csv',index=False)
    sig=pd.concat([signals(base,k,g)for k,g in x.groupby(KEY)],ignore_index=True)
    sig.to_csv(private/'physiology.csv',index=False)
    x=x.merge(sig,on=KEY+['event'],validate='one_to_one')
    pulses=pd.read_csv(base/'s226/pulses.csv')
    good=pulses[pulses.code==66][KEY+['tick']].rename(columns={'tick':'end'})
    good['end']+=54
    counts=[];rows=[]
    for name,u in cohorts(base,x):
        if name=='dual':continue
        z=u[u.r_hit&u.beta].merge(good,on=KEY+['end'],how='inner',validate='one_to_one')
        b=z.merge(kin.rename(columns={'trial':'lm_trial'}),on=KEY+['lm_trial'],validate='one_to_one')
        d=b.dropna(subset=[a for a in kin if a not in KEY+['trial']])
        np.testing.assert_allclose(d.central_R,d.side*d.beta_central_R,atol=1e-9)
        counts.append(dict(cohort=name,events=len(u),power=sum(u.beta),successful_power=sum(u.r_hit&u.beta),digital=len(z),
             support=len(d),people=d.person.nunique(),sessions=d.groupby(KEY).ngroups,
             **{k:d[k].median()for k in kin if k not in KEY+['trial']}))
        for metric in ['velocity','displacement','travel']:
            rows.append(outcome(d,metric).assign(cohort=name))
    t=pd.concat(rows,ignore_index=True)
    t.to_csv(private/'people.csv',index=False);pd.DataFrame(counts).to_csv(out/'coverage.csv',index=False)
    b=t[(t.cohort=='raw_frame')&(t.metric=='velocity')]
    w=tests(b,{k:b[k]for k in ('central_R','central_A','central_D','specificity','relative')})
    w.to_csv(out/'tests.csv',index=False)
    z=estimates(t.groupby(['cohort','metric']),[a for a in b if a not in ['metric','cohort','person','n']],['n'])
    z.to_csv(out/'estimates.csv',index=False)
    print(w[['test','n','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))
    print(z[z.schedule=='all'][['keys','people','n','central_R','central_A','central_D','front_R','contra_R','ipsi_R','mean_R','mu_R','high_R']].round(4).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
