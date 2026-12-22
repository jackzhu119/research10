"""S207 measured conditional audit from separate clocks and fixed decisions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from censored_design import laws,evidence,profile,profile_size
from coarse_time import frontier
from coarse_held import compatible

def load(base):
    raw=pd.read_csv(base/'scores.csv.gz')
    i=['person','posture','slot']
    act=raw[raw.window=='action'].set_index(i).sort_index()
    pre=raw[raw.window=='pre'].set_index(i).sort_index()
    assert act.index.is_unique and pre.index.equals(act.index)
    np.testing.assert_array_equal(act.motor,pre.motor)
    s=pd.DataFrame(dict(y=act.motor,action=np.sign(act.score),lag=np.sign(act.lag_score),pre=np.sign(pre.score),
           time=np.where(act.online>0,act.output-act['sample'],np.inf)),index=act.index).reset_index()
    assert len(s)==1920 and (s.groupby(i[:2]).y.sum()==15).all() and (s.action!=0).all()
    return s

def tilt(t,p):
    return p*t/(p*t+(1-p)*(1-t))

def timing(train,query,n,d):
    y=train.y.to_numpy();t=train.time.to_numpy()
    obs=query.time.to_numpy()
    if len(set(y))<2:return np.full(len(obs),.5)
    w=frontier(t[y==1],t[y==0],d)
    compatible(w)
    a,b=w.scores(obs,obs)
    return (n*np.where(query.y.to_numpy()==1,a,b)+.5)/(n+1)

def certificates(train,test,d):
    n=train.person.nunique()
    if set(train.person)&set(test.person):raise ValueError('Same person')
    result={'time':timing(train,test,n,d)}
    for name in ['action','pre','lag']:
        z=test[name].to_numpy()
        base=np.full(len(test),.5)
        if name=='action':joint=base.copy()
        for sign in (-1,1):
            ref=train[train[name]==sign]
            sel=z==sign
            if not sel.any():continue
            p=(ref.y.sum()+.5)/(len(ref)+1)
            base[sel]=p
            if name=='action':joint[sel]=tilt(timing(ref,test[sel],n,d),p)
        result[name]=base
        if name=='action':result['joint']=joint
    return result

def grade(train,test,d=250):
    w=certificates(train,test,d)
    zero=certificates(train,test,0)
    np.testing.assert_array_equal(zero['time'],.5)
    np.testing.assert_allclose(zero['joint'],w['action'],atol=1.e-13)
    y=test.y.to_numpy()
    values=[];support=profile_size(profile(y))
    for design,p in laws(y).items():
        if design=='runs':np.testing.assert_allclose(np.prod(np.where(y,p,1-p))*support,1)
        v=test[['person','posture','slot','y']].copy()
        v['train']=train.person.nunique();v['design']=design;v['p']=p
        v['opportunity']=(p>0)&(p<1)
        v['bits_available']=-np.log2(np.where(y,p,1-p))
        for k,r in w.items():
            v[k]=evidence(y,p,r)/np.log(2.)
            assert (v.loc[~v.opportunity,k]==0).all()
        v['after_action']=v.joint-v.action
        v['after_time']=v.joint-v.time
        values.append(v)
    return pd.concat(values,ignore_index=True)

def run(base,log,dest):
    for p in (log,dest):p.mkdir(exist_ok=True,parents=True)
    a=load(base);rows=[]
    for posture,s in a.groupby('posture'):
        for person,test in s.groupby('person'):
            rows.append(grade(s[s.person<person],test).assign(split='sequential'))
            if person>16:rows.append(grade(s[s.person<=16],test).assign(split='held16'))
    x=pd.concat(rows,ignore_index=True);rows=[]
    x.to_csv(log/'conditional.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for (s,k,d),g in x.groupby(['split','posture','design']):
        for name in ['action','time','pre','lag','joint','after_action','after_time']:
            v=g.groupby('person')[name].mean()
            if name not in ('after_action','after_time'):assert np.all(g[name]<=g.bits_available+1.e-10)
            rows.append(dict(split=s,posture=k,design=d,measure=name,n=len(v),events=len(g),
                 available=g.opportunity.sum(),budget=g.bits_available.sum(),bits=g[name].sum(),positive=(v>0).sum(),
                 per_event=v.mean(),per_choice=g[name].sum()/g.opportunity.sum()))
    q=pd.DataFrame(rows);q.to_csv(dest/'evidence.csv',index=False)
    print(q[q.design=='runs'].pivot_table(index=['split','posture','available','budget'],columns='measure',values='per_event').round(5).to_string())
    print(q[q.split=='sequential'].pivot_table(index=['posture','design'],columns='measure',values='bits').round(3).to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
