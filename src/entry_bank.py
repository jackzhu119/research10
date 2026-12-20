"""S104. Transfer complete terminal affines and challenge their archived-clock identity."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from repr_blocks import forenzo
from physical_replay import replay,INITIAL_GAIN
from startup_moments import Buffer,location_scale
from contact_fast import batch,native
from affine_cells import constraints,solve
from public_files import ROOT

PRIMARY=(1,1,'MIOSA2',3)
COLD=np.array([[0,1/INITIAL_GAIN],[0,1/INITIAL_GAIN]])
def terminal(m,initial=None):
    h=[Buffer(750) for _ in range(2)]
    if initial is not None:
        for b,old in zip(h,initial,strict=True):
            for k,x in enumerate(old):b.by[k].extend(x)
    a=m.active
    get=lambda:np.array([location_scale(b.mean()[1]) for b in h])
    out=[]
    for i,(k,x) in enumerate(zip(a.command,a.x,strict=True)):
        if initial is not None:out.append(get())
        j=(k-1)//2
        h[j].update(k-2*j,x[:,j])
        if initial is None and (i==len(a.n)-1 or a.run[i+1]!=a.run[i]):out.append(get())
    return np.stack(out),tuple(tuple(tuple(z) for z in b.by) for b in h)

def collect(base):
    names=[];bank=[];targets=[];prev=None
    for p in range(1,26):
        for b in forenzo(base,p):
            if b.axis!='2D':continue
            m=replay(b)
            e,buf=terminal(m)
            idx=[np.flatnonzero(b.run==r)[0] for r in (2,3)]
            np.testing.assert_allclose(e[:-1],np.stack([m.mu[idx],m.sd[idx]],2),rtol=1e-9,atol=1e-10)
            for j,t in enumerate(e,1):
                key=(b.person,b.visit,b.task,j)
                if key==PRIMARY:prev=buf
                names.append(key);bank.append(t)
            if b.task=='MIOSA2':targets.append((b,m))
    assert prev is not None and len(set(names))==len(bank)
    return names,np.stack(bank),prev,targets

def cohort(b):
    return 'source' if (b.person,b.visit)==PRIMARY[:2] else 'odd' if b.person%2 else 'even'

def standardize(m,t):
    default=np.stack([m.mu,m.sd],axis=2)
    q=np.where(m.empty[:,:,None],t,default)
    return trajectories(m,q)

def trajectories(m,q):
    return [(x-params[:,0])/params[:,1] for x,params in zip(m.active.x,q,strict=True)]

def probe(records,bank):
    count=len(bank)
    first=[]
    for b,m in records:
        if cohort(b)!='odd':continue
        for i in np.flatnonzero(m.empty.any(1)&(b.run==1)):
            base=np.stack([m.mu[i],m.sd[i]],axis=1)
            q=np.where(m.empty[i,:,None],bank,base)
            x=m.active.x[i]
            z=(x[None,:,:]-q[:,None,:,0])/q[:,None,:,1]
            n=np.full(count,b.n[i])
            pred=batch(z.reshape(-1,2),n,feedback=1.5)
            first.append(pred[:,1]==n)
    return np.array(first)

def fit_x(records,y_only):
    branches=[];trials=0;included=0
    for b,m in records:
        if cohort(b)=='even':continue
        z=standardize(m,y_only)
        for i in np.flatnonzero(m.empty[:,0]&(b.run==1)):
            steps=z[i][:,1]
            x=np.cumsum(steps*(.5*.04/1.5))
            q=constraints(trials,m.active.x[i][:,0],x)
            branches.extend(q);included+=int(bool(q));trials+=1
    q=solve(branches)
    return dict(trials=trials,included=included,**q)

def rounded(x):
    fmt=lambda w:float(f'{w:.6g}')
    return np.array([[fmt(m),1/fmt(1/s)] for m,s in x])
def score(records,states,prev):
    out=[]
    for b,m in records:
        full,_=terminal(m,prev)
        candidates={k:standardize(m,q) for k,q in states.items()}
        candidates['samples']=trajectories(m,full)
        state=np.array(['warm','x','y','both'])[m.empty[:,0].astype(int)+2*m.empty[:,1].astype(int)]
        for name,z in candidates.items():
            pred=batch(np.concatenate(z),b.n,feedback=1.5)
            if name=='cold':np.testing.assert_array_equal(pred,m.prediction)
            if name!='samples':np.testing.assert_array_equal(pred[state=='warm'],m.prediction[state=='warm'])
            for i in np.flatnonzero(b.run==1):
                s,t=pred[i]
                out.append(dict(person=b.person,visit=b.visit,trial=i+1,part=cohort(b),state=state[i],
                                model=name,n=1,tick=int(t==b.n[i]),side=int(s==b.actual[i]),
                                exact=int(t==b.n[i] and s==b.actual[i]),up=int(s==3),
                                observed_up=int(b.actual[i]==3),open=int(t<0)))
    return pd.DataFrame(out)

def run(base,tmp,dest):
    names,bank,prev,targets=collect(base)
    index=names.index(PRIMARY);state=bank[index]
    q=pd.read_csv(ROOT/'results/S103/calibration.csv',float_precision='round_trip').set_index('task').loc['MIOSA2']
    y=COLD.copy();y[1]=[q.mu,q.sd]
    matching=probe(targets,bank)
    count=matching.sum(0)
    matches=np.flatnonzero(count==count.max())
    print('named',len(names),'distinct',len(np.unique(bank,axis=0)),'primary',state,'n',len(matching),
          'score',count[index],'ahead',sum(count>count[index]),'ties',sum(count==count[index]),'max',count.max(),len(matches))
    print('best',[(names[j],bank[j].tolist()) for j in matches[:3]])
    x=fit_x(targets,y)
    print('estimated X',x)
    both=y.copy();both[0]=[x['mu'],x['sd']]
    states=dict(cold=COLD,terminal=state,rounded=rounded(state),y_only=y,separate=both)
    if len(matches)==1:states['odd_selected']=bank[matches[0]]
    v=score(targets,states,prev)
    keys=['part','model','state'];cols=['n','exact','tick','side','up','observed_up','open']
    dest.mkdir(exist_ok=True,parents=True);tmp.mkdir(exist_ok=True,parents=True)
    v.to_csv(tmp/'entry.csv.gz',index=False)
    v.groupby(keys)[cols].sum().reset_index().to_csv(dest/'events.csv',index=False)
    print(v[(v.part!='source')&(v.state!='warm')].groupby(['part','model'])[cols].sum().to_string())
    candidate=pd.DataFrame([dict(p=p,v=v,task=t,run=r,match=count[k],primary=k==index,selected=len(matches)==1 and k==matches[0],
            in_train=t=='MIOSA2' and p%2==1 and (p,v)!=(1,1),in_eval=t=='MIOSA2' and p%2==0,
            total=len(matching),d_mu=abs(bank[k,1,0]-q.mu),d_sd=abs(bank[k,1,1]-q.sd))
            for k,(p,v,t,r) in enumerate(names)])
    candidate.to_csv(tmp/'bank.csv.gz',index=False)
    c=candidate.groupby(['task','run','primary','selected','in_train','in_eval','match','total'])
    c.agg(candidates=('p','size'),smallest_delta_mu=('d_mu','min'),smallest_delta_sd=('d_sd','min')).reset_index().to_csv(dest/'bank.csv',index=False)
    pd.DataFrame([dict(model=k,mu_x=h[0,0],sd_x=h[0,1],mu_y=h[1,0],sd_y=h[1,1]) for k,h in states.items()]).to_csv(dest/'params.csv',index=False)
    pd.DataFrame([x]).to_csv(dest/'x.csv',index=False)
    pd.DataFrame([dict(candidates=len(bank),unique=len(np.unique(bank,axis=0)),clocks=len(matching),
          primary=count[index],higher=sum(count>count[index]),equal=sum(count==count[index]),
          best=count.max(),ntop=len(matches))]).to_csv(dest/'rank.csv',index=False)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
