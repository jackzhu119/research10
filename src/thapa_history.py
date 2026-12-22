"""S235. Strict previous-choice baselines, no test adaptation or row compression."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from thapa_audit import trials,KEY,ROOT
from stats_common import describe,holm

MODELS=['uniform','marginal','transition','rank','position']
SIGNS=np.array([[1,1,1],[1,-1,-1],[-1,-1,1],[-1,1,-1]])
def recency(sequence,k=4):
    """Each row maps a candidate to a rank distribution given only the strict past."""
    order=[]
    for x in sequence[::-1]:
        if x not in order:order.append(x)
        if len(order)==k:break
    q=np.zeros((k,k))
    for j,a in enumerate(order):q[a,j]=1.
    if len(order)<k:q[q.sum(1)==0,len(order):]=1/(k-len(order))
    return q

def streamed(t,bridge=False):
    rs=[]
    for key,g in t.groupby(KEY,sort=False):
        prefix=[];segment=0
        for a in g.itertuples():
            if not a.valid:
                if not bridge:prefix=[];segment+=1
                continue
            rs.append((a.Index,segment,len(prefix),prefix[-1] if prefix else -1,
                       prefix[-2] if len(prefix)>1 else -1,recency(prefix)))
            prefix.append(a.y)
    index,segment,length,prev,prev2,perms=zip(*rs)
    u=t.loc[list(index)].assign(segment=segment,depth=length,previous=prev,previous2=prev2)
    return u,np.stack(perms)

def smoothed(x):
    a=x+.5
    return a/a.sum(axis=-1,keepdims=True)
def train(tr,ranks):
    a=np.bincount(tr.y,minlength=4)
    b=np.zeros((4,4));idx=tr.previous>=0
    np.add.at(b,(tr.previous[idx],tr.y[idx]),1.)
    c=ranks[np.arange(len(tr)),tr.y][idx].sum(0)
    return smoothed(a),smoothed(b),smoothed(c)

def predicted(t,bridge=False):
    u,r=streamed(t,bridge);k=u.day.eq(1)
    result=[]
    for p,h in u[~k].groupby('person'):
        sel=(u.person==p)&k
        a,b,c=train(u[sel],r[sel])
        other=u[(u.person!=p)&k]
        slots=np.zeros((1+int(t.trial.max()),4))
        np.add.at(slots,(other.trial,other.y),1.)
        q=smoothed(slots)[h.trial]
        rtest=r[(u.person==p)&~k]
        pred=np.stack([np.full_like(q,.25),np.tile(a,(len(h),1)),np.where((h.previous>=0).to_numpy()[:,None],b[h.previous],a),rtest@c,q],1)
        np.testing.assert_allclose(pred.sum(-1),1.,rtol=0,atol=1e-12)
        result.append((h,pred))
    return pd.concat([h for h,q in result]),np.concatenate([q for h,q in result])

def credits(scores,y):
    y=np.asarray(y,int);s=np.asarray(scores,float)
    v=np.isclose(s,s.max(-1,keepdims=True),rtol=0,atol=1e-12)
    return np.take_along_axis(v,y[...,None],axis=-1)[...,0]/v.sum(-1)

def grade(u,q):
    y=u.y.to_numpy(int)
    z=np.stack([credits(m,y) for m in q.transpose(1,0,2)],1)
    l=np.log(q[np.arange(len(u)),:,y])
    side=q@SIGNS;true=SIGNS[y]
    binary=.5+.5*np.sign(np.where(abs(side)<1.e-12,0,side))*true[:,None,:]
    return z,l,binary

def summary(u,q,name):
    acc,ll,binary=grade(u,q)
    for group,keep in [('later',u.previous>=0),('first',u.previous<0),('all',u.previous>=-1)]:
        for pid in sorted(u.person.unique()):
            k=((u.person==pid)&keep).values
            if not k.any():continue
            for j,method in enumerate(MODELS):
                yield dict(cohort=name,subset=group,person=pid,method=method,n=k.sum(),
                   accuracy=acc[k,j].mean(),nats_uniform=(ll[k,j]+np.log(4)).mean(),
                   side=binary[k,j,0].mean(),height=binary[k,j,1].mean(),water=binary[k,j,2].mean())

def corrected(ch):
    a=pd.DataFrame([dict(test=k,**describe(v.dropna().values))for k,v in ch.items()])
    for key in ['p','sign_p']:a['holm_'+key]=holm(a[key].fillna(1))
    return a

def main(base):
    private=base/'s235';private.mkdir(exist_ok=True)
    out=ROOT/'results/S235';out.mkdir(exist_ok=True)
    primary=trials(base);rows=[]
    for name,t in [('primary',primary),('mat',trials(base,mode='mat')),('bridged',primary)]:
        u,q=predicted(t,bridge=name=='bridged')
        rows+=list(summary(u,q,name))
        np.savez_compressed(private/(name+'.npz'),index=u.index,models=MODELS,probs=q,previous=u.previous,
                              y=u.y,person=u.person,segment=u.segment)
    a=pd.DataFrame(rows);a.to_csv(private/'people.csv',index=False)
    b=a[(a.cohort=='primary')&(a.subset=='later')]
    fields=['accuracy','nats_uniform','side','height','water']
    g=a.groupby(['cohort','subset','method'])
    h=g[fields].mean()
    h['n']=g.n.sum();h['people']=g.person.size();h.to_csv(out/'summary.csv')
    u=b.pivot(index='person',columns='method',values='accuracy')
    v=b.pivot(index='person',columns='method',values='nats_uniform')
    w=corrected(dict(transition_log=v.transition-v.marginal,rank_log=v['rank']-v.marginal,
            transition_accuracy=u.transition-u.marginal,rank_accuracy=u['rank']-u.marginal,transition_minus_rank_log=v.transition-v['rank']))
    w.to_csv(out/'tests.csv',index=False)
    adj,_=streamed(primary);adj=adj[adj.previous>=0]
    paths=[]
    for name,sub in [('training',adj[adj.day==1]),('held',adj[adj.day>1])]:
        y=sub.y.values;p=sub.previous.values
        rel=SIGNS[y]*SIGNS[p]
        paths.append(dict(cohort=name,pairs=len(sub),same=(y==p).sum(),opposite=((y-p)%4==2).sum(),same_side=(rel[:,0]>0).sum(),
           same_height=(rel[:,1]>0).sum(),same_water=(rel[:,2]>0).sum(),all_four=sub.groupby(KEY).y.nunique().eq(4).sum(),
           runs=sub.groupby(KEY).ngroups))
    pd.DataFrame(paths).to_csv(out/'adjacency.csv',index=False)
    sup,_=streamed(primary)
    freq=pd.crosstab([sup.person,sup.day],sup.y)
    held=freq[freq.index.get_level_values('day')>1].groupby(level=0).sum()
    tr=freq.xs(1,level=1).loc[held.index]
    def fractions(a):return a.div(a.sum(axis=1),axis=0)
    diff=fractions(held)-fractions(tr)
    change=pd.DataFrame(dict(train=fractions(tr).mean(),later=fractions(held).mean(),
         signed=diff.mean(),absolute=diff.abs().mean(),max_abs=diff.abs().max()))
    change.loc['TV']=[np.nan,np.nan,np.nan,diff.abs().sum(1).mean()/2,diff.abs().sum(1).max()/2]
    change.to_csv(out/'frequency.csv')
    diff.to_csv(private/'frequency.csv')
    sup['cohort']=np.where(sup.day==1,'train','later')
    sup.groupby(['cohort','depth']).size().rename('rows').to_csv(out/'depth.csv')
    print(pd.DataFrame(paths).to_string(index=False))
    print(h.loc['primary','later'].round(4).to_string());print(w[['test','n','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
