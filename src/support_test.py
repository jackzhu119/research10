"""S294b. Test choice recovery, keeping answer data separate from blind fitting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from support_fit import load,prepare,GROUPS,remove
from panel_native import hypotheses,ROOT
from choice_support import support
from speller_decode import train
from stats_common import describe,holm

def picks(panel,w,subtract=True):
    """The test batch can be unlabelled. No trial-position inputs."""
    out=[]
    for x in panel.X:
        z=remove(x,subtract).mean(2)@w
        size=np.linalg.norm(z,axis=1,keepdims=True)
        v=np.divide(z,size,out=np.zeros_like(z),where=size>0)
        mask=v>=v.max(1,keepdims=True)-1.e-12
        out.append(mask/mask.sum(1,keepdims=True))
    a=out[0]
    if len(out)==2:a=(a[:,:,None]*out[1][:,None,:]).reshape(len(a),-1)
    return a,out
def supervised_data(panel,y):
    """Use all calibration repeats for the stronger known-target reference."""
    result=[];response=[]
    scale=prepare(panel).scale
    for j,x in enumerate(panel.X):
        n,k,r,p=x.shape
        a=np.eye(k)[y[:,j]]
        z=remove(a)
        result.append(remove(x).reshape(-1,p)/scale)
        response.append(np.repeat(z.ravel(),r))
    return np.vstack(result),np.concatenate(response)

def outcome(a,t,y):
    chosen=np.ravel_multi_index(y.T,tuple(v.shape[1]for v in t))
    ix=np.arange(len(chosen))
    return a[ix,chosen],np.mean([x[ix,u]for x,u in zip(t,y.T,strict=True)],axis=0),chosen

def randomization(a,y,tag,seed=10943):
    """Answer bundles sampled in tandem and separately. An observational diagnostic."""
    s,n,c=a.shape
    rng=np.random.default_rng(seed)
    actual=np.take_along_axis(a,y[:,:,None],axis=-1).mean()
    out=[]
    for paired in (True,False):
        stats=[]
        for _ in range(100):
            ranks=np.argsort(rng.random((200,1 if paired else s,n)),axis=-1)
            choices=np.take_along_axis(y[None],ranks,axis=-1)
            v=a[np.arange(s)[None,:,None],np.arange(n)[None,None,:],choices]
            stats.append(v.mean((1,2)))
        values=np.concatenate(stats)
        out.append(dict(tag=tag,mode='shared'if paired else 'separate',mean=actual,
            null=values.mean(),sd=values.std(ddof=1),hi=np.quantile(values,.975),draws=len(values),
            above=(1+(values>=actual-1.e-12).sum())/(1+len(values))))
    return out
def answers(base,tag,panels):
    t=pd.read_csv(base/'s293a/trials.csv.gz')
    lookup=t.set_index(['tag','person','run','trial']).target.to_dict()
    positions={}
    for s,p in panels.items():
        k=36 if tag=='char'else 12
        y=hypotheses(k,'axis')[[lookup[j]for j in p.rows]].copy()
        if k==12:y[:,1]-=6
        positions[s]=y
    return positions

def run(base):
    d=base/'s294fits';out=ROOT/'results/S294'
    u=base/'s294out';u.mkdir(exist_ok=True)
    assert len(list(d.glob('*.npz')))==38
    facts=[];rows=[];frequencies=[];perm=[]
    for tag in GROUPS:
        panels=load(base,tag);pre=load(base,tag,'pre')
        q={};weights={};probs=[];choices=[]
        main='same'if tag=='char'else 'cross'
        for s,item in panels.items():
            assert item.rows==pre[s].rows
            with np.load(d/f'{tag}-{s}.npz',allow_pickle=False)as f:
                v={m:f[m]for m in f.files}
            weights[s]=v
            for k,w in v.items():
                q[s,k]=picks(pre[s]if k=='pre'else item,w,subtract=k!='single')
        y=answers(base,tag,panels)
        A={s:supervised_data(item,y[s])for s,item in panels.items()}
        for s,item in panels.items():
            obs=[val for j,val in A.items()if j!=s]
            w=train(np.vstack([v for v,g in obs]),np.concatenate([g for v,g in obs])).w
            weights[s]['supervised']=w
            q[s,'supervised']=picks(item,w)
            C=prepare(item).cov
            for j,yy in enumerate(y[s].T):
                f=support(np.bincount(yy,minlength=item.X[j].shape[1]))
                frequencies.append(dict(tag=tag,person=s,axis=j,**f.__dict__))
            for name,v in weights[s].items():
                a,t=q[s,name]
                hit,axis,assignment=outcome(a,t,y[s])
                denom=np.sqrt((w@C@w)*(v@C@v))
                facts.append(dict(tag=tag,person=s,model=name,trials=len(hit),accuracy=hit.mean(),axis=axis.mean(),
                                  cosine=w@C@v/denom if denom else np.nan))
                for i,(h,z)in enumerate(zip(hit,axis)):
                    rows.append(dict(tag=tag,person=s,model=name,index=i,accuracy=h,axis=z))
                if name==main:probs.append(a);choices.append(assignment)
        perm.extend(randomization(np.array(probs),np.array(choices),tag))
    t=pd.DataFrame(facts);r=pd.DataFrame(rows);freq=pd.DataFrame(frequencies)
    for k,s in [('summaries',t),('individual',r),('support',freq)]:
        s.to_csv(u/(k+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    w=t.groupby(['tag','model']).agg(n=('person','size'),trials=('trials','sum'),accuracy=('accuracy','mean'),
        axis_accuracy=('axis','mean'),cosine=('cosine','mean'),opposite=('cosine',lambda z:int((z<0).sum())))
    w.to_csv(out/'transfer.csv')
    print(w.accuracy.unstack(0).round(5))
    print(w.cosine.unstack(0).round(4))
    a=pd.DataFrame(perm)
    a.to_csv(out/'permutation.csv',index=False)
    print(a.round(5).to_string(index=False))
    freq.groupby('tag').agg(panels=('axis','size'),diversity=('distinct','mean'),min_items=('distinct','min'),
        power=('second','mean'),cubic=('third','mean'),min_cubic=('third','min'),min_distance2=('free_distance2','min')).to_csv(out/'prevalence.csv')
    m=pd.read_csv(d/'blind.csv')
    m.groupby('tag').agg(n=('held','size'),min_gap=('gap_ms','min'),min_scale=('scale','min'),max_scale=('scale','max'),
        median_dominance=('max_weight','median'),max_dominance=('max_weight','max')).to_csv(out/'calibration.csv')
    tests=[]
    for tag,z in t[t.tag!='char'].groupby('tag'):
        g=z.pivot(index='person',columns='model',values='accuracy')
        for k in ('flat','pre','fixed'):
            s=describe(g.cross-(1/36 if k=='flat'else g[k]))
            if not np.isfinite(s['p']):s['p']=1.
            tests.append(dict(tag=tag,contrast=k,**s))
    a=pd.DataFrame(tests)
    for k in ['p','sign_p']:a['holm_'+k]=holm(a[k])
    a.to_csv(out/'tests.csv',index=False)
    print(a[['tag','contrast','estimate','lo','hi','negative','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
