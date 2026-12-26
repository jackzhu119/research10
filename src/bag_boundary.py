"""S383. Recover endpoint contrast from unordered, equal-count candidate sums.

Input shape of origin() is candidates x time x channels. There is no per-flash
access. The required scale is a single nominal interval per dataset.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from first_order import BASE,LCD,blocks,load_records,tab
from appliance_eeg import idx,interval

LAG={'DL':66,'EL':66,'TV':68,'BS':71}
OUT=BASE/'s383out'


def origin(sums,spacing):
    t=sums.shape[1]
    if not 0<spacing<t:raise ValueError('requires overlap')
    total=sums.sum(0)
    contrast=total[:-spacing]-total[spacing:]
    return np.einsum('ctd,td->c',sums[:,:-spacing],contrast)


def aggregate(x,t,ids):
    w=x[np.array(t)[:,None]+np.arange(400)]
    # one exemplar per candidate per pass
    n=len(ids)//10
    return np.stack([w[ids==j].sum(0) for j in range(n)])


def preprocess(sums):
    sums=sums.astype('float64')
    a=sums-sums.mean(axis=1,keepdims=True)
    return a-a.mean(axis=2,keepdims=True)


def argprob(score):
    q=np.isclose(score,score.max(),rtol=0,atol=1e-12)
    return q/q.sum()


def expectation(positions,ids,d,win=400):
    """White-noise point-count expectation, one channel before centering.
    Works with strictly distinct integer positions. Cross-products survive
    exactly when row and shifted row refer to the same physical sample.
    """
    if len(np.unique(positions))!=len(positions):raise ValueError('distinct ticks')
    return (win-d)*np.bincount(ids,weights=~np.isin(np.asarray(positions)-d,positions),minlength=max(ids)+1)


def simulate(g,frames,reps=4):
    out=[]
    rng=np.random.default_rng(383000+list(LAG).index(g))
    d=LAG[g]
    for i,f in enumerate(frames):
        ids=np.array(f.digits)-1
        k=f.k
        n=len(ids)
        positions=np.array(f.ticks)-f.ticks[0]
        fixed=np.arange(n)*d
        ref=expectation(fixed,ids,d)
        assert np.all(ref==(400-d)*np.eye(k)[ids[0]])
        # Raw white noise generated before any markers are applied, then reused
        # for constant-interval and observed-interval conditions. No target effect.
        for j in range(reps):
            a=rng.standard_normal((max(fixed[-1],positions[-1])+400,31))
            b=aggregate(a,fixed,ids)
            c=aggregate(a,positions,ids)
            # Independent disjoint iid sums have the exact N(0,10 I) law.
            z=rng.standard_normal((k,400,31))*np.sqrt(10)
            views={'fixed_raw':b,'fixed':preprocess(b),'recorded':preprocess(c),'disjoint':preprocess(z)}
            for method,sums in views.items():
                out.append(outcome(g,method,f,j,sums,d))
    OUT.mkdir(parents=True,exist_ok=True)
    result=pd.DataFrame(out)
    result.to_csv(OUT/('null_'+g+'.csv'),index=False)
    print(g,reps,len(frames),result.groupby('view').first_hit.mean().round(4).to_dict(),flush=True)


def outcome(g,method,f,rep,sums,d):
    a=origin(sums,d)
    b=origin(sums[:,::-1],d)
    i=f.digits[0]-1
    y=f.cue-1
    p=argprob(a);q=argprob(b)
    unit=(400-d)*sums.shape[-1]
    return dict(g=g,view=method,person=f.person,key=f.stream,rep=rep,k=f.k,
        first_hit=p[i],last_hit=q[f.digits[-1]-1],command=p[y],label=y,
        first_score=a[i]/unit,other_score=(a.sum()-a[i])/((f.k-1)*unit),
        **{'p'+str(j):v for j,v in enumerate(p)})


def real(g,frames):
    rows=[]
    for f in frames:
        with np.load(BASE/'s383features'/g/(f.stream+'.npz')) as a:z=preprocess(a['sums'])
        rows.append(outcome(g,'real',f,-1,z,LAG[g]))
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/('real_'+g+'.csv'),index=False)
    print(g,len(rows),pd.DataFrame(rows)[['first_hit','last_hit','command']].mean().round(4).to_dict(),flush=True)


def summary(which):
    rows=[];effects=[];cond=[]
    d=pd.concat([pd.read_csv(OUT/(w+'_'+g+'.csv')) for g in LAG for w in which],ignore_index=True)
    for (g,m,p),r in d.groupby(['g','view','person']):
        k=int(r.k.iloc[0])
        # Exact average over distinct within-person permutations excluding fixed points
        # at the scored position, including imbalanced cue priors.
        probs=r[['p'+str(i)for i in range(k)]].to_numpy()
        freq=np.bincount(r.label,minlength=k)
        rounds=len(r)/r.key.nunique()
        expected=((probs@(freq/rounds)-r.command)/(r.key.nunique()-1)).mean()
        cond.append(dict(g=g,view=m,person=p,n=r.key.nunique(),first=r.first_hit.mean(),
           last=r.last_hit.mean(),command=r.command.mean(),reassigned=expected,
           first_score=r.first_score.mean(),other_score=r.other_score.mean()))
    v=pd.DataFrame(cond)
    for g in [*LAG,'LCD']:
        r=v[v.g.isin(LCD) if g=='LCD' else v.g==g]
        for m,z in r.groupby('view'):
            i=idx(g,z.g,seed=383)
            for col in ['first','last','command','reassigned','first_score','other_score']:
                rows.append(dict(g=g,view=m,statistic=col,persons=len(z),blocks=z.n.sum(),**interval(z[col].to_numpy(),i)))
            effects.append(dict(g=g,view=m,contrast='correct_minus_reassigned',**interval((z.command-z.reassigned).to_numpy(),i)))
        if 'null' in which:
            for a,b in [('recorded','disjoint'),('fixed','recorded')]:
                t=r.pivot(index=['g','person'],columns=['view'],values='first')
                effects.append(dict(g=g,view=a,contrast=a+'_minus_'+b,
                             **interval((t[a]-t[b]).to_numpy(),idx(g,t.index.get_level_values('g'),seed=383))))
    tab(383,'accuracy',rows)
    tab(383,'contrasts',effects)


if __name__=='__main__':
    op=sys.argv[1]
    if op=='summary':summary(sys.argv[2:] or ['null','real'])
    else:
        data=load_records(BASE/'s281')
        for g in sys.argv[2:]:
            {'null':simulate,'real':real}[op](g,blocks(data,g,'Q'))
