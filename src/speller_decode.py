"""S283 matched displays. Two unknown commands, externally fitted projection.

No empirical-Bayes position prior inside scoring. Only the stimulus matrix,
response filter, time windows and group labels enter the pair likelihood.
A delayed first choice is not a causal prediction at that earlier visit.
"""
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import sys,json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.covariance import oas
from sklearn.metrics import roc_auc_score
from difference_code import residual,design
from speller_native import LLP,MIX,ROOT
from speller_windows import SCALP,HORIZONS
from stats_common import describe,holm

@dataclass(frozen=True)
class Weights:
    effect: np.ndarray
    w: np.ndarray
    q: float
    shrink: float

    def twice_precision(self):
        return Weights(self.effect,self.w*2,self.q*2,self.shrink)

def train(x,y):
    """Least squares response and a common OAS residual covariance."""
    if x.ndim!=2 or y.ndim!=1 or len(x)!=len(y)or not np.isfinite(x).all():raise ValueError
    ss=y@y
    if ss<=0:raise ValueError('unidentified')
    effect=y@x/ss
    cov,shrink=oas(x-y[:,None]*effect,assume_centered=True)
    w=np.linalg.solve(cov,effect)
    q=float(w@effect)
    assert np.isfinite(q)and q>=0
    return Weights(effect,w,q,float(shrink))

def logits(x,z,b,g,fit,paired):
    """Project out separate group-specific means. Compute 1024 logits via Gram matrix."""
    if not (x.shape==z.shape and len(b)==len(x)==len(g)):raise ValueError
    a=residual(b,g)
    if not np.all(np.isfinite(x))or not np.all(np.isfinite(z)):raise ValueError
    q=fit.q
    G=a.T@a
    v=np.diag(G)
    if paired:
        u=a.T@(residual(x-z,g)@fit.w)
        l=u[:,None]-u[None,:]-.5*q*(v[:,None]+v[None,:]-2*G)
        assert np.allclose(l.diagonal(),0,atol=1e-9)
        np.fill_diagonal(l,0.)
    else:
        r=a.T@(residual(x,g)@fit.w)-.5*q*v
        t=a.T@(residual(z,g)@fit.w)-.5*q*v
        l=r[:,None]+t[None,:]
    return l

def hit(logit,index):
    best=logit==logit.max()
    return float(best[index]/np.count_nonzero(best))

def outcome(logit,i,j):
    k=len(logit)
    assert logit.shape==(k,k)and np.isfinite(logit).all()
    logp=logit-logsumexp(logit)
    a=logsumexp(logp,axis=1);b=logsumexp(logp,axis=0)
    return dict(both=hit(logit,(i,j)),first=hit(a,i),second=hit(b,j),
        marginal=.5*(hit(a,i)+hit(b,j)),joint_loss=-logp[i,j]/np.log(2),
        first_loss=-a[i]/np.log(2),second_loss=-b[j]/np.log(2),
        p_equal=np.exp(logsumexp(np.diag(logp))),diag_range=float(np.ptp(np.diag(logit))),
        support=int((logit==logit.max()).sum()))

def pair_records(base,k):
    book=design(base)
    # Read choices for training or evaluation only, separately from the response arrays.
    data=json.loads((base/'s282native/designs.json').read_bytes())
    expected={(r['subject'],r['session'],r['run']*7+r['unit']):r for r in data if r['dataset']==k}
    paths=list((base/'s283features').glob(f'wave-{k}-*/*.npz'))
    assert len(paths)==(342 if k==LLP else 360)
    files={}
    for f in paths:
        with np.load(f,allow_pickle=False)as q:
            key=tuple(int(q[z])for z in ('subject','session','run'))
            assert key not in files
            files[key]=f
    assert set(files)=={(s,h,p//7)for s,h,p in expected}
    for s,h in sorted(set((s,h)for s,h,t in files)):
        used=sorted({v for a in range(13 if k==LLP else 20)for v in [a//7,(a+50)//7]})
        current={}
        for j in used:
            with np.load(files[s,h,j],allow_pickle=False)as q:
                current[j]={name:q[name]for name in ('post','pre','groups','keep')}
        for p in range(13 if k==LLP else 20):
            pair=[p,p+50]
            d=[expected[s,h,q]for q in pair]
            b,g,ids=book[p]
            a=[int(np.flatnonzero(ids==r['symbol']).item())for r in d]
            u,v=[{m:x[q%7]for m,x in current[q//7].items()}for q in pair]
            for choice,r,w in zip(a,d,[u,v]):
                assert np.array_equal(g,w['groups'])and np.array_equal(b[:,choice],r['target'])
                assert np.array_equal(g,r['group'])
            meta=dict(person=s,session=h,position=p,scope=d[0]['scope'],same=int(a[0]==a[1]))
            yield meta,b,g,a[0],a[1],u,v,ids

def response(d,view):
    z=d['pre'if view=='pre'else 'post']
    return z[:,:,[19]if view=='eog'else SCALP].reshape(len(z),-1).astype(float)

def fitted(base):
    records=list(pair_records(base,LLP))
    assert len(records)==494
    fits={}
    for view in ('post','pre','eog'):
        x=[];y=[];raw=[];truth=[]
        for _,b,g,i,j,u,v,_ in records:
            mask=u['keep'][-1]&v['keep'][-1]
            if not mask.all():continue
            r=residual(response(u,view),g);s=residual(response(v,view),g)
            a=residual(b,g)
            x.append(r-s);y.append(a[:,i]-a[:,j])
            if view=='post':
                raw.extend([r,s]);truth.extend([a[:,i],a[:,j]])
        fits[view]=train(np.vstack(x),np.concatenate(y))
        if view=='post':fits['separate']=train(np.vstack(raw),np.concatenate(truth))
    return fits

def prior_tables(base):
    raw=json.loads((base/'s282native/designs.json').read_bytes())
    known={};past={}
    for r in raw:
        idx=r['run']*7+r['unit']
        if r['dataset']==LLP:
            assert known.setdefault(idx,r['symbol'])==r['symbol']
        elif r['dataset']==MIX:
            past[r['subject'],r['session'],idx]=r['symbol']
    return known,past

def schedules(meta,i,j,ids,known,past):
    h=meta['session'];s=meta['person'];p=meta['position']
    for label,bank in [('2017_roster',known),('previous_2018',{t:past[s,h-1,t]for t in [p,p+50]}if h>0 else{})]:
        def hit_one(a,t):
            return float(ids[a]==bank[t])if t in bank else 1/len(ids)
        f=hit_one(i,p);v=hit_one(j,p+50)
        yield dict(**meta,method=label,first=f,second=v,both=f*v,marginal=(f+v)/2,
                   available_first=int(p in bank),available_second=int(p+50 in bank))

def evaluate(base,fits):
    rows=[];rosters=[];parity=[];missing=[]
    known,past=prior_tables(base)
    for meta,b,g,i,j,u,v,ids in pair_records(base,MIX):
        rosters.extend(schedules(meta,i,j,ids,known,past))
        if not (u['keep'][-1]&v['keep'][-1]).all():
            missing.append(meta);continue
        x=response(u,'post');z=response(v,'post')
        # Common injected stress. One other column, deterministic, not used
        # by either decoder. No change to the clean model or test roster.
        other=next(t for t in range(len(ids))if t not in (i,j))
        a=b[:,other,None]*fits['separate'].effect
        configs=[
            ('paired',x,z,fits['post'],True),
            ('separate',x,z,fits['separate'],False),
            ('paired_direction',x,z,fits['post'].twice_precision(),False),
            ('stress_paired',x+a,z+a,fits['post'],True),
            ('stress_separate',x+a,z+a,fits['separate'],False)]
        for view in ['eog','pre']:
            configs.append((view,response(u,view),response(v,view),fits[view],True))
        for index,horizon in enumerate(HORIZONS):
            valid=u['keep'][index]&v['keep'][index]
            assert np.any(valid)and not valid[horizon:].any()
            z0=None
            # Full-window rotation only. Never rotate unseen rows into a prefix.
            candidates=configs.copy()
            if horizon==68:candidates.append(('shift',np.roll(x,34,axis=0),np.roll(z,34,axis=0),fits['post'],True))
            for method,w,r,fit,paired in candidates:
                l=logits(w[valid],r[valid],b[valid],g[valid],fit,paired)
                if method=='paired':z0=l
                if method=='stress_paired':
                    delta=np.max(np.abs(l-z0))
                    if delta>=1e-8:raise ValueError('invariance failure')
                    parity.append(float(delta))
                rows.append(dict(**meta,horizon=horizon,method=method,observed=int(valid.sum()),**outcome(l,i,j)))
    assert len(rosters)==2*720
    print('skips',len(missing),'max stress logit change',max(parity))
    return pd.DataFrame(rows),pd.DataFrame(rosters),missing,max(parity)

def report(d,r):
    stats=[];priors=[];tests=[];cal=[]
    fields=['both','first','second','marginal','joint_loss','first_loss','second_loss','p_equal']
    for part,mask in [('all',d.index==d.index),('same',d.same==1),('changed',d.same==0),
       ('first_session',d.session==0),('earlier_available',d.session>0),('ref',d.scope=='ref'),('rep',d.scope=='rep')]:
        for (horizon,method),w in d.loc[mask].groupby(['horizon','method']):
            people=w.groupby('person')[fields].mean()
            stats.append(dict(part=part,horizon=horizon,method=method,n=len(people),pairs=len(w),
                min_windows=int(w.observed.min()),max_windows=int(w.observed.max()),
                **people.mean().to_dict(),pooled_both=w.both.mean(),
                max_diagonal_spread=w.diag_range.max(),recovery_ties=int((w.support>1).sum())))
    for part,mask in [('all',r.index==r.index),('first_session',r.session==0),('earlier_available',r.session>0)]:
        for method,w in r.loc[mask].groupby('method'):
            priors.append(dict(part=part,method=method,n=w.person.nunique(),pairs=len(w),
                available_first=w.available_first.sum(),available_second=w.available_second.sum(),
                **w.groupby('person')[['first','second','both','marginal']].mean().mean().to_dict()))
    for (h,method),w in d.groupby(['horizon','method']):
        if w.same.nunique()!=2:continue
        y=w.same.to_numpy();p=w.p_equal.to_numpy()
        cal.append(dict(horizon=h,method=method,total=len(w),positives=int(y.sum()),brier=np.mean((y-p)**2),
             auc=roc_auc_score(y,p),predicted_equal=p.mean(),actual=y.mean()))
    a=d[d.horizon==68].groupby(['person','method']).both.mean().unstack()
    for method in ('uniform','shift','separate'):
        x=a['paired']-(a[method] if method!='uniform'else 1/1024)
        tests.append(dict(contrast='paired_minus_'+method,**describe(x.to_numpy(),seed=283)))
    for col in ['p','sign_p']:
        for row,q in zip(tests,holm([z[col]for z in tests])):row['holm_'+col]=q
    return dict(performance=stats,priors=priors,equality=cal,primary=tests)

def run(base):
    target=base/'s283';target.mkdir(exist_ok=True)
    fits=fitted(base)
    for name,x in fits.items():np.savez(target/(name+'.npz'),**vars(x))
    d,r,omit,delta=evaluate(base,fits)
    d.to_csv(target/'decisions.csv',index=False)
    r.to_csv(target/'priors.csv',index=False)
    (target/'skipped.json').write_text(json.dumps(omit))
    pub=ROOT/'results/S283';pub.mkdir(exist_ok=True)
    result=report(d,r)
    result['trained']=[dict(view=name,features=len(f.w),norm_response=np.linalg.norm(f.effect),
          q=f.q,shrinkage=f.shrink,held_skips=len(omit),max_common_error=delta)for name,f in fits.items()]
    for name,rows in result.items():pd.DataFrame(rows).to_csv(pub/(name+'.csv'),index=False)

if __name__=='__main__':run(Path(sys.argv[1]))
