"""S376–7. Analyze the recorded identity channel separately from cue and EEG.

Integrate the last item of the unobserved first pass out of the transition
kernel. A one-step output lag is not necessarily a one-step washout.
"""
from pathlib import Path
import os
from functools import lru_cache
from itertools import permutations
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from appliance import ROOT, load_records, streams, parse
from appliance_shuffle import proposal, push

BASE=Path(os.environ.get('SHM','/dev/shm/r10tmp'))
LCD=('DL','EL','TV')
PHASE={'DL':'CQ','EL':'CQ','TV':'LQ','BS':'Q','AC':'C'}


def tab(n,key,rows):
    out=ROOT/'results'/('S'+str(n))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/(key+'.csv'),index=False,float_format='%.12g')


def blocks(d,g,p):
    return [f for v in streams(d[g]) if v['source'][0][4]==p
            for f in parse(v)[0] if f.eligible]


def cues(d):
    tally=[];erasure=[];slot=[];gaps=[];audit=[]
    for g,stages in PHASE.items():
        for p in stages:
            fs=blocks(d,g,p)
            k=fs[0].k
            a=np.array([f.passes for f in fs])
            y=np.array([f.cue for f in fs])
            b=dict(g=g,phase=p,persons=len({f.person for f in fs}),blocks=len(fs),classes=k)
            # Observer inputs start strictly after marker 12. Eligibility is for reporting only.
            s=np.array([f.slots for f in fs])
            z=np.array([f.y for f in fs],bool)
            times=np.array([f.ticks for f in fs])
            meta=np.full(10*k,1/k)
            meta[0]=1
            meta[1:k]=0
            t=np.broadcast_to(meta,z.shape)
            def auc(v):
                assert v.shape==z.shape
                n=z.sum();m=z.size-n
                return (rankdata(v.ravel())[z.ravel()].sum()-n*(n+1)/2)/(n*m)
            tally.append({**b,'first_correct':int((a[:,0,0]==y).sum()),
                  'two_last_equal':int((a[:,0,-1]==a[:,1,-1]).sum()),
                  'first_only_auc':auc((t==1).astype(float)),
                  'first_pass_auc':auc(t),'naive_fraction':1/k,
                  'timed_events':int(z.size),'target_events':int(z.sum()),
                  'median_soa_ms':np.median(np.diff(times))*2,
                  'min_soa_ms':int(np.diff(times).min())*2,'max_soa_ms':int(np.diff(times).max())*2,
                  'median_mark12_to_first_ms':np.median([f.ticks[0]-f.stimulation for f in fs])*2})
            for r in range(1,k+1):
                keep=a[:,0,r:]
                candidates=~(keep[:,:,None]==np.arange(1,k+1)[None,None,:]).any(axis=1)
                assert (candidates.sum(axis=1)==r).all()
                contains=candidates[np.arange(len(y)),y-1]
                erasure.append({**b,'prefix_hidden':r,'candidates':r,'contains':int(contains.sum()),
                                 'accuracy_ties':contains.mean()/r})
            for j in range(10):
                x=s[:,j]
                for u in range(k):
                    slot.append({**b,'pass':j+1,'slot':u+1,'hits':int((x==u).sum()),'fraction':(x==u).mean()})
            for lag in (1,2):
                for frm in (0,k-1):
                    lhs=a[:,0,frm]
                    for j in range(k):
                        gaps.append({**b,'lag':lag,'slotA':frm+1,'slotB':j+1,
                                'identity_equals':int((lhs==a[:,lag,j]).sum())})
            if p=='Q':
                obs=defaultdict(list)
                for v in streams(d[g]):
                    if v['source'][0][4]!='Q':continue
                    fs1=parse(v)[0]
                    invalid=[f for f in fs1 if not f.eligible]
                    if not fs1:obs['missing_frame',None].append(None)
                    for f in invalid:
                        obs['partial_sequence',len(f.digits)].append(f.cue==f.digits[0] if f.digits and f.cue else None)
                for (reason,length),eligible in obs.items():
                    audit.append(dict(g=g,phase=p,reason=reason,events=length,files=len(eligible),
                                 independent_cue=sum(t is not None for t in eligible),first_correct=eligible.count(True)))
    for key,values in zip(('coverage','erasure','slot','transition','exceptions'),(tally,erasure,slot,gaps,audit)):
        tab(376,key,values)


@lru_cache(None)
def channel(k,d):
    # C = first digit of first pass. L = last digit of first pass.
    if k<3:raise ValueError('End of a two-element pass may change under repair.')
    p=proposal(k,d)
    joint=np.zeros((k,k))
    for s,w in p.items():
        joint[s[0]-1,s[-1]-1]+=w
    emitted=list(p)
    kernel=np.array([[m[s] for s in emitted]for m in [push(p,b) for b in range(1,k+1)]])
    q=joint@kernel
    prior=joint.sum(1)
    posterior=q/q.sum(0)
    # Last-symbol propagation. Equal rows guarantee marginal washout after two passes.
    last=np.array([a[-1] for a in emitted])[:,None]==np.arange(1,k+1)
    transition=kernel@last
    assert np.allclose(transition,transition[0])
    assert np.allclose(q.sum(1),prior)
    assert np.allclose((joint@transition)/prior[:,None],transition[0])
    information=(q*np.log2(posterior/prior[:,None])).sum()
    return prior,dict(zip(emitted,posterior.T)),dict(k=k,law=d,mutual_information_bits=information,
          prior_top1=prior.max(),next_top1=q.max(axis=0).sum(),
          min_posterior=posterior.min(),max_posterior=posterior.max(),
          max_last_row_gap=np.ptp(transition,axis=0).max())


def paired_summary(deltas,people,group,random_state,draws=10000):
    rng=np.random.default_rng(random_state)
    # Rows are per person and columns are held trials' total log gains
    # after circularly shifting the within-person instruction sequence.
    tags=np.array([u[0] for u in people])
    sets=[np.flatnonzero(tags==g) for g in sorted(set(tags))] if group=='LCD' else [np.flatnonzero(tags==group)]
    ids=np.concatenate(sets)
    dif=np.array([q[0] for q in deltas])
    observed=dif[ids].mean()
    boot=sum(dif[rng.choice(i,size=(draws,len(i)))].sum(1) for i in sets)/len(ids)
    perm=sum(deltas[i][rng.integers(len(deltas[i]),size=draws)] for i in ids)/len(ids)
    return dict(mean_bits=observed,ci025=np.quantile(boot,.025),ci975=np.quantile(boot,.975),
                null_mean=perm.mean(),shift_p=(1+(perm>=observed-1e-13).sum())/(1+draws))


def score(d):
    out=[];byp=[];laws=[];prior_check=[]
    for k in [4,6]:
        for law in ('F','U'):laws.append(channel(k,law)[2])
    for g in PHASE:
        p='C' if g=='AC' else 'Q'
        fs=blocks(d,g,p)
        k=fs[0].k
        if g in LCD:
            cal=blocks(d,g,PHASE[g][0])
            h=np.bincount([a.cue-1 for a in cal],minlength=k)+.5
            prob=h/h.sum()
            yt=np.array([a.cue-1 for a in fs])
            prior_check.append(dict(g=g,calibration=len(cal),test=len(yt),majority=(yt==prob.argmax()).mean(),
                         prior_logloss=-np.log2(prob[yt]).mean(),uniform_logloss=np.log2(k)))
        for law in ['F','U']:
            prior,M,_=channel(k,law)
            for j in range(1,10):
                for person in sorted({a.person for a in fs}):
                    sub=[a for a in fs if a.person==person]
                    yy=np.array([a.cue-1 for a in sub])
                    x=[a.passes[j] for a in sub]
                    prob=np.stack([M[t]for t in x])
                    win=np.isclose(prob,prob.max(1,keepdims=True),rtol=0,atol=1e-13)
                    top=(win/win.sum(1,keepdims=True))[np.arange(len(yy)),yy]
                    hit=(np.array(x)[:,0]-1==yy)
                    gain=np.log2(prob/prior[None])
                    mat=(np.arange(len(yy))[:,None]+np.arange(len(yy)))%len(yy)
                    shifts=gain[np.arange(len(yy)),yy[mat]].mean(axis=1)
                    byp.append(dict(g=g,person=person,law=law,visible_from=j+1,n=len(sub),
                        first=hit.mean(),n_hits=hit.sum(),balanced_first=np.mean([hit[yy==u].mean() for u in np.unique(yy)]),
                        top=top.mean(),baseline_top=(yy==prior.argmax()).mean() if law=='F' else 1/k,delta=shifts))
    frame=pd.DataFrame(byp)
    for group in list(PHASE)+['LCD']:
        z=frame[frame.g.isin(LCD) if group=='LCD' else frame.g==group]
        for (law,j),r in z.groupby(['law','visible_from']):
            c=paired_summary(list(r.delta),list(zip(r.g,r.person)),group,377000+int(j))
            out.append(dict(g=group,law=law,visible_from=j,blocks=r.n.sum(),persons=len(r),hits=r.n_hits.sum(),
                     first=r['first'].mean(),balanced_first=r.balanced_first.mean(),posterior_top1=r.top.mean(),
                     baseline_top1=r.baseline_top.mean(),**c))
    tab(377,'forecast',out)
    tab(377,'population',laws)
    tab(377,'priors',prior_check)


if __name__=='__main__':
    d=load_records(BASE/'s281')
    cues(d)
    score(d)
