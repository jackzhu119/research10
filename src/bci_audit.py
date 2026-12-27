"""Offline BCI schedule audit. Requires Python 3.10+ and NumPy. Run without a file for a demo.

    python bci_audit.py
    python bci_audit.py recording.npz

Use arrays without pickle. All rows of an event bag must follow the SAME permutation.
B = decisions, E = events per decision, K = candidate codes, T = samples, C = sensors.

Required:
  epoch[B,E,T,C] raw aligned snippets. C=1 for a baseline-shifted channel
                 (half-window match); C>=8 for difference-sign matching.
  route[B,E,K]   1 if candidate k would be exposed in event e, 0 otherwise.
                 Supply sanitized identities only; never use response flags.
  target[B]      integer code in 0..K-1, evaluator only.
  person[B]      integer/string independent unit. Use a PAIR ID for simultaneous streams.
Optional:
  fold[B]        3+ groups. A unit must occur in only one. Default: sorted IDs mod 5.
  repetition[B,E] optional grouping, use only when operationally available.
                  IDs limit comparisons to the same repetition, never order it.
  ticks[B,E]     nonnegative integer onsets. Used for first-exposure and noise checks only.
  eeg[B,E], context[B,E] separated additive held scores fixed before evaluation.

The held model below has access to within-bag waveform overlap, not raw timestamps,
file names or row positions. Its cross-fitted hit rate measures *accessible*
information. It does not estimate inflation in a different model. Nominal chance
assumes a uniform guess. Use conditional_choices.py to check exposure support.
Neutralization protects only the named additive channel and requested endpoint.
It neither edits EEG nor handles hidden nonlinear interactions in a black box.
"""
import argparse
import json
import numpy as np

def _float(x,ndim,name):
    q=np.asarray(x)
    if q.ndim!=ndim or not q.size or q.dtype.kind not in 'biuf' or not np.isfinite(q).all():
        raise ValueError('expected a nonempty finite numeric array for '+name)
    return q.astype(float,copy=False)

def _id(x,n):
    q=np.asarray(x)
    if q.shape!=(n,)or q.dtype.kind not in 'iuSU':raise ValueError('need integer or string unit IDs')
    if q.dtype.kind in 'SU'and (np.char.str_len(np.char.strip(q))==0).any():
        raise ValueError('empty identity')
    return q

def prepare(route,target,person,fold=None):
    R=_float(route,3,'routing')
    n,e,k=R.shape
    if min(e,k)<2 or not np.isin(R,[0,1]).all()or not np.all(R.sum(1)>0):
        raise ValueError('every candidate needs a binary exposure pattern')
    if not np.all((R.sum(1)>0)&(R.sum(1)<e)):raise ValueError('need positive and negative events per candidate')
    if not np.all(R.sum(1)==R.sum(1)[:,:1]):
        raise ValueError('unequal exposure counts require an explicit design analysis')
    y=np.asarray(target)
    if y.shape!=(n,)or y.dtype.kind not in 'iu'or (y<0).any()or (y>=k).any():raise ValueError('invalid targets')
    u,j=np.unique(_id(person,n),return_inverse=True)
    if len(u)<3:raise ValueError('need 3 independent units for nested calibration')
    f=j%5 if fold is None else np.unique(_id(fold,n),return_inverse=True)[1]
    if len(set(f))<3 or any(len(set(f[j==i]))!=1 for i in range(len(u))):
        raise ValueError('need 3+ folds, with all events of each independent unit together')
    return R,y,j,f

def project(context,route=None):
    """Smallest L2 edit to equalize additive contributions for all candidate scores.

    Event comparison over the full bag requires route=None. A supplied [E,K]
    route must be the exact linear map used at decision time. No labels needed.
    """
    v=_float(context,1,'context')
    if route is None:return np.full_like(v,v.mean())
    r=_float(route,2,'linear route')
    if r.shape[0]!=len(v) or r.shape[1]<2:raise ValueError('incompatible routing shape')
    D=(r-r.mean(1,keepdims=True)).T
    out=v-np.linalg.pinv(D)@(D@v)
    if np.max(abs(D@out))>1e-9*max(1.,np.linalg.norm(D)*np.linalg.norm(v)):
        raise ArithmeticError('unresolved candidate contrasts')
    return out

def _one_channel(x):
    # Equality up to per-epoch offsets and the rounding of native float32 data.
    w=x[:,:,0].astype(float);n,h=w.shape
    tol=8*np.finfo('float32').eps*np.max(abs(w))
    q=np.diff(w,axis=1)
    G=np.zeros((n,n),int)
    if tol==0 or not np.any(q):return G
    p=np.argsort(q[:,0])
    r=q[p,0]
    z=q[:,1:1+h//2]
    left=np.searchsorted(r,z-tol)
    right=np.searchsorted(r,z+tol,side='right')
    for i,j in zip(*np.nonzero(left!=right)):
        lag=j+1
        for b in p[left[i,j]:right[i,j]]:
            if b==i:continue
            if np.max(abs(q[i,lag:]-q[b,:-lag]))<=tol:
                if G[i,b]:return np.zeros_like(G)
                G[i,b]=lag
    return G

def _sign(x):
    # Positive per-epoch gains and channel-specific offsets preserve sign bits.
    a=np.packbits(x[:,1:]>x[:,:-1],axis=2)
    n,L,c=a.shape
    G=np.zeros((n,n),int)
    if not np.any(np.diff(a,axis=1)):return G
    if c<=2:
        code=a[:,:,0].astype(np.uint16)
        if c==2:code=code*256+a[:,:,1]
    else:
        code=np.ascontiguousarray(a).view(np.dtype((np.void,c))).reshape(n,L)
    for right in range(n):
        i0,offset=np.nonzero((code[:,:-2]==code[right,0])&(code[:,1:-1]==code[right,1])&
                             (code[:,2:]==code[right,2]))
        for i,k in zip(i0,offset):
            if i==right or k==0 or G[i,right]:continue
            if np.array_equal(code[i,k:],code[right,:-k]):G[i,right]=k
    return G

def trace(epoch):
    """One unordered bag [E,T,C]. Return [E,2] root indicators and nearest outgoing lags.
    Zero lag means no accepted successor, not an observed zero time interval.
    """
    x=_float(epoch,3,'epoch')
    if x.shape[0]<2 or x.shape[1]<6:raise ValueError('need multiple nontrivial snippets')
    if x.shape[2]==1:G=_one_channel(x)
    elif x.shape[2]>=8:G=_sign(x)
    else:raise ValueError('use 1 or at least 8 channels')
    q=np.where(G>0,G,x.shape[1]).min(1)
    return np.column_stack([~np.any(G>0,axis=0),np.where(q==x.shape[1],0,q)]).astype(int)

def grouped_trace(x,repetition=None):
    """Limit comparisons to operational bags. Labels or times are not used."""
    if repetition is None:return trace(x)
    u=_id(repetition,len(x))
    out=np.empty((len(u),2),int)
    for j in np.unique(u):
        mask=u==j
        if mask.sum()<2:raise ValueError('need at least two epochs per repetition')
        out[mask]=trace(x[mask])
    return out

def _likelihood(x,y,q):
    vals=np.union1d(np.unique(x),np.unique(q))
    ix=np.searchsorted(vals,x)
    a=np.bincount(ix[~y],minlength=len(vals))
    b=np.bincount(ix[y],minlength=len(vals))
    # One pseudocount per training category and a shared unseen bin.
    d=1+np.sum((a+b)>0)
    v=np.log((b+1.)/(a+1.))+np.log((a.sum()+d)/(b.sum()+d))
    return v[np.searchsorted(vals,q)]

def _fit(X,y):
    # L2-penalized conditional logit with identity penalty and a Newton solve.
    target=X[np.arange(len(y)),y].sum(0)
    def loss(w):
        z=X@w
        m=z.max(1,keepdims=True)
        r=np.exp(z-m)
        return (m[:,0]+np.log(r.sum(1))).sum()-w@target+.5*(w@w),r/r.sum(1,keepdims=True)
    w=np.zeros(X.shape[-1])
    for _ in range(70):
        L,P=loss(w)
        mu=np.einsum('nk,nkd->nd',P,X)
        v=X-mu[:,None,:]
        G=mu.sum(0)-target+w
        H=np.eye(len(w))+np.einsum('nk,nki,nkj->ij',P,v,v)
        step=np.linalg.solve(H,G)
        if np.max(abs(step))<1.e-10:return w
        scale=1.
        while loss(w-scale*step)[0]>L+1.e-10-.0001*scale*(G@step):
            scale/=2
            if scale<1.e-10:raise ArithmeticError('conditional fit failed')
        w-=scale*step
    raise ArithmeticError('conditional model did not converge')

def _pool(R,x):
    u=np.einsum('nek,ne->nk',R,x)
    return u-u.mean(1,keepdims=True)

def hidden(traces,route,target,person,fold=None):
    """Out-of-unit estimates. Inner training calibration excludes the outer held fold."""
    R,y,j,h=prepare(route,target,person,fold)
    t=_float(traces,3,'trace')
    if t.shape!=R.shape[:2]+(2,) or not np.isin(t[:,:,0],[0,1]).all() or (t[:,:,1]<0).any():
        raise ValueError('trace must contain roots and successor lags')
    Y=R[np.arange(len(y)),:,y].astype(bool)
    root=_pool(R,t[:,:,0])
    d=t[:,:,1]
    out=np.zeros(root.shape)
    for g in sorted(set(h)):
        tr=h!=g;te=~tr
        lag=np.empty_like(root)
        for k in sorted(set(h)):
            pick=h==k;use=tr&~pick
            q=_likelihood(d[use],Y[use],d[pick])
            lag[pick]=_pool(R[pick],q)
        X=np.stack([root,lag],axis=2)
        scale=np.sqrt((X[tr]**2).mean((0,1)))
        X/=np.where(scale==0,1,scale)
        out[te]=X[te]@_fit(X[tr],y[tr])
    return out

def top(z):
    s=_float(z,2,'scores')
    sel=np.isclose(s,s.max(1,keepdims=True),rtol=0,atol=1e-10)
    return sel/sel.sum(1,keepdims=True)

def _auc(v,truth):
    a=v[truth];b=v[~truth]
    d=a[:,None]-b[None,:]
    return np.mean((d>1.e-10)+.5*(abs(d)<=1.e-10))

def _summary(x,people):
    z=np.array([x[people==i].mean()for i in np.unique(people)])
    return dict(unit_mean=float(z.mean()),row_mean=float(x.mean()))

def scorecheck(eeg,context,route,target,person):
    """Return counted changes under each contract. No adaptation on outcomes."""
    R,y,u,_=prepare(route,target,person)
    x=_float(eeg,2,'EEG evidence');c=_float(context,2,'separate additive context')
    if x.shape!=c.shape or x.shape!=R.shape[:2]:raise ValueError('event shape mismatch')
    truth=R[np.arange(len(y)),:,y].astype(bool)
    data={}
    for label,v in [('baseline',x),('joint',x+c),
                    ('choice_neutral',x+np.stack([project(b,r)for b,r in zip(c,R)])),
                    ('event_neutral',x+c.mean(1,keepdims=True))]:
        p=top(_pool(R,v))
        z=p[np.arange(len(y)),y]
        a=np.array([_auc(s,t)for s,t in zip(v,truth)])
        if label=='baseline':old=p;ref=a
        data[label]=dict(choice=_summary(z,u),event_auc=_summary(a,u),
            changed_top=int(np.any(p!=old,axis=1).sum()),changed_auc=int(np.count_nonzero(a!=ref)))
    return data

def replay(ticks,samples,channels,rng,same=True):
    """Surrogate white signal before slicing. Uses only observed onsets.
    Compress gaps exceeding a snippet to avoid allocating long pauses.
    """
    t=np.asarray(ticks)
    if t.ndim!=1 or t.dtype.kind not in 'iu' or (t<0).any()or (t>=2**62).any() or len(np.unique(t))!=len(t):
        raise ValueError('unique nonnegative integer onsets required')
    if not same:return rng.normal(size=(len(t),samples,channels))
    p=t.argsort()
    at=np.r_[0,np.cumsum(np.minimum(np.diff(t[p].astype(np.int64)),samples))]
    full=rng.normal(size=(at[-1]+samples,channels))
    return full[at[p.argsort(),None]+np.arange(samples)]

def audit(epoch,route,target,person,fold=None,ticks=None,eeg=None,context=None,repetition=None):
    R,y,u,h=prepare(route,target,person,fold)
    x=np.asarray(epoch)
    if x.ndim!=4 or x.shape[:2]!=R.shape[:2]:raise ValueError('expected aligned [B,E,T,C] epochs')
    if (eeg is None)!=(context is None):raise ValueError('supply both event score components')
    if ticks is not None:
        ticks=np.asarray(ticks)
        if ticks.shape!=R.shape[:2]:raise ValueError('onset shape')
    answer=dict(decisions=len(y),units=len(set(u)),candidates=R.shape[2],nominal=1./R.shape[2],folds=len(set(h)))
    def summarize(pred):
        q=top(pred)
        return dict(**_summary(q[np.arange(len(y)),y],u),tied_rows=int((q.max(1)<1).sum()))
    def observer(m):
        return dict(**summarize(hidden(m,R,y,u,h)),roots=int(m[:,:,0].sum()),
                   outgoing_links=int((m[:,:,1]>0).sum()))
    if repetition is not None and np.asarray(repetition).shape!=x.shape[:2]:
        raise ValueError('repetition shape')
    def detect(b,i):
        return grouped_trace(b,None if repetition is None else repetition[i])
    z=np.stack([detect(b,i)for i,b in enumerate(x)])
    answer['hidden']=observer(z)
    if ticks is not None:
        rng=np.random.default_rng(470)
        for condition,v in [('clock_noise',True),('independent_noise',False)]:
            m=np.stack([detect(replay(t,*x.shape[-2:],rng,same=v),i)for i,t in enumerate(ticks)])
            answer[condition]=observer(m)
        answer['first']=summarize(R[np.arange(len(y)),np.argmin(ticks,axis=1)])
    if eeg is not None:answer['additive']=scorecheck(eeg,context,R,y,u)
    return answer

def demo():
    from sequence_audit import experiment
    rng=np.random.default_rng(470)
    out={}
    for name in ('coupled','crossed'):
        data=experiment(470,36 if name=='coupled'else 9,4,passes=3,scheme=name,jitter=0,alpha=1.)
        p=rng.random(data.order.shape).argsort(1)
        ticks=np.take_along_axis(data.ticks,p,axis=1)
        R=np.eye(4)[np.take_along_axis(data.order,p,axis=1)]
        epochs=np.stack([replay(t,160,8,rng)for t in ticks])
        context=(ticks==0).astype(float)
        # Each complete crossed set stays together as one independent unit.
        out[name]=audit(epochs,R,data.cue,data.family,ticks=ticks,eeg=context*0,context=context)
    return dict(synthetic_only=out)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input',nargs='?')
    z=p.parse_args().input
    if z is None:r=demo()
    else:
        with np.load(z,allow_pickle=False)as d:
            params={k:d[k]for k in ('epoch','route','target','person','fold','ticks','eeg','context','repetition') if k in d}
        if not {'epoch','route','target','person'}.issubset(params):p.error('missing epoch, route, target or person')
        r=audit(**params)
    print(json.dumps(r,allow_nan=False,indent=2))

if __name__=='__main__':main()
