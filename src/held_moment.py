"""S349. Empirical temporal Gram, exact known-signal replay, fresh-order scoring.

For a fixed centered template Z and a fresh uniform new presentation J,
the chronological injected response is L J' Z. On a fixed external
record Y, E[(J'Z)(J'Z)']=||Z||^2 P/(n-1) and E[J'Z]=0. Thus alignment
of J G (Y+L J'Z) to Z is ||Z||^2 tr(G L P)/(n-1) in expectation.
The injected contribution to squared norm is ||Z||^2 ||G L P||^2/(n-1).
These formulas integrate over ALL synthetic permutations. They are true
even in the deliberately misspecified control. They do not assume the
original waveforms are ordered at random.

For any two already observed estimates A,B and a later estimator U
with E[U|past]=Z, differential loss ||A||^2-||B||^2-2<A-B,U> is
conditionally unbiased, even when A,B are biased and U is noisy.
An average over all later eligible U's has the same property. Given a
second such future observation V subsequent to U, <U,V> estimates
||Z||^2 and completes an absolute score. The natural comparisons use
only differences. They require stable direct effects and genuinely
fresh orders, which are assumptions, not properties established by
the release labels, physical timing, filtering or the diagnostics.
"""
from functools import lru_cache
from itertools import permutations
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from stats_common import holm,describe
from guard_linear import guard,project,verify,gram
from display_history import L,center,load as load_speed
from order_external import load,BASE,ROOT,mean_by_id,Timeline,N
from panel_reuse import split,subset

def stationary(M):
    n=len(M)
    return toeplitz([np.trace(M,offset=i)/n for i in range(n)])
def baseline(n,h):
    if n<=2*(h+1):raise ValueError('infeasible centered guard')
    D=np.zeros((n,n))
    for i in range(h+1,n):
        D[i,i]=1.;D[i,:i-h]=-1./(i-h)
    G=L(n,h)@D
    G*= (n-1)/np.trace(G)
    verify(G,guard(n,h),np.ones((n,1)))
    return G
@lru_cache(None)
def fixed(n,h):
    return dict(ordinary=np.eye(n)-1/n,guarded=L(n,h),past_mean=baseline(n,h),
           iid=project(guard(n,h),np.eye(n),np.ones((n,1))).G)
def train(M,h):
    n=len(M);d=np.ones((n,1));k=guard(n,h)
    a=fixed(n,h).copy()
    for tag,m in [('training',M),('stationary',stationary(M))]:
        a[tag]=project(k,m,d).G
    return a
def additions(n,h):
    c=np.eye(n)
    prev=np.eye(n,k=-1)
    yield 'current',c
    yield 'legal',c+prev+(np.eye(n,k=h)if h else 0.)
    yield 'violation',c+prev+np.eye(n,k=h+1)
def signal_moment(Q,E):
    A=Q-Q.mean(axis=1,keepdims=True)
    return (E/(len(Q)-1))*(A@A.T)
def replay(G,Q,E,base):
    n=len(G)
    A=G@Q;A-=A.mean(axis=1,keepdims=True)
    alignment=np.trace(A)/(n-1)
    noise=np.sum((G@base)*G)
    loss=noise+E*(1.+np.sum(A*A)/(n-1)-2*alignment)
    return alignment,loss
def blocks(y,s,n):
    # y and s are full streams after splitting by stream, never by half.
    m=len(s)
    s=s.reshape(-1,n).astype(int)
    assert (np.sort(s)==np.arange(n)).all()
    return y.reshape(len(s),n,-1).astype(float),s,m
def in_label_order(G,y,s):
    return np.take_along_axis(G@y,s.argsort(axis=1)[:,:,None],axis=1)
def plus(anchor,m):
    if m<2:return None
    z=anchor.reshape(m,-1,*anchor.shape[1:]).mean(axis=1)
    return z[:0:-1].cumsum(axis=0)[::-1]/np.arange(m-1,0,-1)[:,None,None]
def future_contrast(x,b,r,m):
    if m<2:return np.nan
    def layout(z):return z.reshape(m,-1,*z.shape[1:])[:-1]
    a=layout(x);q=layout(b)
    v=np.sum((a-q)*(a+q-2*r[:,None]),axis=(-2,-1))
    return v.mean()
def evaluate(d):
    y=d.y.astype(float)-d.x.astype(float)
    h=d.h;n=d.n
    T,lo,hi=mean_by_id(y[d.first],d.s[d.first],n)
    assert lo==hi and lo>0
    a,_,_=blocks(y[d.first],d.s[d.first],n)
    b,s,m=blocks(y[~d.first],d.s[~d.first],n)
    M=gram(a);H=gram(b);E=np.sum(T*T)
    norm=np.sum(center(a)**2)/len(a)
    assert norm>0 and E>0
    rules=train(M,h)
    pred={tag:in_label_order(G,b,s)for tag,G in rules.items()}
    anchor=plus(pred['guarded'],m)
    # Fit only on the training half. This benchmark knows the added
    # second moment, not the moments of the held EEG or actual orders.
    extras={}
    for key,Q in additions(n,h):
        extras[key]=project(guard(n,h),M+signal_moment(Q,E),np.ones((n,1))).G
    common=dict(n=n,h=h,train=len(a),test=len(b),streams=m,template_fraction=E/norm)
    for tag,G in rules.items():
        z=pred[tag];energy=np.mean(np.sum(z*z,axis=(1,2)))
        np.testing.assert_allclose(energy,np.sum((G@H)*G),rtol=1.e-8,atol=1.e-7)
        diff=future_contrast(z,pred['ordinary'],anchor,m)
        yield dict(**common,case='natural',method=tag,energy=energy/norm,
                   loss=np.sum((z-T)**2)/len(z)/norm,alignment=np.sum(z*T)/len(z)/E,
                   future_loss_gap=diff/norm,training_moment=np.sum((G@M)*G)/norm)
    for key,Q in additions(n,h):
        for tag,G in {**rules,'rematched':extras[key]}.items():
            u,v=replay(G,Q,E,H)
            if tag!='ordinary'and key!='violation':
                np.testing.assert_allclose(u,1.,atol=1.e-8)
            yield dict(**common,case=key,method=tag,alignment=u,loss=v/norm)
def records(k):
    if k=='speed':
        assert (ROOT.parent/'scratch/drive/jobs/Speed-Features-322.reassembled').is_file()
        for h,hz in [(1,5),(4,20)]:
            for j in range(16):
                x,y,s=load_speed(j,hz)
                yield 'speed'+str(hz),j,Timeline(x,y,s,np.arange(40)<20,200,h,(200,)).verify()
    else:
        assert k in ('on007964','on004252','nm000263')
        assert (ROOT.parent/f'scratch/drive/jobs/Views-{k}-331.reassembled').is_file()
        for j in range(1,N[k]+1):
            for i in range(2 if k=='nm000263' else 1):
                for study,d in load(BASE,k,j,i):
                    yield study,f'{j}-{i}',d
                    if study=='kaneshiro':
                        q=dict(split(d))['unseen']
                        if q.any():yield 'kaneshiro_unseen',f'{j}-{i}',subset(d,q)
def combined(t):
    z=t[(t['case']=='natural')&(t.study!='kaneshiro_unseen')]
    rows=[]
    for study,f in z.groupby('study'):
        x=f.pivot(index='person',columns='method',values='energy')
        for k in ['iid','past_mean']:
            rows.append(dict(study=study,comparison='stationary_minus_'+k,**describe(x.stationary-x[k])))
    assert len(rows)==12
    q=pd.DataFrame(rows);q['holm_sign_p']=holm(q.sign_p)
    return q
def run(k):
    dst=BASE/'s349out';dst.mkdir(exist_ok=True)
    out=ROOT/'results/S349';out.mkdir(exist_ok=True)
    t=pd.DataFrame(dict(study=name,person=person,**q)for name,person,d in records(k)for q in evaluate(d))
    t.to_csv(dst/(k+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
    keys=['study','case','method']
    p=t.groupby(keys).agg(people=('person','nunique'),train=('train','sum'),test=('test','sum'),
      n=('n','first'),guard=('h','first'),template_fraction=('template_fraction','mean'),
      energy=('energy','mean'),alignment=('alignment','mean'),loss=('loss','mean'),
      loss_median=('loss','median'),future_gap=('future_loss_gap','mean'),
      future_n=('future_loss_gap','count'),fit=('training_moment','mean')).reset_index()
    p.to_csv(out/(k+'.csv'),index=False)
    print(p[p['case']=='natural'][['study','people','method','energy','alignment','loss','future_gap']].round(5).to_string(index=False))
    paths=[dst/(j+'.csv.gz')for j in ['speed','nm000263','on007964','on004252']]
    if all(f.is_file()for f in paths):
        v=combined(pd.concat([pd.read_csv(f)for f in paths],ignore_index=True))
        v.to_csv(out/'tests.csv',index=False)
        print(v[['study','comparison','negative','positive','estimate','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':
    import sys
    run(sys.argv[1])
