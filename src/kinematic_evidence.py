"""S276. Conditional order evidence using frozen, remote-only vote channels."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.special import logsumexp
from assignment_evidence import categorical,layers
from kinematic_votes import SENSORS,ROOT
from thapa_history import corrected
LOG2=np.log(2.)

def partition(m,w,x,swap=False):
    """Log sum of assignment scores, averaging pair swaps within the transfer."""
    r,e=layers(tuple(m));n=sum(m)
    if n%2 or w.shape!=x.shape or w.shape[1:]!=(n,len(m)):raise ValueError
    def step(f,t,u):
        v=w[:,t]*x[:,u]
        h=np.zeros((len(f),len(r[t+1])))
        for j,(cur,nxt)in enumerate(e[t]):h[:,nxt]+=f[:,cur]*v[:,j,None]
        return h
    f=np.ones((len(x),1));q=np.zeros(len(x))
    for t in range(0,n,2):
        a=step(step(f,t,t),t+1,t+1)
        if swap:
            b=step(step(f,t,t+1),t+1,t)
            a=(a+b)/2
        z=a.sum(1);f=a/z[:,None];q+=np.log(z)
    if not np.isfinite(q).all():raise ArithmeticError
    return q

def smaller_groups(m,w,x):
    """Terminal log ratio versus uniform shift and uniform independent pair flips."""
    n=sum(m)
    z=partition(m,np.repeat(w,n,axis=0),np.stack([np.roll(x,i,axis=1)for i in range(n)],axis=1).reshape(-1,n,len(m)))
    z=z.reshape(len(w),n)
    c=z[:,0]-logsumexp(z,axis=1)+np.log(n)
    f=z[:,0]-partition(m,w,x,True)
    if (c>np.log(n)+1.e-11).any() or (f>n//2*LOG2+1.e-11).any():raise ArithmeticError
    return c,f

def audit(votes,channel,ref):
    """All variables are votes, weights, or descriptions of the measurement schedule."""
    x=channel.T[votes]
    u=ref*1.
    m=(4,4,4,4)
    y=categorical(m,u,votes,channel)
    c,f=smaller_groups(m,u,x)
    q=np.ones_like(u)
    h=partition(m,u,x)-partition(m,u,q)-partition(m,q,x)+partition(m,q,q)
    for k in ['naive','wide','finite']:
        np.testing.assert_allclose(y[k][:,-1],h,atol=1.e-11,rtol=1.e-12)
    return y,c/LOG2,f/LOG2

def evaluate(pid,key,channel,votes,prior_check):
    x=votes.reshape(5,3,16)
    design=[];w=[];v=[]
    for b in range(5):
        for j in (1,2):
            for k,bb,target in [('own',b,j),('adjacent',b-1,j),('fresh',b-1,0)]:
                if bb<0:continue
                # All reference visits are over before this string begins.
                assert bb<b or j<=target
                w.append(channel.T[x[bb,:j]].prod(axis=0))
                v.append(x[b,target])
                design.append(dict(person=pid,sensor=key,block=b+6,reference=k,visit=j+1,
                                    current_visit=target+1,used=j))
    t=pd.DataFrame(design)
    y,c,f=audit(np.array(v),channel,np.array(w))
    for i in t[t.reference=='own'].itertuples():
        q=prior_check[i.block-6,i.visit-1].reshape(16,4,4).sum(-2)
        np.testing.assert_allclose(y['p'][i.Index],q,atol=2.e-12,rtol=1.e-11)
    t['rotation']=c;t['pairs']=f;t['permutations']=y['wide'][:,-1]/LOG2
    rows=[]
    for name in ['naive','wide','finite']:
        h=y[name]/LOG2
        cross=h>=np.log2(20.)
        first=np.where(cross.any(1),np.argmax(cross,1),np.nan)
        t['peak_'+name]=h.max(1);t['cross_'+name]=cross.any(1);t['first_'+name]=first
        rows.append(t[['person','sensor','block','reference','visit']].loc[t.index.repeat(h.shape[1])].reset_index(drop=True).assign(
            method=name,step=np.tile(np.arange(h.shape[1]),len(h)),bits=h.ravel(),above=cross.ravel()))
    return t,pd.concat(rows,ignore_index=True)

def report(t,v,d,out):
    t.to_csv(d/'strings.csv',index=False);v.to_csv(d/'trajectories.csv',index=False)
    fields=['permutations','rotation','pairs']+['cross_'+k for k in ('naive','wide','finite')]
    key=['sensor','reference']
    for name,a in [('matched',t[t.block>6]),('all',t)]:
        q=a.groupby(key)[fields].mean()
        q['strings']=a.groupby(key).size();q['people']=a.groupby(key).person.nunique()
        for k in ['permutations','rotation','pairs']:
            h=a.groupby(key)[k]
            q[k+'_median']=h.median();q[k+'_positive']=h.apply(lambda x:(x>1.e-10).sum())
        q.to_csv(out/(name+'.csv'))
        if name=='matched':print(q.iloc[:,:7].round(4).to_string())
    u=v[v.block>6]
    g=u.groupby(key+['visit','method','step'])
    h=g.bits.agg(['mean','median','min','max']);h['above']=g.above.mean()
    h['strings']=g.bits.count();h.to_csv(out/'profiles.csv')
    p=t[(t.block>6)&(t.sensor=='scalp')].groupby(['person','reference'])[fields[:3]].mean().unstack()
    tests=corrected({k:p[k].own-p[k].adjacent for k in fields[:3]})
    tests.to_csv(out/'tests.csv',index=False)
    print(tests[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(7).to_string(index=False))
    print(h.loc[('scalp','own')].reset_index().query('step in [4,8,12,16]').round(4).to_string(index=False))
def main(base):
    d=base/'s276';d.mkdir(exist_ok=True)
    out=ROOT/'results/S276';out.mkdir(exist_ok=True)
    old=base/'s274'
    with np.load(old/'votes.npz')as f:
        assert list(f['sensors'])==SENSORS
        a=f['held'][:,:,1];w=f['channels'][:,:,1]
    rows=[]
    for j,key in enumerate(SENSORS):
        with np.load(old/(key+'_native.npz'))as f:
            v=f['direction_only']
        for i in range(len(a)):rows.append(evaluate(i+1,key,w[i,j],a[i,j],v[i]))
    t,q=zip(*rows)
    report(pd.concat(t,ignore_index=True),pd.concat(q,ignore_index=True),d,out)
if __name__=='__main__':main(Path(sys.argv[1]))
