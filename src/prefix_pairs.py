"""S357. Two-display counterfactual standardization conditional on the prefix.

Given the history H through time t-2, a menu consists of all 16 values
of (C_previous,C_current,bit_previous,bit_current). The source states
for the two transitions have opposite phase, and so do both destination
states. Accordingly no deck is debited twice. Only one conditional law
is needed for each deck. For a menu p_x, take w=K^2/sum_x 1/p_x,
zero when any p_x=0. Then w<=1 and w/p_x<=K^2, with no truncation.
The weighted total for congruency pair c uses w/(p_x*(K/4)) on cells
in that group. Its expectation given H is w times the average response
over the menu's matching items. This covers arbitrary prefix-dependent
responses under sequential randomization, consistency and complete
recording, no anticipation and correct randomization probabilities.
A smaller menu of four instead averages over natural item draws.

Ratios across participants and positions compare a common history
mixture for whole-population means. When the denominator conditions
on a correct response the effect can reflect differential selection.
The past index is itself a response to the first exposure. A current
effect or interaction on it is excluded by no anticipation. Diagnostic
control and response effects are never evidence that an assignment law
is exactly known from released files or that selection is ignorable.
"""
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import t as student
from stats_common import holm
from replication_contrast import records,BASE,ROOT
from reserved_orders import inventory,last_prob,local_prob,at

def menu(a):
    s,b,x,v=inventory(a)
    p=last_prob(x[:,:-1]);f=local_prob(v[:,:-1])
    src=s[:,:-2];phase=src%2
    P=at(p,src)
    def flag(y,c):return y if c else 1.-y
    prob=[]
    for A,B in product(range(2),repeat=2):
        sa=2*A+1-phase;sb=2*B+phase
        pa=flag(P,A);pb=flag(at(p,sa),B)
        fa=at(f,sa);fb=at(f,sb)
        for i,j in product(range(2),repeat=2):
            prob.append(pa*pb*flag(fa,i)*flag(fb,j))
    q=np.stack(prob,axis=-1)
    c=2*(s[:,1:-1]//2)+(s[:,2:]//2)
    u=4*c+2*b[:,1:-1]+b[:,2:]
    np.testing.assert_allclose(q.sum(-1),1.,atol=1.e-10)
    assert q.min()>=0 and (at(q,u)>0).all()
    observed=at(q,u)
    p0=at(last_prob(x),s[:,:-1])
    f0=at(local_prob(v),s[:,1:])
    w=np.where(s[:,1:]//2,p0,1-p0)*np.where(b[:,1:],f0,1-f0)
    np.testing.assert_allclose(observed,w[:,:-1]*w[:,1:],atol=1.e-10)
    return q,u

def overlap(q):
    k=q.shape[-1]
    ok=(q>0).all(-1)
    val=np.zeros(ok.shape)
    val[ok]=k*k/(1./q[ok]).sum(-1)
    assert val.max()<=1+1.e-10
    return val

def weights(a):
    s,b,x,v=inventory(a);q,u=menu(a)
    c=2*(s[:,:-1]//2)+(s[:,1:]//2)
    assert np.array_equal(c[:,1:],u//4)
    z=np.ones(c.shape)
    yield 'all',c,z,z
    for key,r,i in [('physical',q,u),('congruency',q.reshape(*u.shape,4,4).sum(-1),u//4)]:
        common=overlap(r)
        w=common/(at(r,i)*(r.shape[-1]/4.))
        def pad(x):return np.pad(x,((0,0),(1,0)))
        yield key,c,pad(w),pad(common)
        if key=='physical':yield 'support',c,pad((w>0)*1.),pad((w>0)*1.)
def person(g):
    a=g.typeCode.to_numpy().reshape(4,-1)
    rt=g.latency.to_numpy().reshape(a.shape)
    ok=g.correct.to_numpy().reshape(a.shape)
    for key,c,w,common in weights(a):
        yield dict(method=key,total=w.size,available=int((w>0).sum()),mass=common.sum(),
                   peak=w.max(),sum_w=w.sum(),sum_w2=(w**2).sum()),None
        for time,j in [('prior',slice(None,-1)),('current',slice(1,None))]:
            for endpoint,y,sel in [('accuracy',ok,np.ones_like(ok)),('rt',rt,ok&(rt>0))]:
                v=w*sel[:,j]
                h=np.stack([np.bincount(c.ravel(),weights=z.ravel(),minlength=4)
                          for z in [v*y[:,j],v,v*v]])
                yield dict(method=key,time=time,endpoint=endpoint),h
def effect(x):
    y=x[...,0,:]/x[...,1,:]
    return y@np.array([1,-1,-1,1])
def inference(v):
    n=len(v)
    b=v.sum(0);est=effect(b)
    r=effect(b-v)
    se=np.sqrt((n-1)*np.mean((r-r.mean())**2))
    assert np.isfinite(se)and se>0
    q=student.ppf(.975,n-1)
    return dict(n=n,effect=est,se=se,lo=est-q*se,hi=est+q*se,
        loo_min=r.min(),loo_max=r.max(),p=2*student.sf(abs(est/se),n-1),
        ess_min=np.min(b[1]**2/b[2]),**dict(zip(['II','IC','CI','CC'],b[0]/b[1])))
def run():
    out=ROOT/'results/S357';out.mkdir(exist_ok=True)
    dst=BASE/'s357out';dst.mkdir(exist_ok=True)
    ids=['study','sample','method','time','endpoint']
    totals=[];sums={};stats=[]
    for k,i,g,pub,unique in records():
        for f,z in person(g):
            for sample,pick in [('all_unique',unique),('published',pub),('clock_clean',unique and not g.clock_issue.any())]:
                if not pick:continue
                r=dict(study=k,person=i,sample=sample,**f)
                if z is None:stats.append(r);continue
                sums.setdefault(tuple(r[n] for n in ids),[]).append(z)
                totals.append({**r,**dict(zip(['moment'+str(j)for j in range(12)],z.ravel()))})
    pd.DataFrame(totals).to_csv(dst/'totals.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    a=pd.DataFrame(stats)
    a.to_csv(dst/'masses.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    e=a.groupby(ids[:3]).agg(n=('person','size'),positions=('total','sum'),supported=('available','sum'),
       weight=('mass','sum'),peak=('peak','max'),sum_w=('sum_w','sum'),sum_w2=('sum_w2','sum')).reset_index()
    e['coverage']=e.supported/e.positions;e['effective']=e.sum_w**2/e.sum_w2
    e.to_csv(out/'coverage.csv',index=False)
    x=pd.DataFrame(dict(**dict(zip(ids,tag)),**inference(np.stack(y)))for tag,y in sums.items())
    x.to_csv(out/'effects.csv',index=False)
    q=x[(x['sample']=='all_unique')&(x.method=='physical')].copy()
    assert len(q)==16 and q.n.sum()==4*509
    q['holm_p']=q.groupby('time').p.transform(lambda a:holm(a.to_numpy()))
    q.to_csv(out/'tests.csv',index=False)
    print(e[(e['sample']=='all_unique')&(e.method=='physical')][['study','n','positions','supported','coverage','effective','peak']].round(4).to_string(index=False))
    print(q[['study','time','endpoint','effect','lo','hi','holm_p']].round(6).to_string(index=False))
    print(x[(x['sample']=='all_unique')&(x.endpoint=='rt')].pivot(index=['study','time'],columns='method',values='effect').round(3))
if __name__=='__main__':run()
