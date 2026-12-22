"""S222. A conservation law for pre-event reference signals under fixed totals.

For block b of labels coded with sum zero, sum y_i (A_i - Q_b) = sum y_i A_i
for every Q_b, regardless of dependence or order. With Q_b taken strictly
before the first cue it is also an implementable baseline. Conventional
trial-level subtraction removes both predictable and residual pre-terms.
Nonlinear decisions need not inherit the equality.
"""
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from signed_beta import checked
from stats_common import describe,holm
from rank_terms import auc

def inputs(root):
    for a,z in checked(root/'s149/inputs'):
        for task in ['LR_ME','LR_MI']:
            st='Physio'+task[-2:]
            idx=z['task']==task;group=z['run'][idx]
            with np.load(root/'s221'/f'{st}-{a.person:03}.npz') as b:
                np.testing.assert_array_equal(group,b['run'])
                p=b['pre'];y=2*z['past'][idx]-1;w=z['contrast'][idx,:,0]
            for run in np.unique(group):
                j=np.flatnonzero(group==run);m=len(j)%2
                j=j[:len(j)-m];n=len(j)
                assert n>=2 and (m==0 or n==20)
                yield st,a.person,int(run),y[j],p[j],w[j,:3].mean(1),w[j,3],2,m
    for a,z in checked(root/'pause148'):
        sel=z['split']=='test'
        c=z['y'][sel];assert np.all(np.sort(c.reshape(-1,4),1)==np.arange(4))
        y=(c==0).astype(int)-(c==1).astype(int)
        ix=[z['sensors'].tolist().index(k) for k in ['LAP3','LAP4']]
        v=np.diff(np.log(z['power'][sel,:,:,3][:,:,ix]),axis=2)[...,0]
        yield 'HGD',a.person,1,y,v[:,0],v[:,1:4].mean(1),v[:,5],4,0
    for a,z in checked(root/'s217'):
        if a.missing_time:continue
        v=z['beta'];y=2*z['y']-1
        yield 'Eye'+a.task,a.person,a.day,y,v[:,0],v[:,1:4].mean(1),v[:,7],10,0

def accounting(y,p,a,late,n):
    y,p,a,late=(np.asarray(t,float) for t in [y,p,a,late])
    if not (y.shape==p.shape==a.shape==late.shape) or y.ndim!=1 or not np.isfinite([y,p,a,late]).all():raise ValueError
    if n<2 or len(y)%n or (y.reshape(-1,n).sum(1)!=0).any() or not set(y)<=set([-1,0,1]):raise ValueError
    # mu sees only earlier assignments and a fixed design. No estimator sees mu.
    rows=y.reshape(-1,n)
    mu=-np.column_stack([np.zeros(len(rows)),np.cumsum(rows[:,:-1],axis=1)]).ravel()/(n-np.arange(len(y))%n)
    q=np.repeat(p[::n],n)
    for z in [q,np.sign(q)]:
        np.testing.assert_allclose((y*z).reshape(-1,n).sum(1),0,rtol=0,atol=1e-12)
    out=dict(position=1+np.arange(len(y))%n,y=y,mu=mu,pre=p,active=a,late=late,first=q,
            standard=a-p,reset=a-q,difference=a-late,previous=np.r_[np.nan,y[:-1]])
    for key,v in [('raw',p),('vote',np.sign(p)),('reference',q)]:
        out[key]=v*y;out[key+'_predict']=v*mu;out[key+'_residual']=v*(y-mu)
        np.testing.assert_allclose(out[key+'_predict']+out[key+'_residual'],out[key],atol=1e-12)
    return pd.DataFrame(out)
def details(x):
    y=x.y.to_numpy();lr=y!=0;den=lr.sum()
    if not den:raise ValueError
    def read(h):
        v=x[h].to_numpy();r=v[y==1];l=v[y==-1]
        rate=.5+.5*np.sign(v[lr])*y[lr]
        return dict(**{h+'_slope':(v@y)/den,h+'_acc':rate.mean(),
            h+'_ba':(.5+.25*(np.sign(r).mean()-np.sign(l).mean())) if len(r)*len(l) else np.nan,
            h+'_auc':auc(r,l) if len(r)*len(l) else np.nan})
    m={}
    for name in ['active','standard','reset','difference','pre']:m.update(read(name))
    for key in ['raw','vote','reference']:
        for suffix in ['','_predict','_residual']:m[key+suffix]=x[key+suffix].sum()/den
    np.testing.assert_allclose(m['active_slope']-m['standard_slope'],m['raw'],atol=1e-12)
    np.testing.assert_allclose(m['active_slope']-m['reset_slope'],m['reference'],atol=1e-12)
    m['prior_slope']=np.nansum(x.previous*x.pre)/max(1,np.nansum(abs(x.previous)))
    return m
def estimate(t):
    for (study,i),x in t.groupby(['study','person']):
        for level,b in [('all',x),('first',x[x.position==1]),('inner',x[x.position>1])]:
            d=details(b)
            if level=='all':
                np.testing.assert_allclose(d['reference'],0,atol=1e-11)
                np.testing.assert_allclose(d['active_slope'],d['reset_slope'],atol=1e-11)
            yield dict(study=study,person=i,phase=level,events=len(b),n_lr=int(b.y.abs().sum()),**d)
def run(root,dest):
    dst=root/'s222'
    for p in [dest,dst]:p.mkdir(exist_ok=True,parents=True)
    data=[];removed=0
    for st,i,k,y,p,a,r,n,omit in inputs(root):
        data.append(accounting(y,p,a,r,n).assign(study=st,person=i,run=k,length=n));removed+=omit
    assert removed==1
    t=pd.concat(data,ignore_index=True)
    t.to_csv(dst/'points.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    q=pd.DataFrame(estimate(t));q.to_csv(dst/'participants.csv',index=False)
    k=['study','phase'];summary=q.drop(columns=['person','n_lr','events']).groupby(k).mean().join(
        q.groupby(k).agg(people=('person','nunique'),n=('events','sum'),n_lr=('n_lr','sum'),ba_support=('standard_ba','count')))
    summary.to_csv(dest/'positions.csv')
    tests=[]
    for study,x in q[q.phase=='all'].groupby('study'):
        m=dict(pre=x.raw,predict=x.raw_predict,residual=x.raw_residual,BA=x.reset_ba-x.standard_ba,
            AUC=x.reset_auc-x.standard_auc,vs_active=x.reset_ba-x.active_ba,standard=x.standard_ba-.5,
            active_minus_pre=x.standard_slope,active=x.active_slope,pre_vote=x.vote)
        for j,(key,v) in enumerate(m.items()):
            tests.append(dict(study=study,quantity=key,primary=j<4,**describe(v.mask(abs(v)<1e-13,0))))
    s=pd.DataFrame(tests);j=s.primary;assert j.sum()==20
    for k in ['p','sign_p']:s.loc[j,'holm_'+k]=holm(s.loc[j,k])
    s.to_csv(dest/'effects.csv',index=False)
    print(summary.xs('all',level=1)[['people','n_lr','raw','raw_predict','raw_residual','active_slope','standard_slope','pre_ba','active_ba','standard_ba','reset_ba']].round(5).to_string())
    print(s[j].pivot(index='study',columns='quantity',values=['holm_p','holm_sign_p']).round(5).to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
