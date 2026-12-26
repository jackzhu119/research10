"""S359. Joint performance relative to practice on the published monitors.

A midrank against an independent reference in practice avoids an arbitrary
latency limit. A correct faster response wins, failure scores zero.
Comparisons are rank scores, not an inference that performance changed
relative to practice. The primary common denominator is the predictable
conditional information, not four separately estimated cell totals.
"""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from stats_common import holm
from replication_design import ROOT,BASE,TASKS,panel,source
from replication_contrast import records,methods
from prefix_pairs import weights

def success_times(v,r):
    return np.where(v&(r>0),r,np.inf)
def score(x,mode='practice'):
    x=np.asarray(x)
    assert np.all(x>0) and len(x)>24
    if mode in ['practice','tie']:
        z=x[:24][None,:];y=x[:,None]
        s=((y<z)+.5*(y==z)).mean(1)
    elif mode=='earlier':
        z=x[None,:];y=x[:,None]
        s=np.tril((y<z)+.5*(y==z),-1).sum(1)/np.maximum(1,np.arange(len(x)))
    else:raise ValueError(mode)
    if mode!='tie':s[~np.isfinite(x)]=0.
    assert s.min()>=0 and s.max()<=1
    return s
def practice():
    d=source();a={}
    for k in TASKS:
        x=pd.read_csv(d/f'{k}_data.tsv',sep='\t',low_memory=False)
        pr=x[x.isPractice.eq(1)]
        for label,y in pr.groupby('id'):
            stamp='probeOnset'if k=='primeprobe'else 'stimOnset'
            u=y.sort_values('trialId')
            assert np.array_equal(u.trialId.to_numpy(),np.arange(24))
            s=success_times(u.responseTarget.eq(u.responseContent).to_numpy(),
                        (u.responseTime-u[stamp]).to_numpy())
            a[k,label]=s,u.responseTime.max(),u[stamp].max()
    return a
def raw_units():
    p=practice()
    for k,i,g,reported,unique in records():
        pr,end,last=p[k,g.id.iloc[0]]
        first=g.onset.iloc[0]
        assert last<first and end<first and len(pr)==24
        y=success_times(g.correct.to_numpy(),g.latency.to_numpy())
        stream=g.typeCode.to_numpy().reshape(4,-1)
        z,c,w,b=next(h for h in weights(stream)if h[0]=='physical')
        x,j,_=panel(g)
        assert np.array_equal(j,np.arange(len(g)).reshape(4,-1)[:,1:].ravel())
        a=methods(x);code=c.ravel()
        sign=np.array([1,-1,-1,1])[code]
        v=sign*w.ravel();den=b.sum()
        assert den>0
        for mode in ['practice','tie','earlier']:
            h=score(np.r_[pr,y],mode);s=h[24:]
            # Control history ends immediately before earlier exposure.
            sums=np.r_[0.,h.cumsum()]
            control=(sums[j-1+24]-sums[j-1])/24
            for tag,r in [('current',s[j]),('prior',s[j-1])]:
                jud=dict(midpoint=(v@(r-.5),den))
                if mode=='practice':
                    jud.update(no_control=(v@r,den),rolling=(v@(r-control),den),
                         ordinary=(a['ordinary']@r,1.),product=(a['minimum']@r,1.))
                for sample,take in [('unique',unique),('published',reported),
                              ('clock_clean',unique and not g.clock_issue.any())]:
                    if not take:continue
                    u=dict(study=k,person=i,site=g['loc'].iloc[0],sample=sample,score=mode,time=tag)
                    for method,(num,d)in jud.items():
                        yield dict(**u,method=method,part=-1,num=num,den=d)
                    if mode=='practice':
                        for b0 in range(4):
                            ix=code==b0
                            yield dict(**u,method='separate',part=b0,num=v[ix]@r[ix],den=w.ravel()[ix].sum())
def ratio(q):
    # Signed numerators already alternate. Refit the denominator after
    # dropping the entire person across all four cells.
    x=q.pivot(index='person',columns='part',values='num').to_numpy()
    y=q.pivot(index='person',columns='part',values='den').to_numpy()
    n=len(x)
    a=x.sum(0);b=y.sum(0)
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.all(b-y>0)
    u=(a/b).sum();leave=((a-x)/(b-y)).sum(1)
    se=np.sqrt((n-1)*np.mean((leave-leave.mean())**2))
    half=student.ppf(.975,n-1)*se
    return dict(n=n,effect=u,total_mass=b.sum(),se=se,lo=u-half,hi=u+half,
       loo_min=leave.min(),loo_max=leave.max(),p=2*student.sf(abs(u/se),n-1))
def run():
    d=BASE/'s359out';d.mkdir(exist_ok=True);out=ROOT/'results/S359';out.mkdir(exist_ok=True)
    a=pd.DataFrame(raw_units())
    a.to_csv(d/'units.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    keys=['study','time','sample','method','score']
    t=pd.DataFrame(dict(**dict(zip(keys,h)),**ratio(q))for h,q in a.groupby(keys))
    t.to_csv(out/'scores.csv',index=False)
    v=a[(a['sample']=='unique')&(a.method=='midpoint')&(a.score=='practice')]
    z=pd.DataFrame(dict(study=s,site=j,time=m,**ratio(q))for (s,j,m),q in v.groupby(['study','site','time']))
    z.to_csv(out/'sites.csv',index=False)
    q=t[(t['sample']=='unique')&(t.method=='midpoint')&(t.score=='practice')].copy()
    assert len(q)==8 and q.n.sum()==1018
    q['holm_p']=holm(q.p)
    q.to_csv(out/'tests.csv',index=False)
    print(q[['study','time','n','effect','lo','hi','holm_p']].round(6).to_string(index=False))
    print(t[(t['sample']=='unique')&(t.score=='practice')].pivot(index=['study','time'],columns='method',values='effect').round(5))
if __name__=='__main__':run()
