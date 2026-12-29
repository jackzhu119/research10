"""S590–591. Participant differences and centered random assignment.

For either outcome y, the difference in mean squared error between the
day-crossed and day-aligned baselines is (a2-a1)(y2-y1). For recall gap
we use this algebra only as an association, not prediction in gap units.
Removing the average over nonidentity donors gives the sample covariance.
Offsets and outcomes are averaged over the same source folds before pairing.
"""
import itertools,math
import numpy as np
import pandas as pd
from rest_compare import assess,donor_test,holm,average,ROOT,digest,tab
from day_inputs import VAULT,HEADS,PHASE,read,roster,center
from side_forecast import correlation,mark,measures


def exact(ref,test):
    """Two-sided permutation test around the assignment mean, including ties."""
    u=np.asarray(ref,float);v=np.asarray(test,float)
    n=len(u)
    assert 2<=n<=9 and u.shape==v.shape==(n,)
    u=u-u.mean();v=v-v.mean()
    target=abs(u@v)
    a=itertools.permutations(range(n))
    cnt=tot=0
    while len(idx:=list(itertools.islice(a,8192))):
        z=u[np.array(idx)]@v
        cnt+=int(np.sum(np.abs(z)>=target-1.e-12))
        tot+=len(idx)
    assert tot==math.factorial(n)
    return cnt/tot


def contrast(a,b,seed,enumerate_all=False):
    """A and B have one row per participant. Columns are visits 1 and 2."""
    assert a.shape==b.shape and a.shape[1]==2
    u=a[:,1]-a[:,0];v=b[:,1]-b[:,0];n=len(u)
    combined=((a[:,::-1]-b)**2-(a-b)**2).mean(1)
    np.testing.assert_allclose(combined,u*v,atol=1.e-12)
    # Balanced decomposition allowing arbitrary nonzero visit mean drifts.
    between=np.mean(a,1)*np.mean(b,1)
    np.testing.assert_allclose(between+.25*u*v,(a*b).mean(1),atol=1.e-12)
    m=np.outer(v,u)
    out=donor_test(m,seed)
    np.testing.assert_allclose(out['mean'],np.cov(u,v)[0,1],atol=1.e-12)
    if enumerate_all:out['p_assign']=exact(u,v)
    p=measures(u,v)
    return dict(n=n,r_delta=correlation(u,v),r_person=correlation(a.mean(1),b.mean(1)),
        raw_cross=combined.mean(),common_change=u.mean()*v.mean(),
        centered_cov=out['mean'],cov_lo=out['lo'],cov_hi=out['hi'],
        p_assign=out['p_assign'],correct=p['correct'],wrong=p['wrong'],ties=p['neutral'],
        hit=p['hit'],majority=p['majority'],auc=p['auc'],balanced=p['balanced_hit'])


def target(y,s):
    return [center(y,s).mean(),(s[:,y==1]>0).mean()-(s[:,y==0]<=0).mean()]


def run():
    f=VAULT/'offsets.npz'
    assert digest(f)==pd.read_csv(ROOT/'results/S590/seal.csv').sha.item()
    with np.load(f)as z:d=dict(z)
    rosters=[dict(roster(str(v)))[f'Lee{v}_test']for v in (1,2)]
    info=[];changes=[];levels=[];raw=[]
    for i,(k1,k2)in enumerate(zip(*rosters)):
        y1,d1=read(k1);y2,d2=read(k2)
        assert k1.replace('-1-','-2-')==k2 and len(y1)==len(y2)==100
        for j,h in enumerate(HEADS):
            x=d2[h]
            c1=target(y1,d1[h]);c2=target(y2,x)
            np.testing.assert_allclose(center(y1,d1[h]),d['carry'][i,j])
            m=dict(i=i,head=h,c1=c1[0],g1=c1[1],c2=c2[0],g2=c2[1])
            q0=np.zeros(5)
            for name,shift in [('zero',q0),*((k,v[i,j])for k,v in d.items())]:
                m[name]=shift.mean()
                u=average(y2,x-shift[:,None],x)
                raw.append(dict(i=i,head=h,arm=name,ba=u['ba'],lower=u['lower'],gap=u['gap'],
                  mse=(shift.mean()-c2[0])**2,mse_per_fold=((shift-center(y2,x))**2).mean()))
            info.append(m)
    w=pd.DataFrame(info);u=pd.DataFrame(raw)
    u.to_csv(VAULT/'levels.csv',index=False)
    w.to_csv(VAULT/'deltas.csv',index=False)
    a=[]
    for h,r in w.groupby('head'):
        for phase in PHASE:
            base=r[[phase+'1',phase+'2']].to_numpy()
            for b,label in [('c','center'),('g','gap')]:
                stats=contrast(base,r[[b+'1',b+'2']].to_numpy(),590)
                a.append(dict(head=h,phase=phase,outcome=label,**stats))
        ids={k:g.sort_values('i').set_index('i')for k,g in u[u['head']==h].groupby('arm')}
        for k,g in ids.items():
            levels.append(dict(head=h,arm=k,n=len(g),**g.drop(columns=['head','arm']).mean().to_dict()))
        for method,control in [('early_update','carry'),('proximal_update','carry'),
              ('early2','early1'),('early2','zero'),('proximal2','early2'),
              ('early2','carry'),('proximal2','carry'),('proximal2','proximal1')]:
            for metric in ['mse','mse_per_fold','ba','lower','gap']:
                sign=-1 if metric in ['mse','mse_per_fold','gap']else 1
                x=sign*(ids[method][metric]-ids[control][metric])
                changes.append(dict(head=h,arm=method,control=control,metric=metric,**assess(x.to_numpy(),590)))
    mat=pd.DataFrame(a)
    sel=(mat['head']=='full')&(mat.phase=='early')
    assert sel.sum()==2
    mat.loc[sel,'holm']=holm(mat.loc[sel,'p_assign'])
    tab(590,'pair',mat)
    tab(590,'levels',levels)
    tab(590,'improvements',changes)
    print(mat[['head','phase','outcome','n','r_delta','r_person','correct','wrong','centered_cov','cov_lo','cov_hi','p_assign','holm']].round(5).to_string(index=False))
    print(pd.DataFrame(levels).iloc[:8].round(6).to_string(index=False))


if __name__=='__main__':run()
