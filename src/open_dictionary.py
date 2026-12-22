"""Open sequence dictionary with a finite-urn escape model.
Scores are conditional on strict observed histories. No trained gate.
"""
from pathlib import Path
import sys
from math import factorial,log
import pandas as pd,numpy as np
from cmt_schedule import ROOT,quota,tie_score,smoothed

def size(c,m):
    return factorial(c*m)//factorial(m)**c
def match_labels(y,donor,c,m):
    """Online predictions applied to a complete string. Closed rows are undefined
    after escape. A row at first failure is a valid prediction with zero support."""
    q=quota(y,c,m)
    n=len(y);k=len(donor)
    if n!=c*m or not k or donor.shape[1]!=n:raise ValueError('bad shape')
    if np.any(np.sort(donor,1)!=np.repeat(np.arange(c),m)):raise ValueError('bad support')
    keys=np.vstack([np.ones(k,bool),np.logical_and.accumulate(donor.T==y[:,None],axis=0)])
    nm=keys.sum(1)
    closed=np.einsum('it,itj->ij',keys[:-1],np.eye(c)[donor.T])
    pre=np.r_[1.,np.cumprod(q[np.arange(n),y])][:-1]
    # (donor-prefix mass * closed predictive + urn-prefix mass * quota) / sum.
    # This direct form is evaluated only for small paths.
    if pre.min()<=0:raise ValueError('underflow')
    pred=(closed+k*pre[:,None]*q)/(nm[:-1]+k*pre)[:,None]
    cl=np.divide(closed,nm[:-1,None],out=np.full_like(pred,np.nan),where=nm[:-1,None]>0)
    odds=nm[:-1]/(nm[:-1]+k*pre)
    np.testing.assert_allclose(pred.sum(1),1,atol=1e-12)
    gain=np.log(pred[np.arange(n),y]/q[np.arange(n),y]).sum()
    exact=log(.5+.5*nm[-1]/k*size(c,m))
    if not np.isclose(gain,exact,atol=1.e-10,rtol=0):raise ValueError('chain rule')
    return pred,cl,odds,nm,gain-exact

def grade(p,y,q):
    idx=np.arange(len(y));ptrue=p[idx,y]
    assert (ptrue>0).all()
    return dict(acc=tie_score(p,y).mean(),nats=np.log(ptrue*p.shape[1]).mean(),over_urn=np.log(ptrue/q[idx,y]).sum())

def folds(y):
    for i,a in enumerate(y):
        tr=np.delete(y,i,axis=0)
        u,num=np.unique(tr.reshape(len(tr),-1),axis=0,return_counts=True)
        modal=u[np.argmax(num)].reshape(a.shape)
        assert (num==num.max()).sum()==1
        align=np.all(a==modal,axis=-1)
        copied=np.all(a[:,None,:]==tr.reshape(-1,a.shape[1])[None,:,:],axis=-1).any(1)
        yield i,a,tr,modal,align,copied

def analyze(x):
    rows=[];closed=[];supp=[];person=[]
    y=x.y.values.reshape(34,9,42)
    for name,v,c in [('joint',y,6),('side',y//3,2),('speed',y%3,3)]:
        m=42//c
        for i,b,peers,modal,align,copied in folds(v):
            if name=='joint':
                person.append(dict(person=i+1,aligned=align.sum(),copied=copied.sum()))
            for j,l in enumerate(b):
                same=peers[:,j,:];pool=peers.reshape(-1,42)
                info=dict(target=name,person=i+1,block=j+1,aligned=align.sum(),copied=copied[j],primary=x.primary.iloc[i*378])
                q=quota(l,c,m)
                for method,p in [('quota',q),('slot',smoothed(np.eye(c)[same].sum(0))),('uniform',np.full(q.shape,1/c))]:
                    rows.append(dict(**info,model=method,**grade(p,l,q)))
                for method,lib in [('aligned',same),('pool',pool),('reverse',same[:,::-1])]:
                    p,cl,odds,nm,e=match_labels(l,lib,c,m)
                    rows.append(dict(**info,model=method,**grade(p,l,q)))
                    ok=nm[:-1]>0;known=cl[ok];seq=l[ok]
                    closed.append(dict(**info,model=method,n=len(l),present=nm[-1]>0,donors=nm[-1],eligible=ok.sum(),
                      correct=tie_score(known,seq).sum(),zero=(known[np.arange(len(seq)),seq]==0).sum(),
                      forced=((known>0).sum(1)==1).sum(),error=abs(e)))
                    supp.append(pd.DataFrame(dict(**info,model=method,position=np.arange(1,43),matches=nm[:-1],
                           mass=odds,accuracy=tie_score(p,l),log_score=np.log(p[np.arange(len(l)),l]*c))))
    return pd.DataFrame(rows),pd.DataFrame(closed),pd.concat(supp,ignore_index=True),pd.DataFrame(person)
def main(base):
    out=ROOT/'results/S251';out.mkdir(exist_ok=True)
    d=base/'s251';d.mkdir(exist_ok=True)
    x=pd.read_csv(base/'s250/schedule.csv')
    f,h,r,b=analyze(x)
    for name,v in [('scores',f),('closed',h),('trace',r),('person',b)]:v.to_csv(d/(name+'.csv'),index=False)
    g=[x.y,x.s,x.z,x.ISI,x.TargetTrigHW,x.GoTrigHW,x.success,x.ContactRel]
    inv=[]
    for v in g:
        t=v.values.reshape(34,9,42)
        u,k=np.unique(np.where(np.isnan(t),-1,t).reshape(34,-1),return_counts=True,axis=0)
        a,j=np.unique(np.where(np.isnan(t),-1,t).reshape(-1,42),return_counts=True,axis=0)
        inv.append(dict(quantity=v.name,distinct=v.nunique(),occurrences=v.count(),sessions=len(u),
                        largest_session=k.max(),blocks=len(a),largest_block=j.max()))
    pd.DataFrame(inv).to_csv(out/'inventory.csv',index=False)
    b.groupby(['aligned','copied']).size().rename('people').to_csv(out/'session.csv')
    s=[]
    for k,g in [('all',f),('primary',f[f.primary]),('copied',f[f.copied]),('novel',f[~f.copied])]+[
          ('aligned'+str(k),v)for k,v in f.groupby('aligned')]:
        a=g.groupby(['target','model']).agg(people=('person','nunique'),blocks=('block','size'),
             accuracy=('acc','mean'),nats=('nats','mean'),over_urn_block=('over_urn','mean'),
             worst_block=('over_urn','min'),best_block=('over_urn','max'))
        s.append(a.assign(subset=k).reset_index())
    v=pd.concat(s,ignore_index=True)
    v.to_csv(out/'scores.csv',index=False)
    hh=h.groupby(['target','model']).agg(blocks=('block','size'),covered=('present','sum'),available=('eligible','sum'),
                      eligible_correct=('correct','sum'),contradiction=('zero','sum'),forced=('forced','sum'),max_err=('error','max'))
    hh.to_csv(out/'closed.csv')
    r.groupby(['target','model','copied','position']).agg(mass=('mass','mean'),accuracy=('accuracy','mean'),nats=('log_score','mean')).to_csv(out/'trace.csv')
    print(pd.DataFrame(inv).to_string(index=False),b.value_counts(['aligned','copied']))
    print(v[(v.subset.isin(['all','copied','novel']))&(v.target=='joint')].round(5).to_string(index=False))
    print(hh.to_string())
if __name__=='__main__':main(Path(sys.argv[1]))
