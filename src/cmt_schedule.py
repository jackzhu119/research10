"""S250. Independent assignment and clock audit for OpenNeuro ds009152."""
from pathlib import Path
import sys,re
from math import comb,prod
from itertools import combinations_with_replacement
from math import factorial
import numpy as np,pandas as pd
from grip_native import quota
from choice_logit import tie_score
from thapa_history import smoothed
ROOT=Path(__file__).resolve().parents[1]
def expected(c,m):
    """Extreme and entropy moments by multivariate hypergeometric counts."""
    total=np.zeros(c*m+1,dtype=object);v=np.zeros(c*m+1);h=v.copy()
    for a in combinations_with_replacement(range(m+1),c):
        n=sum(a)
        if not n:continue
        w=prod(comb(m,i)for i in a)*factorial(c)//prod(factorial(a.count(i))for i in set(a))
        total[n]+=w
        v[n]+=max(a)*w/n
        p=np.array(a)/n;p=p[p>0]
        h[n]+=np.sum(p*np.log(c*p))*w
    assert all(total[n]==comb(c*m,n) for n in range(1,c*m+1))
    return np.array([v[:0:-1],h[:0:-1]])/total[:0:-1].astype(float)

def load(base):
    f=base/'ms/CMT-Behavior'
    d=pd.read_csv(base/'research/cmt/analytic_cohort.csv').set_index('participant_id')
    allrows=[]
    for a in sorted(f.glob('*/beh/*_beh.tsv')):
        m=re.fullmatch(r'(sub-(\d+))_task-cmt_acq-block_run-(\d+)_beh.tsv',a.name)
        assert m and a.parent.parent.name==m[1]
        r=pd.read_csv(a,sep='\t',na_values=['n/a'])
        assert np.array_equal(r.trial,np.arange(1,43))
        allrows.append(r.assign(person=int(m[2]),block=int(m[3]),primary=d.loc[m[1],'adherent']))
    x=pd.concat(allrows,ignore_index=True)
    assert not x.duplicated(['person','block','trial']).any()
    assert len(x)==34*9*42 and x.person.nunique()==34 and x.primary.sum()==33*9*42
    assert set(x.block)==set(range(1,10))
    s=x.side.map(dict(left=0,right=1));z=x.speedLabel.map(dict(low=0,med=1,high=2))
    y=3*s+z
    assert ((x.condStr==x.side+'_'+x.speedLabel)&(x.speed_deg_s==75+30*z)&(x.GoTrigCode==21+y)&
            (x.TargetTrigCode==11+y)).all()
    assert x.ISI.between(1,2.5).all() and (x.Feedback.map({'Perfect!!':1,'Too slow.':0})==x.success).all()
    dt=x.GoTrigHW-x.TargetTrigHW
    assert (dt>0).all()
    e=dt-(x.GoTrigRel-x.TargetTrigRel)
    gap=x.TargetTrigHW-x.GoTrigHW.shift()
    gap[x.block.ne(x.block.shift())|x.person.ne(x.person.shift())]=np.nan
    return x.assign(y=y,s=s,z=z,preview=dt,discrepancy=e.abs(),gap=gap,
            gap_block=(x.TargetTrigHW-x.GoTrigHW.shift()).where(x.trial.eq(1)&x.block.gt(1)),
            start_implied=x.TargetTrigHW-x.TargetTrigRel,start_shift=x.TargetTrigHW-x.TargetTrigRel-x.GoTrigHW.shift())

def prefix(train,seq,c):
    # Match the observed sequence so far against the first four complete blocks.
    # Zero support under a matching prefix is a model contradiction.
    ok=np.ones(len(train),bool)
    p=np.empty((len(seq),c));k=[]
    for i,y in enumerate(seq):
        k.append(ok.sum())
        p[i]=np.bincount(train[ok,i],minlength=c)/ok.sum() if ok.any() else 1/c
        ok=ok&(train[:,i]==y)
    return p,np.array(k)

def forecast(x,name,c,m):
    a=x[name].to_numpy().reshape(34,9,c*m)
    h=a[:,:4]
    hist=np.eye(c)[h].sum(1)
    ev,eh=expected(c,m)
    byrun=[];sc=[]
    for i,person in enumerate(a):
        tr=h[i]
        trans=np.zeros((c,c));np.add.at(trans,(tr[:,:-1],tr[:,1:]),1)
        pos=smoothed(hist.sum(0)-hist[i])
        first=smoothed(trans)
        for j,g in enumerate(person):
            repeats=[(g[k:]==g[:-k]).sum()for k in [1,2]]
            byrun.append(dict(person=i+1,block=j+1,complete=np.all(np.bincount(g,minlength=c)==m),
              order=bytes(g.astype('uint8')),same=repeats[0],same2=repeats[1],
              triples=((g[:-2]==g[1:-1])&(g[1:-1]==g[2:])).sum()))
            if j<4:continue
            z=np.full((c*m,c),1/c)
            pp,k=prefix(tr,g,c)
            p=dict(uniform=z,previous=np.vstack([z[0],first[g[:-1]]]),position=pos,template=pp)
            try:p['quota']=quota(g,c,m)
            except ValueError:pass
            for key,f in p.items():
                assert np.allclose(f.sum(1),1)
                fobs=f[np.arange(c*m),g]
                sc.append(pd.DataFrame(dict(person=i+1,block=j+1,trial=np.arange(1,c*m+1),model=key,
                        accuracy=tie_score(f,g),zero=(fobs<=0),gain=np.log(c*np.where(fobs>0,fobs,1/c)),
                        support=(f>0).sum(1),templates=k,expected=ev,reference=eh)))
    return pd.DataFrame(byrun),pd.concat(sc,ignore_index=True)
def main(base):
    out=ROOT/'results/S250';out.mkdir(exist_ok=True)
    d=base/'s250';d.mkdir(exist_ok=True)
    x=load(base)
    x.to_csv(d/'schedule.csv',index=False)
    clocks=x[['preview','gap','gap_block','discrepancy','TargetTrigRel','GoTrigRel','ISI']]
    t=clocks.describe(percentiles=[.01,.5,.99]).T
    t['nonpositive']=(clocks<=0).sum()
    t.to_csv(out/'hardware.csv')
    print(t.round(7).to_string())
    runs=[];metrics=[];pos=[]
    for name,col,c,m in [('condition','y',6,7),('side','s',2,21),('speed','z',3,14)]:
        q,f=forecast(x,col,c,m)
        f.to_csv(d/(name+'.csv'),index=False)
        for kind,sub in [('all',q),('train',q[q.block<=4]),('held',q[q.block>4])]:
            runs.append(dict(target=name,split=kind,n=len(sub),balanced=sub.complete.sum(),unique=sub.order.nunique(),
                   lag1=sub.same.sum(),lag2=sub.same2.sum(),triples=sub.triples.sum(),lag1_rate=sub.same.mean()/41,
                   lag2_rate=sub.same2.mean()/40,triple_rate=sub.triples.mean()/40,
                   same_random=(m-1)/(m*c-1),triple_random=(m-1)*(m-2)/(41*40)))
        for k,g in f.groupby('model'):
            bad=g.zero.sum()
            metrics.append(dict(target=name,model=k,n=len(g),missing=34*210-len(g),contradictions=bad,
               accuracy=g.accuracy.mean(),gain_nats=g.gain.mean() if bad==0 else np.nan,
               forced=(g.support==1).sum(),templates=(g.templates>0).sum() if k=='template' else np.nan,
               expected=g.expected.mean() if k=='quota'else np.nan,expected_gain=g.reference.mean() if k=='quota' else np.nan))
        if (f.model=='quota').any():
            a=f[f.model=='quota'].groupby('trial').agg(observed=('accuracy','mean'),expected=('expected','mean'),
              nats=('gain','mean'),reference=('reference','mean'),n=('trial','size'))
            pos.append(a.assign(target=name).reset_index())
    for key,v in [('design',pd.DataFrame(runs)),('forecasts',pd.DataFrame(metrics)),('positions',pd.concat(pos,ignore_index=True))]:
        v.to_csv(out/(key+'.csv'),index=False)
        if key!='positions':print(v.round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
