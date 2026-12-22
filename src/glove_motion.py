"""S266. Continuous common clock perturbations without signal registration.

Time in half microseconds. An increment on [u,v] belongs to a cue a's
window [a+2+d,a+5+d) iff v-a-5 < d <= u-a-2. Sweep changes just to
the right of each endpoint. Opposite events at the same coordinate
must be batched. At the left boundary use the actual boundary value,
and there is no jump after the right boundary. This covers all real
d, including exact coincidences and discontinuities. Offsets are
shared by all events in a stream, separate across streams. Thus lower
endpoints add exactly across views and across participants. They
cannot be recombined into simultaneous extrema of different contrasts.
"""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from glove_clocks import metadata,ROOT
from thapa_history import corrected
S=2_000_000
PHASE=['rest','imagery','execution']
GESTURE=['open','wrist','tap']
FEATURE=['tips','flexion','normal','pinch','palm','pairs','duration']
CONTRAST={'EI':np.array([0,-1,1]),'ER':np.array([-1,0,1]),'IR':np.array([-1,1,0])}
def endpoints(l,r,v,b):
    """Return states at -b and immediately after each jump in [-b,b)."""
    if np.any(l>=r) or b<0 or len(l)!=len(r) or len(l)!=len(v):raise ValueError
    first=v[(l < -b)&(r>=-b)].sum(0)
    i=(-b<=l)&(l<b);j=(-b<=r)&(r<b)
    change=np.r_[l[i],r[j]];diff=np.concatenate([v[i],-v[j]])
    if not len(change):return np.array([-b]),first[None]
    order=np.argsort(change,kind='stable')
    t=change[order]
    idx=np.r_[0,1+np.flatnonzero(np.diff(t))]
    jumps=np.add.reduceat(diff[order],idx,axis=0)
    states=np.concatenate([first[None],first[None]+np.cumsum(jumps,axis=0)])
    return np.r_[-b,t[idx]],states

def stream(path):
    q=np.load(path);raw=q['clock'];pose=q['pose']
    z=np.rint(raw[:,0]*2).astype('int64')
    epoch=np.rint(raw[:,1]*S).astype('int64')
    intercept=np.median(epoch+S//2-z)
    if int(intercept)!=intercept:raise ValueError
    u=z+int(intercept)
    time,i,rev=np.unique(u,return_index=True,return_inverse=True)
    assert np.all(raw[i,2][rev]==raw[:,2]) and (np.diff(raw[i,2])>0).all()
    np.testing.assert_equal(pose[i][rev],pose)
    assert (time[1:]>time[:-1]).all()
    c=raw[i];a=pose[i];ok=c[:,6]==1
    hands=c[:,7];same=(np.diff(hands)==0)
    valid=ok[1:]&ok[:-1]&same
    wrist=a[:,6:9];palm=a[:,9:12];normal=a[:,12:15]
    tips=a[:,25:].reshape(-1,5,3)
    def dist(x):return np.linalg.norm(x,axis=-1)
    def step(x):return dist(np.diff(x,axis=0))
    tip=step(tips).mean(1)
    flexion=np.abs(np.diff(dist(tips-wrist[:,None]),axis=0)).mean(1)
    pinch=np.abs(np.diff(dist(tips[:,0]-tips[:,1])))
    v=np.column_stack([tip,flexion,step(normal),pinch,step(palm),np.ones(len(tip)),np.diff(time)/S])
    assert np.isfinite(v[valid]).all()
    d=np.abs((u-epoch-S//2)/S)
    info=dict(unique=len(time),bad_right=(~ok).sum(),switches=(~same&ok[1:]&ok[:-1]).sum(),
         deviations_over_one_second=np.sum(d>1),max_dev=d.max(),q999=np.quantile(d,.999),offset=int(intercept),
         span=(time[-1]-time[0])/S,first=time[0]/S,last=time[-1]/S,
         valid_pairs=valid.sum(),max_ordered_gap=np.diff(time).max()/S)
    return time[:-1][valid],time[1:][valid],v[valid],info

def triplets(cues,codes):
    np.testing.assert_array_equal(codes,1+np.arange(len(codes))%17)
    for i in range(0,len(cues),17):
        for j in range(3):
            p=i+j*6+np.arange(0,5,2)
            if p[-1]<len(codes):
                a=cues[p]
                assert np.all(np.diff(a)>0)
                yield i//17,GESTURE[j],a

def movement(u,t,v,cue,b):
    i=np.searchsorted(u,cue+2*S-b,side='left')
    j=np.searchsorted(t,cue+5*S+b,side='left')
    l=t[i:j]-cue-5*S
    r=u[i:j]-cue-2*S
    keep=l<r
    l,r,v=l[keep],r[keep],v[i:j][keep]
    _,w=endpoints(l,r,v,b)
    mid=v[(l<0)&(r>=0)].sum(0)
    return l,r,v,mid,w.min(0),w.max(0)

def evaluate_view(base,pid,axis,path):
    u,t,v,q=stream(path)
    _,a,codes=metadata(base,pid)
    dates=np.rint(a*S).astype('int64')
    q.update(person=pid,view=axis,first_from_start=a[0]-q['first'],last_to_end=q['last']-a[-1])
    out=[];individual=[]
    for bound in [1,2]:
        b=bound*S
        joint={k:[]for k in GESTURE}
        for cycle,gesture,cues in triplets(dates,codes):
            phases=[movement(u,t,v,h,b)for h in cues]
            keep=all(low[5]>0 for l,r,x,mid,low,high in phases)
            for label,h,(_,_,_,mid,low,high)in zip(PHASE,cues,phases,strict=True):
                z=dict(person=pid,view=axis,cycle=cycle,gesture=gesture,phase=label,bound=bound,used=keep,
                    eeg_complete=h+6*S<=582*S,start=h/S,min_pairs=low[5],min_duration=low[6])
                z.update(zip(FEATURE,mid,strict=True))
                individual.append(z)
            if keep:joint[gesture].append(phases)
        for gesture in GESTURE+['all']:
            chosen=sum(joint.values(),[])if gesture=='all'else joint[gesture]
            n=len(chosen)
            if not n:raise ValueError('no complete triplets')
            for key,sign in CONTRAST.items():
                z=[(l,r,x*s,mid*s)for phases in chosen for (l,r,x,mid,_,_),s in zip(phases,sign,strict=True)if s]
                l,r,val,mid=map(np.concatenate,zip(*z))
                _,states=endpoints(l,r,val,b)
                nominal=mid.reshape(-1,len(FEATURE)).sum(0)/n
                lo=states.min(0)/n;hi=states.max(0)/n
                if np.any(lo>nominal+1.e-9)or np.any(hi<nominal-1.e-9):raise ArithmeticError
                for j,k in enumerate(FEATURE):
                    out.append(dict(person=pid,view=axis,bound=bound,gesture=gesture,measure=k,contrast=key,
                           n=n,nominal=nominal[j],lower=lo[j],upper=hi[j]))
    return q,individual,out

def finish(d,q,t,x):
    out=ROOT/'results/S266';out.mkdir(exist_ok=True)
    c=pd.read_csv(d/'clock.csv')
    e=c.merge(q,on=['person','view'],validate='one_to_one')
    a=e.groupby('view')
    b=a[['frames','complete_right','no_hands','left_only','multiple','decreases','duplicates','duplicate_id',
         'database_decreases','unique','bad_right','switches','deviations_over_one_second','valid_pairs']].sum()
    b['people']=a.person.nunique()
    for k in ['max_dev','q999','max_ordered_gap','clock_gap','first_from_start','last_to_end','dt_median']:
        b[k+'_max']=a[k].max();b[k+'_min']=a[k].min()
    b.to_csv(out/'clock.csv')
    f=t.groupby(['view','bound','gesture','phase'])
    z=f.agg(records=('start','size'),used=('used','sum'),complete_EEG=('eeg_complete','sum'),
           no_pairs=('pairs',lambda x:(x==0).sum()))
    z.to_csv(out/'coverage.csv')
    a=t[t.used]
    r=a.groupby(['bound','gesture','phase','person','view'])[FEATURE+['min_pairs','min_duration']].mean()
    r=r.groupby(level=['bound','gesture','phase','person']).mean()
    r=r.groupby(level=['bound','gesture','phase']).mean()
    r.to_csv(out/'motion.csv')
    fields=['bound','gesture','measure','contrast']
    assert (x.groupby(fields+['person']).size()==2).all()
    p=x.groupby(fields+['person'])[['nominal','lower','upper']].mean()
    p.to_csv(d/'people.csv')
    v=p.groupby(level=fields);s=v.mean()
    s['people']=v.nominal.size();s['positive']=v.nominal.apply(lambda w:(w>0).sum())
    s['certified_positive']=v.lower.apply(lambda w:(w>0).sum())
    s['certified_negative']=v.upper.apply(lambda w:(w<0).sum())
    s.to_csv(out/'sensitivity.csv')
    ch={}
    for label,key in [('all','EI'),('all','ER'),('all','IR')]+[(k,'EI')for k in GESTURE]:
        for at in ['nominal','lower']:
            u=p.loc[(1,label,'tips',key),at]
            assert len(u)==10 and np.isfinite(u).all()
            ch[' '.join([label,key,at])]=u
    w=corrected(ch);w.to_csv(out/'tests.csv',index=False)
    print(b.T.round(5).to_string())
    print(z.groupby(['view','bound','phase']).sum().to_string())
    print(r.loc[1].round(5).to_string())
    print(w[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
    print(s.xs('tips',level='measure').xs('all',level='gesture').round(4).to_string())
def main(base):
    d=base/'s266'
    q=[];t=[];x=[]
    for path in sorted(d.glob('g??[HV].npz')):
        pid=int(path.stem[1:3])
        a,b,c=evaluate_view(base,pid,path.stem[3],path)
        q.append(a);t+=b;x+=c
    q,t,x=map(pd.DataFrame,(q,t,x))
    assert len(q)==20
    q.to_csv(d/'views.csv',index=False);t.to_csv(d/'triplets.csv',index=False)
    x.to_csv(d/'bounds.csv',index=False)
    finish(d,q,t,x)
if __name__=='__main__':main(Path(sys.argv[1]))
