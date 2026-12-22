"""S255. Command-locked EEG profiles. Independent sensitivity, no manual ICA."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.ndimage import convolve1d
from scipy.stats import f as fdist
from cmt_fir import GRID,COLUMNS,BETA,AUX
from cmt_schedule import ROOT
from thapa_history import corrected
from stats_common import describe
M=5
POWER=BETA+['hf_'+k for k in AUX]
def duration(x,a,b,grid=GRID):
    i,j=(np.array([a,b])-grid[0])//M
    if i<0 or j>=len(grid)or grid[i]!=a or grid[j]!=b or j<=i:raise ValueError('range')
    return ((x[...,i]+x[...,j])*.5+x[...,i+1:j].sum(-1))/(j-i)
def box(x,width):
    if width%(M*2):raise ValueError
    a=width//M
    w=np.ones(a+1);w[[0,-1]]=.5
    return convolve1d(x,w/a,axis=-1,mode='constant',cval=0.)
def select(x,bounds,kind='max',grid=GRID):
    valid=np.flatnonzero((grid>=bounds[0])&(grid<=bounds[1]))
    if valid[0]<20 or valid[-1]+20>=len(grid):raise ValueError('real flanks required')
    s=box(x,80)[...,valid]
    return valid[(s if kind=='max'else -s).argmax(-1)]
def around(x,ind):
    return np.take_along_axis(box(x,200),ind[...,None],axis=-1)[...,0]
def db(x,y):
    if np.any(y<=0)or np.any(x<=0):raise ValueError('zero power')
    return 10*np.log10(x/y)
def measure(train,test):
    lo=select(train,(-2000,0),'min')
    hi=select(train,(0,800))
    trough=around(test,lo);peak=around(test,hi);base=duration(test,-2500,-2200)
    return dict(pre=db(trough,base),peri=db(peak,trough),area=db(duration(test,0,800),base),
        relative=db(peak,base),trough_ms=GRID[lo],peak_ms=GRID[hi],boundary=(GRID[hi]==800).astype(float))
def one(x,blocks,median=False):
    agg=np.median if median else np.mean
    p=agg(x,axis=0)
    h=measure(p,p)
    odd=agg(x[blocks%2==1],axis=0);even=agg(x[blocks%2==0],axis=0)
    a=measure(odd,even);b=measure(even,odd)
    return dict(**h,**{'held_'+k:(a[k]+b[k])*.5 for k in a})
def context(base):
    d=pd.read_csv(base/'s254/paired.csv')
    h=pd.read_csv(base/'s252/times.csv')
    n=pd.read_csv(base/'s253/native.csv')
    for a in [h,n]:
        keys=['person','block','trial','success','y','z']
        np.testing.assert_array_equal(a[keys],d[keys])
    for k in ['endpoint','contact','interval_go','first_green','gaze','hand','clean','early']:
        d[k]=h[k]
    for m,a in [('native',n),('interpolated',h)]:
        for k in ['rt','mt','pv','pa','mad','valid_k','pv_time']:d[m+'_'+k]=a[k]
    a=pd.read_csv(base/'s251/person.csv')
    d['aligned']=d.person.map(a.set_index('person').aligned)
    return d
def get(base,pid,k):
    f=base/'s255'/f'p{pid:02}'
    h=pd.read_csv(f.with_suffix('.csv'))
    keys=['person','trial','block','coverage','s','z','target','go']
    np.testing.assert_array_equal(k[keys],h[keys])
    with np.load(f.with_suffix('.npz'))as a:
        np.testing.assert_array_equal(a['grid'],GRID);np.testing.assert_array_equal(a['columns'],COLUMNS)
        x=a['data'].astype(float)
    assert np.array_equal(k.coverage.values,np.isfinite(x).all(axis=(1,2)))
    q=k.copy().reset_index(drop=True)
    q['flag']=h.flag.eq(True)
    q['rails']=h.any_eeg_rail.eq(True)
    q['auto']=q.coverage&(~q.flag|(q.flag[q.coverage].mean()>.5))
    q['flat']=h.flat.gt(0)
    return q,x

def groupframes(q,x):
    cov=q.coverage;ok=q.linked
    names={'all':cov,'linked':ok,'auto':q.auto,'median':cov,'success':ok&q.success.eq(1),
           'left':cov&q.s.eq(0),'right':cov&q.s.eq(1),'native':ok&q.native_valid_k&~q.native_mad,
           'interpolated':ok&q.interpolated_valid_k&~q.interpolated_mad}
    for name,mask in names.items():
        for z,h in q[mask].groupby('z'):
            if h.block.mod(2).nunique()<2:raise ValueError('unbalanced folds')
            r=one(x[h.index,:len(POWER)],h.block.to_numpy(),name=='median')
            a=pd.DataFrame(dict(roi=POWER,person=h.person.iloc[0],primary=h.primary.iloc[0],
                    aligned=h.aligned.iloc[0],speed=z,cohort=name,n=len(h),**r))
            if name in ['native','interpolated']:
                for k in ['pv','pa','rt','mt','pv_time']:a[k]=h[name+'_'+k].mean()
            yield a
def repeated(v):
    """One-way within-person ANOVA on a complete rectangular matrix."""
    n,k=v.shape;center=v-v.mean(1,keepdims=True)
    main=n*np.sum(center.mean(0)**2);error=np.sum((center-center.mean(0))**2)
    stat=main*(n-1)/error
    return dict(n=n,df1=k-1,df2=(n-1)*(k-1),F=stat,p=fdist.sf(stat,k-1,(n-1)*(k-1)),eta=main/(main+error))
def participant_center(a):
    return a-a.mean(axis=-1,keepdims=True)
def associations(x,y):
    def corr(a,b):
        return (a*b).sum(axis=(-2,-1))/np.sqrt((a*a).sum(axis=(-2,-1))*(b*b).sum(axis=(-2,-1)))
    u,v=participant_center(x),participant_center(y)
    z,w=u-u.mean(-2,keepdims=True),v-v.mean(-2,keepdims=True)
    den=np.sqrt(np.sum(u*u,axis=(-2,-1))*np.sum(v*v,axis=(-2,-1)))
    main=len(x)*np.sum(u.mean(0)*v.mean(0))/den if x.ndim==2 else x.shape[1]*np.sum(u.mean(1)*v.mean(1),axis=-1)/den
    return np.stack([corr(u,v),corr(z,w),main,(z*w).sum(axis=(-2,-1))/den],axis=-1)
def resample(x,y):
    data=associations(x,y);np.testing.assert_allclose(data[0],data[2]+data[3],atol=1e-12)
    if len(x)<2:raise ValueError
    i=np.random.default_rng(255).integers(0,len(x),(20000,len(x)))
    sims=np.concatenate([associations(x[k],y[k])for k in np.array_split(i,20)])
    ci=np.percentile(sims,[2.5,97.5],axis=0)
    return {key+suffix:v for key,vv in zip(['centered','double','main','residual'],np.stack([data,*ci]).T)
            for v,suffix in zip(vv,['','_lo','_hi'])}
def correlations(v):
    g=v[v.roi.eq('L')&v.primary]
    results=[]
    for m in ['native','interpolated']:
        z=g[g.cohort==m]
        for kind in [m,'linked']:
            h=g[g.cohort==kind]
            for k in ['peri','held_peri']:
                a=h.pivot(index='person',columns='speed',values=k)
                for o in ['pv','pa']:
                    b=z.pivot(index='person',columns='speed',values=o)
                    assert a.index.equals(b.index)
                    results.append(dict(kinematics=m,EEG=kind,metric=k,measure=o,n=len(a),**resample(a.values,b.values)))
    return pd.DataFrame(results)
def within(X,labels):
    groups=labels.max()+1
    s=np.zeros((groups,X.shape[1]));np.add.at(s,labels,X)
    return X-s[labels]/np.bincount(labels)[labels,None]
def residual(X,labels):
    a=X.copy()
    for _ in range(200):
        b=a
        for k in labels:a=within(a,k)
        if np.max(abs(a-b))<1e-12:return a
    raise ArithmeticError('demeaning')
def model(g,position):
    x=np.stack([g.z.eq(1),g.z.eq(2),g.s,g.left,g.right,g.local],1).astype(float)
    groups=[g.person.values]
    if position:groups.append((g.block*42+g.trial).values)
    y=residual(x,groups)
    ratio=(y[:,1]@y[:,1])/np.sum((g.z==2).values.astype(float)**2)
    beta,_,rank,s=np.linalg.lstsq(y[:,:3],y[:,3:],rcond=None)
    return beta,(s>1.e-10).sum(),ratio
def fixed(g):
    rows=[]
    for group,v in [('primary',g[g.primary]),('canonical',g[g.aligned.eq(9)&g.primary]),
                ('independent_order',g[g.aligned.eq(0)&g.primary]),('all',g)]:
        for pos in [False,True]:
            b,rank,ratio=model(v,pos)
            if rank<3:
                assert ratio<1e-12
                for name in ['L','R','L_local']:
                    rows.append(dict(cohort=group,adjust=pos,people=v.person.nunique(),roi=name,rank=rank,
                                     residual_design_ratio=ratio,n=len(v)))
                continue
            jack=np.array([model(v[v.person!=pid],pos)[0]for pid in v.person.unique()])
            for j,k in enumerate(['L','R','L_local']):
                a=jack[:,1,j]
                rows.append(dict(cohort=group,adjust=pos,people=v.person.nunique(),roi=k,rank=rank,
                         residual_design_ratio=ratio,n=len(v),high=b[1,j],medium=b[0,j],side=b[2,j],
                         jack_se=a.std(ddof=0)*np.sqrt(len(a)-1),min_loo=a.min(),max_loo=a.max()))
    return pd.DataFrame(rows)
def main(base):
    out=ROOT/'results/S255';out.mkdir(exist_ok=True);folder=base/'s255analysis';folder.mkdir(exist_ok=True)
    d=context(base)
    results=[];trial=[];quality=[]
    for pid,k in d.groupby('person'):
        q,x=get(base,pid,k)
        results.extend(groupframes(q,x))
        v=q[q.coverage][['person','block','trial','primary','aligned','z','s']].copy()
        for name,j in [('left',0),('right',1),('local',4)]:
            a=x[v.index,j];v[name]=db(duration(a,0,800),duration(a,-2500,-2200))
        trial.append(v)
        quality.append(dict(person=pid,primary=k.primary.iloc[0],n=q.coverage.sum(),linked=q.linked.sum(),
           flag=q.flag.sum(),retained=q.auto.sum(),rails=q.rails.sum(),flat=q.flat.sum(),withheld=q.flag[q.coverage].mean()>.5))
    a=pd.concat(results,ignore_index=True);b=pd.concat(trial,ignore_index=True);r=pd.DataFrame(quality)
    for key,v in [('eeg',a),('quality',r),('trial',b)]:v.to_csv(folder/(key+'.csv'),index=False)
    r.drop(columns='person').groupby('primary').sum().to_csv(out/'quality.csv')
    v=a[a.primary]
    ch={};an=[];effects=[]
    for name,h in [('primary',v),('all34',a),('canonical',v[v.aligned==9]),('independent_order',v[v.aligned==0])]:
        for (cohort,roi),g in h.groupby(['cohort','roi']):
            if name!='primary' and (cohort not in ['all','median','auto']or roi not in ['L','R','L_local']):continue
            for k in ['pre','peri','relative','area','held_pre','held_peri','held_relative','peak_ms','trough_ms','boundary']:
                u=g.pivot(index='person',columns='speed',values=k)
                if u.isna().any().any():raise ValueError
                delta=u[2]-u[0]
                info=dict(subset=name,cohort=cohort,roi=roi,metric=k)
                if name=='primary' and k in ['pre','peri','held_peri','area']and roi in ['L','R','L_local']:
                    an.append(dict(**info,**repeated(u.values)))
                if name=='primary' and cohort=='all' and ((roi=='L'and k in ['pre','peri','held_peri','area'])or
                                                          (roi in ['R','L_local']and k=='peri')):
                    ch[roi+' '+k]=delta
                effects.append(dict(**info,n=len(u),trials=g.n.sum(),slow=u[0].mean(),medium=u[1].mean(),fast=u[2].mean(),
                    estimate=delta.mean(),median=delta.median(),positive=(delta>0).sum(),negative=(delta<0).sum(),
                    se=delta.std()/np.sqrt(len(u))))
    assert len(ch)==6
    t=corrected(ch);t.to_csv(out/'tests.csv',index=False)
    h=pd.DataFrame(effects);h.to_csv(out/'effects.csv',index=False)
    pd.DataFrame(an).to_csv(out/'anova.csv',index=False)
    print(r.drop(columns='person').groupby('primary').sum().to_string())
    print(t[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
    print(h[(h.subset=='primary')&(h.roi=='L')&((h.cohort=='all')|(h.metric=='peri'))].iloc[:,1:12].round(4).to_string(index=False))
    c=correlations(a);c.to_csv(out/'correlation.csv',index=False)
    print(c[c.kinematics.eq('native')][['EEG','metric','measure','centered','double','double_lo','double_hi','main','residual']].round(4).to_string(index=False))
    f=fixed(b);f.to_csv(out/'position.csv',index=False)
    print(f[f.roi=='L'].round(5).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
