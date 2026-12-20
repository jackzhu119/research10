"""Locked balanced-block diagnostic and strictly past-only correction, S10."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from stats_common import describe,holm
from reversal import R

def validate(t):
    assert t.groupby(R).size().eq(25).all()
    assert t.groupby(R).ngroups==len(t)//25
    assert np.array_equal(t.slot.values,np.tile(np.arange(1,26),len(t)//25))
    assert t.groupby(R).native_index.diff().dropna().eq(1).all()
    assert t.Y.isin([-1,1]).all() and t.X.between(-1,1).all()

def blocks(t):
    a=t[t.slot.lt(25)&t.slot.mod(2).eq(1)].copy().reset_index(drop=True)
    b=t[t.slot.mod(2).eq(0)].reset_index(drop=True)
    assert (a[R]==b[R]).all().all() and (b.slot-a.slot).eq(1).all()
    a['M']=(a.X+b.X)/2
    a['H']=(a.Y*a.X+b.Y*b.X)/2
    a['keep']=a.Y!=b.Y
    groups=a[a.keep].groupby(R+['previous_Y','Y'])
    a['g']=groups.ngroup()
    a['count']=groups.M.transform('size')
    i=np.flatnonzero((a.slot<23)&a.keep&a.keep.shift(-1,fill_value=False));j=i+1
    assert np.array_equal(a.loc[i,R].values,a.loc[j,R].values)
    e=a.loc[i,R].reset_index(drop=True)
    same=a.g.values[i]==a.g.values[j]
    n=a['count'].values[i]
    assert (n[same]>1).all()
    e['both_singleton']=(n==1)&(a['count'].values[j]==1)
    e['same_stratum']=same
    for col in ['M','H']:
        x=a[col].to_numpy()
        mean=groups[col].transform('mean').reindex(a.index).to_numpy()
        reference=mean[i]*mean[j]
        var=groups[col].transform('var').reindex(a.index).to_numpy()
        # For distinct draws from the same finite population, Cov(X,Y)=-s^2/n.
        reference[same]-=var[i[same]]/n[same]
        e[col+'_raw']=100*x[i]*x[j]
        e[col+'_reference']=100*reference
        e[col]=e[col+'_raw']-e[col+'_reference']
    e['M_minus_H']=e.M-e.H
    return e

def histories(t):
    # Inputs are measured X only. No target, outcome, current duration or artifact.
    g=t.groupby(R,sort=False).X
    t=t.copy()
    t['local']=(g.shift(1)+g.shift(2))/2
    t['one']=g.shift(1)
    t['far']=(g.shift(7)+g.shift(8))/2
    t['prefix']=(g.cumsum()-t.X)/(t.slot-1).replace(0,np.nan)
    t['Y2']=t.groupby(R).Y.shift(2)
    return t

def train(d):
    # Within run, same ordered past two and same current target. No smoothing.
    x=d[d.slot>=3].copy()
    g=x.groupby(R+['Y2','previous_Y','Y'])
    out={}
    for pred in ('local','one'):
        h=x[pred]-g[pred].transform('mean')
        y=x.X-g.X.transform('mean')
        a=pd.DataFrame(dict(num=h*y,den=h*h)).groupby(x.person).sum()
        loo=a.sum()-a
        assert (loo.den>0).all()
        out[pred]=(loo.num/loo.den,a)
    return out

def correct(t,trained):
    x=t.copy()
    for pred in ('local','one','prefix','far'):
        beta=x.person.map(trained[pred if pred in trained else 'local'][0]) if pred!='prefix' else 1
        # The local correction starts at slot 3. A one-lag comparator can start at slot 2.
        x['s_'+pred]=x.X-beta*x[pred].fillna(0)
    return x

def pairs(t,cut=3,conditional=True):
    n=len(t)//25
    y=t.Y.values.reshape(n,25)
    use=np.arange(1,26)>=cut
    valid=(y[:,:,None]==1)&(y[:,None,:]==-1)&use[None,None,:]&use[None,:,None]
    if conditional:
        assert cut>=3
        for h in [1,2]:
            prev=np.roll(y,h,axis=1)
            valid &= (prev[:,:,None]==prev[:,None,:])
    run,a,b=np.where(valid)
    return run*25+a,run*25+b

def ranking(d,cut=3,conditional=True,measures=('X','s_local','s_one','s_prefix')):
    i,j=pairs(d,cut,conditional)
    r=pd.DataFrame({'person':d.person.values[i]})
    for k in measures:
        x=d[k].to_numpy()
        r[k]=50*(np.sign(x[i]-x[j])+1)
    return r.groupby('person').mean(),len(i)

def outcomes(d):
    p=pd.DataFrame({'person':d.person,'Y':d.Y})
    for name in ['X','s_local','s_one','s_prefix']:
        p[name]=50*(1+np.sign(d[name])*d.Y)
    r=p.groupby(['person','Y']).mean()
    a=r.groupby('person').mean()
    a['negative_recall_delta']=(r.s_local-r.X).xs(-1,level='Y')
    a['positive_recall_delta']=(r.s_local-r.X).xs(1,level='Y')
    a['gain']=(p.s_local-p.X).clip(lower=0).groupby(p.person).mean()
    a['loss']=(p.X-p.s_local).clip(lower=0).groupby(p.person).mean()
    return a

def analyze(data,out,train_session=5,visits=(6,7),save_internal=None):
    rows=[];count=[];training=[];private=[]
    for axis,d in data.groupby('axis'):
        d=histories(d.sort_values(R+['slot']).reset_index(drop=True))
        validate(d)
        tr=d[d.session==train_session]
        trained=train(tr)
        for k,(beta,m) in trained.items():
            training.append(dict(axis=axis,feature=k,n=len(beta),full=m.num.sum()/m.den.sum(),min_leave_out=beta.min(),max_leave_out=beta.max()))
        for vs in [visits]+[(x,) for x in visits]:
            fold='pooled' if len(vs)>1 else str(vs[0])
            test=correct(d[d.session.isin(vs)].reset_index(drop=True),trained)
            assert len(test)==len(vs)*62*150
            e=blocks(test)
            result=e.groupby('person')[['M_raw','M_reference','M','H_raw','H_reference','H','M_minus_H']].mean()
            def record(metric,x):
                assert len(x)==62 and x.index.tolist()==list(range(1,63))
                primary=fold=='pooled' and metric in ('M','M_minus_H','conditional_delta')
                rows.append(dict(axis=axis,visit=fold,metric=metric,primary=primary,**describe(x)))
            for k in result:record(k,result[k])
            for name,cond,cut in [('conditional',True,3),('within_run',False,1)]:
                p,n=ranking(test,cut,cond)
                for k in p:record(name+'_'+k,p[k])
                for k,label in [('X','delta'),('s_one','minus_one'),('s_prefix','minus_prefix')]:
                    record(name+'_'+label,p.s_local-p[k])
                if cond:
                    result['conditional_delta']=p.s_local-p.X
                    count.append(dict(axis=axis,visit=fold,trials=len(test),comparisons=n,blocks=len(e),
                        both_singleton=e.both_singleton.sum(),same_stratum=e.same_stratum.sum(),capped=test.cap1000.sum()))
            far,_=ranking(test,9,True,('s_local','s_far'))
            record('conditional_local_minus_far',far.s_local-far.s_far)
            b=outcomes(test)
            for k in b:record('BA_'+k,b[k])
            record('BA_delta',b.s_local-b.X)
            private.append(result.reset_index().assign(axis=axis,visit=fold))
    a=pd.DataFrame(rows)
    assert a.primary.sum()==6
    a.loc[a.primary,'holm']=holm(a.loc[a.primary,'p'])
    out.mkdir(exist_ok=True,parents=True)
    a.to_csv(out/'estimates.csv',index=False)
    pd.DataFrame(count).to_csv(out/'support.csv',index=False)
    pd.DataFrame(training).to_csv(out/'training.csv',index=False)
    if save_internal:pd.concat(private).to_csv(save_internal,index=False)
    print(a[a.primary|((a.visit=='pooled')&a.metric.isin(['H','BA_delta','conditional_minus_one','conditional_minus_prefix','conditional_local_minus_far']))][['axis','metric','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
if __name__=='__main__':
    analyze(pd.read_csv(sys.argv[1],float_precision='round_trip'),Path(sys.argv[2]),save_internal=sys.argv[3] if len(sys.argv)>3 else None)
