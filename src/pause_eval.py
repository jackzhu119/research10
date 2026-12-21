"""S148. A fixed post-action window with a real delay before the next cue.

No current trial measurements enter the forecast, no preceding trial label
is supplied, and the interval's position is independent of next cue timing.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from sklearn.covariance import LedoitWolf
from stats_common import describe,holm
from mi_four_eval import loads
from mi_four import fit
from quota import apply,winners,normalize,outcomes
from pause_source import START,BANDS,SPECTRA,ORDER,FS
from multisite_source import sha,WIDE
from pre_action import reference
from history_forecast import negative

def reduce_cov(q,train,remove=False,n=FS):
    """Fit concurrent auxiliary regression only on calibration rows.

    Applies a fixed projection to the joint unshrunk covariance, then performs
    the same trace-normalized OAS as S144. No temporal extension of support.
    """
    if q.shape[1:]!=(19,19) or not np.isfinite(q).all():raise ValueError
    P=np.eye(14,19)
    if remove:
        center=q[train].mean(0)
        P[:,14:]=-center[:14,14:]@np.linalg.pinv(center[14:,14:],hermitian=True)
    transform=helmert(14)@P
    empirical=transform@q@transform.T
    empirical=(empirical+empirical.transpose(0,2,1))*.5
    tr=np.trace(empirical,axis1=1,axis2=2)
    if np.min(tr)<=0:raise ValueError
    k=empirical.shape[1];mu=tr/k
    alpha=(empirical**2).mean((1,2));den=(n+1.)*(alpha-mu**2/k)
    shrink=np.minimum(np.divide(alpha+mu**2,den,where=den>0,out=np.ones_like(den)),1.)
    c=empirical*(1-shrink[:,None,None])+(mu*shrink)[:,None,None]*np.eye(k)
    return c/tr[:,None,None],P

def power_model(x,train,test,y,k=4):
    if np.any(x<=0) or not np.isfinite(x).all():raise ValueError('Absent spectral support')
    z=np.log(x).reshape(len(x),-1)
    mean=z[train].mean(0);sd=z[train].std(0)
    sd[sd==0]=1.;z=(z-mean)/sd
    a=z[train]
    centers=np.stack([a[y[train]==j].mean(0) for j in range(k)])
    pooled=LedoitWolf(assume_centered=True).fit(a-centers[y[train]])
    w=centers@pooled.precision_
    b=-.5*(w*centers).sum(1)
    return z[test]@w.T+b,dict(w=w,b=b,mean=mean,sd=sd)

def actions(v,train,test,w):
    q=v['cross'][:,w]
    for name,reg in [('eeg',False),('residual',True)]:
        c,P=reduce_cov(q,train,reg)
        m=fit(c[train],v['y'][train])
        yield name,m.predict(c[test]),dict(P=P,r=m.r,w=m.w,b=m.b)
    for name,channels in [('peripheral',slice(14,19)),('muscle',slice(16,19)),('ocular',slice(14,16))]:
        yield name,*power_model(v['power'][:,w,channels],train,test,v['y'])

def evaluate(y,s,k=4):
    # s[i] is obtained *after* i. Only t < i scores may enter the forecast on i.
    u=normalize(s);p=apply(s,(1,)*k)['past'];shift=apply(s,(1,)*k,1)['past']
    for i in range(k):
        copy=s.copy();copy[i::k]=np.arange(k)*1.e4
        np.testing.assert_array_equal(apply(copy,(1,)*k)['past'][i::k],p[i::k])
    vote=winners(p);actual,ref,_,_=reference(y,vote)
    return dict(recovery=outcomes(y,u)['accuracy'],forecast=100*actual,expected=100*ref,
         residual=100*(actual-ref),shifted=outcomes(y,shift)['accuracy'],shuffle=100*negative(y,vote),
         log_score=outcomes(y,p)['log_score'],brier=outcomes(y,p)['brier'])

def asymmetry(power,labels,sensors,rh,lh):
    groups=[('central','LAP4','LAP3'),('average','AVG4','AVG3'),('frontal','FP2','FP1'),
            ('occipital','O2','O1'),('muscle','EMG EMG_RH','EMG EMG_LH')]
    rows=[]
    for loc,a,b in groups:
        if not {a,b}<=set(sensors):continue
        z=np.log(power[:,:,sensors.index(a)])-np.log(power[:,:,sensors.index(b)])
        diff=z[labels==rh].mean(0)-z[labels==lh].mean(0)
        for j,band in enumerate(BANDS):
            for i,s in enumerate(START):
                rows.append(dict(sensor=loc,band=f'{band[0]}-{band[1]}',start=s,contrast=diff[i,j]))
    return rows

def verify(v):
    assert np.all(v['valid']) and v['sensors'].tolist()==SPECTRA and v['channels'].tolist()==ORDER[:19]
    np.testing.assert_array_equal(v['offset'],START);np.testing.assert_array_equal(v['bands'],BANDS)
    assert np.isfinite(v['power']).all() and np.all(v['power']>0)

def unit(v,p,folder):
    verify(v);tr=v['split']=='train';te=v['split']=='test'
    y=v['y'][te];slots=np.arange(len(y))%4+1
    output=dict(y=y,train=np.flatnonzero(tr),test=np.flatnonzero(te))
    rows=[]
    for j,time in enumerate(START):
        for name,s,model in actions(v,tr,te,j):
            ext=name+'_'+str(j)
            output[ext]=s
            for key,a in model.items():output[ext+'_'+key]=a
            values=evaluate(y,s)
            for label,keep in [('all',slots>0),('middle',np.isin(slots,[2,3]))]+[
                (str(i),slots==i) for i in range(1,5)]:
                rows.append(dict(person=p,model=name,start=time,scope=label,events=keep.sum(),
                          **{k:u[keep].mean() for k,u in values.items()}))
    power=[dict(person=p,**row) for row in asymmetry(v['power'][te],y,SPECTRA,0,1)]
    f=folder/f'HGD-{p:02}.npz'
    np.savez_compressed(f,**output)
    return rows,power,dict(person=p,file=f.name,bytes=f.stat().st_size,sha256=sha(f))

def summarize(records,power,dest):
    r=records.groupby(['start','model','scope']).mean(numeric_only=True).drop(columns='person')
    r['events']=records.groupby(['start','model','scope']).events.sum()
    r.to_csv(dest/'scores.csv')
    a=power.groupby(['sensor','band','start']).contrast.agg(['mean','std','size'])
    a.to_csv(dest/'asymmetry.csv')
    tests=[]
    for (sensor,band),u in power.groupby(['sensor','band']):
        z=u.pivot(index='person',columns='start',values='contrast')
        move=z[[.5,1.5,2.5]].mean(1);late=z[5.]
        for k,x in [('active',move),('delay',late),('change',late-move)]:
            tests.append(dict(sensor=sensor,condition=band,metric=k,primary=(sensor=='central' and band=='13-30'),**describe(x)))
    for (name,scope),u in records[records.start==5.].groupby(['model','scope']):
        if scope not in ('all','middle'):continue
        for metric in ['recovery','forecast','residual']:
            if scope=='middle' and metric=='recovery':continue
            if scope=='all' and metric=='residual':continue
            x=u[metric].to_numpy()-(25 if metric!='residual' else 0)
            primary=(scope=='all' and metric=='recovery' and name=='eeg') or (scope=='middle' and metric=='forecast' and name in ('eeg','residual'))
            tests.append(dict(sensor=name,condition=scope,metric=metric,primary=primary,**describe(x)))
    t=pd.DataFrame(tests)
    sel=t.primary;assert sel.sum()==6
    t.loc[sel,'holm']=holm(t[sel].p)
    t.to_csv(dest/'effects.csv',index=False)
    print(t[sel][['sensor','condition','metric','estimate','lo','hi','positive','negative','sign_p','holm']].round(6).to_string(index=False))
    print(r.xs('all',level='scope').recovery.unstack().round(2).to_string())
    print(r.loc[5.].reset_index().query("scope in ('all','middle')")[['model','scope','forecast','expected','shifted','shuffle','log_score']].round(3).to_string(index=False))
    print(a.xs('central',level='sensor')['mean'].unstack().round(3).to_string())

def run(base,folder,dest):
    folder.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    s=[];x=[];rec=[]
    for p,v in loads(base):
        results,b,r=unit(v,p,folder)
        s+=results;x+=b;rec.append(r)
    pd.DataFrame(rec).to_csv(folder/'receipts.csv',index=False)
    summarize(pd.DataFrame(s),pd.DataFrame(x),dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
