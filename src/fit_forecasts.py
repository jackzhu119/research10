"""S517. History, calibrated ERP and joint inputs in clinical BCI-FIT.
Scorers do not receive current test roles. The history feature uses only the
current visible identity and the previous displayed alphabet in the same file.
"""
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from first_order import BASE,tab
from prompt_calibration import calibrate
from fit_views import CHECK,DATA,COMMON
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s517out'


def load(name,k):
    with np.load(DATA/name/f'{k:03d}.npz')as a:return dict(a)


def previous(ids,groups):
    x=np.asarray(ids)
    g=np.asarray(groups)
    if not len(g):return np.zeros(0,np.int8)
    if x.shape!=g.shape or not np.isin(np.diff(g),[0,1]).all()or g[0]!=0:raise ValueError('contiguous inquiries')
    out=np.zeros(len(x),np.int8)
    last=set()
    start=np.flatnonzero(np.r_[True,np.diff(g)!=0])
    for i,j in zip(start,np.r_[start[1:],len(g)]):
        out[i:j]=[v in last for v in x[i:j]]
        last=set(x[i:j])
        if len(last)!=j-i:raise ValueError('multiple displays of same item in one inquiry')
    return out


def choices(g,z,y):
    if y.dtype!=bool or len(z)!=len(y)or g.shape!=z.shape:raise ValueError('unmatched fields')
    n=np.bincount(g)
    if not len(n):return np.zeros((0,3))
    a=np.bincount(g,weights=z)
    b=np.bincount(g,weights=y)
    if b.max()>1 or np.any(n<1):raise ValueError('inquiry')
    hit=np.bincount(g,weights=y*z)
    ok=(a>0)&(a<n)&(b==1)
    return np.c_[a[ok],n[ok]-a[ok],hit[ok]]


def conditional(data):
    a,b,y=np.asarray(data).T
    if not (np.all((a>0)&(b>0))and np.all((y==0)|(y==1))and 0<y.sum()<len(y)):
        raise ValueError('unidentified or separated')
    u=np.log(a/b)
    def score(t):return np.sum(expit(u+t)-y)
    L,R=-1.,1.
    while score(L)>0:L*=2
    while score(R)<0:R*=2
    theta=brentq(score,L,R,xtol=1.e-13)
    assert abs(score(theta))<1.e-8
    return theta


def project(a,mode):
    names=a['channels']
    indices=a['common']if mode=='past'else np.flatnonzero(names!='A2')
    if mode=='past':assert names[indices].tolist()==COMMON
    x=a['wave'][:,4:,:][:,:,indices].astype(float)
    return (x-x.mean(axis=2,keepdims=True)).reshape(len(x),12*len(indices)),tuple(names[indices])


def run():
    out=OUT/'pred'
    d=pd.read_csv(CHECK/'files.csv')
    x=d[d.phase=='copy']
    cal=d[d.phase=='cal']
    # Training arrays come exclusively from the dedicated calibration task.
    training={};history={};case={}
    for a in d.itertuples():
        c=load('clock',a.file);z=load('display',a.file)['code']
        g=c['group']
        state=previous(z,g)
        history[a.file]=(g,state,c['valid'])
        if a.phase=='cal':
            m=load('wave',a.file)
            training[a.file]=(load('answers',a.file)['target'][c['valid']],m)
            save(out/f'{a.file:03d}.npz',history=state)
        else:
            # Sufficient counts only, indexed by file for exclusion in each donor fit.
            case[a.file]=choices(g,state,load('answers',a.file)['target'])
    rows=[];source=[]
    for (p,mode),held in x.groupby(['person','mode']):
        donors=x.loc[(x.person!=p)&(x['mode']==mode)]
        assert not set(donors.file)&set(held.file)
        train=np.concatenate([case[f]for f in donors.file])
        theta=conditional(train)
        source.append(dict(person=p,mode=mode,people=donors.person.nunique(),inquiries=len(train),files=len(donors),
                           beta=theta,odds=np.exp(theta)))
        for (visit,cap),part in held.groupby(['session','nchan']):
            ref=cal[(cal.person==p)&(cal['mode']==mode)]
            models={}
            for label in ('same','past'):
                r=ref[(ref.session==visit)&(ref.nchan==cap)]if label=='same'else ref[ref.session<visit]
                assert len(r)>0 and set(r.file).isdisjoint(set(x.file))
                if label=='past':assert r.session.max()<visit
                tr=[project(training[f][1],label)for f in r.file]
                assert len(set(j[1]for j in tr))==1
                X=np.concatenate([t[0]for t in tr])
                Y=np.concatenate([training[f][0]for f in r.file])
                w,err=calibrate(X,Y)
                models[label]=(w,tr[0][1])
                rows.append(dict(person=p,session=visit,mode=mode,cap=cap,fit=label,n=len(X),cal_files=len(r),
                         channels=len(tr[0][1]),error=err,held=len(part)))
            for a in part.itertuples():
                k=a.file
                g,z,ok=history[k]
                m=load('wave',k)
                preds=dict(history=z,beta=np.float64(theta),learned=z*theta)
                for tag,(w,names)in models.items():
                    Z,h=project(m,tag)
                    assert h==names and len(Z)==ok.sum()
                    current=Z@w
                    preds[tag]=current
                    preds[tag+'_joint']=current+theta*z[ok]
                    preds[tag+'_weights']=w
                save(out/f'{k:03d}.npz',**preds)
    fit=pd.DataFrame(rows);donor=pd.DataFrame(source)
    fit.to_csv(OUT/'training.csv',index=False);donor.to_csv(OUT/'donors.csv',index=False)
    assert len(list(out.glob('*.npz')))==371
    tab(517,'seal',[digest(list(out.glob('*.npz')))])
    tab(517,'training',fit.groupby(['mode','fit']).agg(models=('held','size'),people=('person','nunique'),
        recordings=('held','sum'),min_train=('n','min'),max_train=('n','max'),min_channels=('channels','min'),
        max_channels=('channels','max'),oas_error=('error','max')).reset_index())
    print(len(fit),len(donor),fit.error.max())


if __name__=='__main__':run()
