"""S457. Fit an unmodified no-stop timing audit on actual held commands.

Each item has its own physical membership matrix, all temporal orders observed.
The probe can use only integer time differences and public membership.
"""
from collections import defaultdict
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab,blocks,load_records,LCD
from appliance_eeg import collect,bins,flat,idx,interval,hit,fit_logit
from external_readout import BNCI,TU,Choice,old_bnci,old_tu,eeg,center
from household_controls import raw
from marker_inference import adjust
from composition_scores import sign_test
from terminal_observers import density
from tu_panels import folders
from rotation_decomposition import save

OUT=BASE/'s457out'
TASKS=list(BNCI)+['Center','AMUSE','EP','SP_FF','SP_Inv']+list(LCD)

def timed(u,t):
    assert len(u.A)==len(t)
    if not np.array_equal(t,np.asarray(t,dtype=np.int64)):raise ValueError('noninteger time')
    u.dt=np.diff(np.array(t,dtype=np.int64))
    if not np.all(u.dt>0):raise ValueError('inconsistent chronology')
    return u

def items(tag):
    if tag in BNCI:
        stamps=[]
        for fn in sorted((BASE/'s293features').glob(tag+'-*.npz')):
            with np.load(fn)as a:stamps.extend(a['ticks'])
        vv=list(old_bnci(tag))
        return [timed(v,t)for v,t in zip(vv,stamps,strict=True)]
    if tag in ('Center','AMUSE'):
        q=pd.read_csv(BASE/('s295checks-'+tag)/'episodes.csv.gz').set_index(['person','stage','trial'])
        stamps={}
        for i,p in enumerate(folders(BASE,tag)):
            for s in [0,1]:
                with np.load(p/('view%d.npz'%s))as z:
                    J=z['trial'];ticks=z['ticks']
                    for j in np.unique(J):
                        row=q.loc[(i,s,int(j))]
                        if not row.score:continue
                        k=(i,s,int(row.order))
                        assert k not in stamps
                        stamps[k]=np.sort(ticks[J==j])
        return [timed(v,stamps[v.person,v.stage,v.number])for v in old_tu(tag)]
    if tag in LCD:
        r=collect(tag,['key','frame','phase','person','cue','digits','flash'])
        x=flat(bins(r.flash,'post'));pre=flat(bins(r.flash,'pre'))
        phases='CQ'if tag!='TV'else 'LQ'
        d=load_records(BASE/'s281')
        lookup={(u.stream,u.number):u for stage in phases for u in blocks(d,tag,stage)}
        tasks=[]
        for j in range(len(r.cue)):
            f=lookup[r.key[j],r.frame[j]]
            assert tuple(r.digits[j]+1)==f.digits and f.cue==r.cue[j]+1
            A=np.eye(4,dtype=bool)[r.digits[j]]
            tasks.append(timed(Choice(int(r.person[j]),int(r.phase[j]=='Q'),j,x[j],pre[j],A,int(r.cue[j])),f.ticks))
        return tasks
    out=[]
    for m,t,A,X,ok in raw(tag[:2]):
        if m['tag']!=tag or m['status']!='usable'or not ok.any()or np.any(A[ok].sum(0)==0):continue
        def cv(B):return (B-B.mean(2,keepdims=True)).reshape(len(B),-1)
        f=Choice(m['person'],m['stage'],m['number'],cv(X[ok,4:]),cv(X[ok,:4]),A[ok],int(m['cue']))
        out.append(timed(f,t[ok]))
    return out

def timing(ref,test):
    a=np.concatenate([q.dt for q in ref])
    y=np.concatenate([q.truth[:-1]for q in ref])
    sizes=np.cumsum([len(v.dt)for v in test])
    z=density(a,y,np.concatenate([v.dt for v in test]))
    logits=np.split(z,sizes[:-1])
    out=[]
    for v,lk in zip(test,logits,strict=True):
        f=v.A[:-1].T
        out.append(np.stack((f@lk,f@(lk-lk.mean()),f@np.roll(lk,1)),axis=-1))
    return np.stack(out)

def crossfit(train,test):
    k=train[0].A.shape[1];n=len(train)
    width=min(len(q.A)for q in train)
    h=np.arange(n)%min(5,n)
    A=np.empty((n,k));D=np.empty((n,k,3))
    for f in np.unique(h):
        fit=[v for i,v in enumerate(train)if h[i]!=f]
        val=[v for i,v in enumerate(train)if h[i]==f]
        A[h==f]=eeg(fit,val,'X')
        D[h==f]=timing(fit,val)
    E=eeg(train,test,'X')
    L=timing(train,test)
    A=center(A);E=center(E)
    rms=np.sqrt(np.mean(A*A))
    A/=rms;E/=rms
    # Keep the temporal scale fixed as a sum of log ratios. No score
    # tuning across cohorts. Fit association to OOF calibration commands.
    D-=D.mean(1,keepdims=True)
    L-=L.mean(1,keepdims=True)
    y=np.array([v.y for v in train])
    def design(vv):
        x=np.zeros((len(vv),k,width))
        for j,v in enumerate(vv):
            stop=min(len(v.A),width)
            x[j,:,:stop]=v.A[:stop].T
        return x-x.mean(1,keepdims=True)
    P=design(train);Q=design(test)
    W=fit_logit(P,y)
    combined=np.stack((A,D[:,:,0]),axis=-1)
    w=fit_logit(combined,y)
    ww=fit_logit(np.concatenate([P,combined],axis=2),y)
    w0=fit_logit(np.concatenate([P,A[:,:,None]],axis=2),y)
    pred=dict(timing=L[:,:,0],centered=L[:,:,1],shifted=L[:,:,2],
           eeg=E,order=Q@W,joint=E*w[0]+L[:,:,0]*w[1],joint_shift=E*w[0]+L[:,:,2]*w[1],
           joint_order=Q@w0[:-1]+E*w0[-1],three=Q@ww[:-2]+E*ww[-2]+L[:,:,0]*ww[-1],
           last=np.stack([v.A[-1]for v in test]).astype(float),
           first=np.stack([v.A[0]for v in test]).astype(float),
           uniform=np.zeros_like(E))
    return pred,w

def run(tag):
    cases=items(tag)
    data=[];ledger=[]
    dest=OUT/tag;dest.mkdir(exist_ok=True,parents=True)
    for s in sorted({q.person for q in cases}):
        train=[q for q in cases if q.person==s and q.stage==0]
        test=[q for q in cases if q.person==s and q.stage==1]
        a=dict(tag=tag,person=s,cal=len(train),test=len(test),eligible=int(len(train)>=2 and len(test)>0))
        ledger.append(a)
        if not a['eligible']:continue
        assert not {id(v)for v in train}&{id(v)for v in test}
        pred,w=crossfit(train,test)
        y=np.array([v.y for v in test]);k=pred['eeg'].shape[1]
        d=np.concatenate([q.dt for q in train]);e=np.concatenate([q.dt for q in test])
        a.update(ticks_train=len(np.unique(d)),ticks_test=len(np.unique(e)),intervals=len(e),
                 unseen=np.sum(~np.isin(e,np.unique(d))),constant=int(np.ptp(d)==0 and np.ptp(e)==0),
                 balanced=sum(np.ptp(q.A.sum(0))==0 for q in test))
        save(dest/('%02d.npz'%s),y=y,number=np.array([q.number for q in test]),weights=w,**pred)
        for name,L in pred.items():
            p=hit(L,y)
            data.append(dict(**a,k=k,model=name,estimate=p.mean(),hits=p.sum(),
                             tied=np.sum(np.isclose(L,L.max(1,keepdims=True),atol=1.e-10,rtol=0).sum(1)>1)))
    l=pd.DataFrame(ledger)
    l.to_csv(OUT/(tag+'_coverage.csv'),index=False)
    f=pd.DataFrame(data)
    f.to_csv(OUT/(tag+'_hits.csv'),index=False)
    print(tag,len(l),l.test.sum(),f.groupby('model').estimate.mean().round(4)[['timing','centered','eeg','order','joint','joint_order','three']].to_list(),flush=True)

def report():
    acc=[];cov=[];diff=[];cross=[]
    for tag in TASKS:
        f=pd.read_csv(OUT/(tag+'_hits.csv'))
        l=pd.read_csv(OUT/(tag+'_coverage.csv'))
        a=f.pivot(index='person',columns='model',values='estimate')
        good=l[l.eligible==1]
        k=int(f.k.iloc[0])
        meta=dict(tag=tag,k=k,people=len(a),n=int(good.test.sum()))
        cov.append(dict(**meta,total=l.test.sum(),training_people=len(l),cal=good.cal.sum(),
            balanced=good.balanced.sum(),constant=good.constant.sum(),intervals=good.intervals.sum(),
            unseen=good.unseen.sum(),minimum_ticks=good.ticks_train.min(),maximum_ticks=good.ticks_train.max()))
        ii=idx(tag,[tag]*len(a),seed=457)
        for key,v in a.items():
            h=f[f.model==key]
            acc.append(dict(**meta,model=key,chance=1/k,tied=h.tied.sum(),micro=h.hits.sum()/h.test.sum(),**interval(v.to_numpy(),ii)))
        for left,right,kind in [('timing','uniform','timing'),('joint','eeg','gain'),
                               ('centered','uniform','centered'),('shifted','uniform','shifted'),
                               ('order','uniform','order'),('joint','joint_shift','replacement'),
                               ('joint_order','eeg','gain_order'),('three','joint_order','increment'),
                               ('three','eeg','total_gain')]:
            v=(a[left]-a[right]).to_numpy();pos,neg,p=sign_test(v)
            diff.append(dict(**meta,contrast=kind,pos=pos,neg=neg,p=p,**interval(v,ii)))
        if tag not in LCD:
            if tag in BNCI+TU:
                q=pd.read_csv(BASE/'s386out'/(tag+'.csv'))
                metric='hit'
            else:
                q=pd.read_csv(BASE/'s395out'/(tag[:2]+'_accuracy.csv'))
                q=q[(q.budget=='all')&(q.tag==tag)]
                metric='accuracy'
            b=q.groupby(['person','model'])[metric].mean().unstack()
            assert set(b.index)==set(a.index)
            for old,new in [('eeg','eeg'),('joint','joint_order'),('order','order')]:
                err=(b[old]-a[new]).abs().max()
                cross.append(dict(**meta,model=old,maxdiff=err))
                assert err<1.e-8,(tag,old,err)
    q=[r for r in diff if r['contrast'] in ('timing','gain')]
    for row,p in zip(q,adjust([h['p']for h in q])):row['holm']=p
    for name,rows in [('accuracy',acc),('changes',diff),('primary',q),('coverage',cov),('parity',cross)]:tab(457,name,rows)
    print(pd.DataFrame(acc).pivot(index='tag',columns='model',values='estimate')[['timing','centered','eeg','order','joint','three']].round(4).to_string())

if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='report':report()
        else:run(name)
