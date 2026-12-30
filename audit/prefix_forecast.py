"""S703. Calibrate the diagnostic only on older foreign cohorts, then
carry both output-based risks to Shin 2017 A. One fit per person and head.
"""
import sys
import numpy as np,pandas as pd
from prefix_transport import (BASE,ROOT,IDS,FEATURES,RUNS,name,read,truth,save,receipt,
                    verify,tab)
import paired_risk as prior
from power_state import Fitted,HEADS
from quiet_risk import ErrorCurve,brier,rates
from direction_audit import compare,adjust,stats
from cue_check import direction,audit

OUT=BASE/'s703pred'
REPORT=BASE/'s703audit'


def foreign():
    prior.verify()
    q,e=[np.concatenate(z)for z in zip(*(prior.reference(g)[:2]for g in prior.PANEL))]
    assert q.shape==(103,2,10)and e.shape==(103,2,2)
    base=e.mean(0)
    coeff={};details=[]
    for j,h in enumerate(HEADS):
        for k in (0,1):
            m=ErrorCurve.fit(q[:,j^k],e[:,j])
            coeff[j,k]=m
            details.append(dict(head=h,stream=HEADS[j^k],training=len(e),left=m.left,right=m.right,
                                 slope=m.slope,prior_left=base[j,0],prior_right=base[j,1]))
    return coeff,base,int(e.max(2).mean(0).argmin()),details


def freeze():
    verify()
    coeff,base,fixed,details=foreign()
    for i in IDS:
        z=read(i)
        models=[Fitted(z['task'][0],z['train'],z['one'][0],h)for h in HEADS]
        forecast=[];votes=[];task=[];chosen=[]
        for d in [1,2]:
            # No requested side or later task signal in this decision.
            margin=np.stack([m.score(z['two'][d])for m in models])
            q=margin>0
            v=np.empty((2,3,2))
            for j in range(2):
                v[j,0]=coeff[j,0].predict(q[j])
                v[j,1]=coeff[j,1].predict(q[1-j])
                v[j,2]=base[j]
            chosen.append(int(v[:,0].max(1).argmin()))
            forecast.append(v);votes.append(margin)
            task.append(np.stack([m.score(z['task'][d])for m in models]))
        save(name(OUT,i),risk=np.stack(forecast),quiet=np.stack(votes),task=np.stack(task),
             chosen=chosen,fixed=fixed,heads=HEADS)
    tab(703,'models',details)
    tab(703,'seal',[receipt(OUT)])
    print('Stored blinded choices and both-cue forecasts',len(IDS))


def average(view,g,summary):
    a=view.groupby('person').mean(numeric_only=True)
    assert len(a)==29 and len(view)==2*len(a)
    summary.append(dict(method=g,n=len(a),records=len(view),preference=float(a.use_second.mean()),
         first_accuracy=a['first'].mean(),ba=a.ba.mean(),minimum=a.lower.mean()))


def evaluate():
    verify(True)
    assert receipt(OUT)==pd.read_csv(ROOT/'results/S703/seal.csv').iloc[0].to_dict()
    forecast=[];policy=[]
    for i in IDS:
        with np.load(name(OUT,i))as f:r=dict(f)
        assert list(r['heads'])==list(HEADS)
        for d,y in enumerate(truth(i)):
            losses=[];v=r['risk'][d];scores=r['task'][d]
            for j,h in enumerate(HEADS):
                wrong=(scores[j]>0)!=y
                e=rates(y,scores[j]>0)
                q=r['quiet'][d,j]>0
                later=audit(y,scores[j]>0,direction(q))
                losses.append([1-wrong[0].astype(int),1-e.mean(),1-e.max()])
                b=brier(v[j],e).mean(-1)
                f=(v[j,:,y[0]]-int(wrong[0]))**2
                np.testing.assert_allclose(b,((v[j][:,y]-wrong[None])**2).mean(1),atol=1.e-14,rtol=0)
                for k,ref in ((1,'cross'),(2,'side')):
                    gains=compare(v[j,0],v[j,k],e)
                    forecast.append(dict(person=i,run=RUNS[d+1],head=h,reference=ref,
                         predicted=b[0],baseline=b[k],gain=b[k]-b[0],level=gains[0],direction=gains[1],
                         first=brier(v[j,0,y[0]],int(wrong[0])),first_gain=f[k]-f[0],
                         first_nominated=later['first_error'],first_uniform=later['first_random'],
                         first_excess=later['first_error']-later['first_random'],
                         nominated_error=later['error'],raw_error=later['random'],tie=float(direction(q)==0)))
            outcomes=np.asarray(losses)
            j=int(r['chosen'][d]);h=int(r['fixed'])
            assert j==int(v[:,0].max(1).argmin())
            for method,w in [('tangent',0.),('csp',1.),('foreign_fixed',float(h)),
                             ('uniform',.5),('selected',float(j))]:
                value=np.array([1.-w,w])@outcomes
                policy.append(dict(person=i,run=RUNS[d+1],method=method,use_second=w,
                                   first=value[0],ba=value[1],lower=value[2]))
    REPORT.mkdir(exist_ok=True)
    t=pd.DataFrame(forecast)
    t.to_csv(REPORT/'forecast.csv',index=False,float_format='%.17g')
    p=pd.DataFrame(policy)
    p.to_csv(REPORT/'choices.csv',index=False,float_format='%.17g')
    main=[];detail=[];summary=[]
    cols=['predicted','baseline','level','direction','first','first_gain','first_nominated',
          'first_uniform','first_excess','nominated_error','raw_error','tie']
    for ref in ['side','cross']:
        for h in HEADS+('both',):
            q=t[t.reference==ref]
            if h!='both':q=q[q['head']==h]
            obs=q.groupby('person').mean(numeric_only=True)
            assert len(obs)==29 and len(q)==(4 if h=='both'else 2)*len(obs)
            np.testing.assert_allclose(obs.level+obs.direction,obs.gain,atol=1.e-14,rtol=0)
            a=dict(head=h,reference=ref)
            detail.append(dict(**a,**obs[cols].mean().to_dict()))
            if (h=='both')==(ref=='cross'):main.append(dict(**a,**stats(obs.gain,703)))
    assert len(main)==3
    for k,b in p.groupby('method'):average(b,k,summary)
    tab(703,'primary',adjust(main));tab(703,'diagnostic',detail);tab(703,'selection',summary)
    print(pd.DataFrame(main).to_string(index=False));print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':{'freeze':freeze,'evaluate':evaluate}[sys.argv[1]]()
