"""S461. Relative interval ranks in unseen protocols.

Use other people's timing only to define a reference. The source coefficients
are fixed across tests. No evaluation labels define or standardize ranks.
"""
from types import SimpleNamespace
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtri
from first_order import BASE,tab
from marker_inference import event_fit,physical_scores,adjust,folds_by_subject
from clock_transfer import site,OUT as POINT
from frozen_schedule import rotate,erp_cache,nested_erp
from terminal_observers import OUT as OBS
from appliance_eeg import idx,interval
from composition_scores import sign_test
from five_codes import votes,pool,data
from rotation_decomposition import save

OUT=BASE/'s461out'

def ranks(ref,arr,normal=True):
    """Midrank with a half-count boundary correction; handles duplicates."""
    u=np.asarray(ref).ravel()
    a=np.asarray(arr)
    if not len(u)or not np.isfinite(u).all()or not np.isfinite(a).all():raise ValueError('need complete reference times')
    order=np.sort(u)
    lo=np.searchsorted(order,a)
    hi=np.searchsorted(order,a,side='right')
    p=(lo+hi+1)/(2.*(len(u)+1))
    return ndtri(p)if normal else p

def timing(ref,D):
    if D.ndim!=2 or D.shape[1]!=12 or ref.ndim!=2 or ref.shape[1]!=12:raise ValueError('need twelve intervals')
    if (D<=0).any()or (ref<=0).any():raise ValueError('all intervals must be positive')
    x=np.zeros((len(D),12,2))
    x[:,:11,0]=ranks(ref[:,:11],D[:,:11])
    x[:,11,1]=ranks(ref[:,11],D[:,11])
    return x

def crossref(D,who,device=None):
    """Each participant is excluded from their own timing reference."""
    if device is None:device=np.zeros(len(who),int)
    z=np.full(D.shape+(2,),np.nan)
    for dev in np.unique(device):
        pool=device==dev
        for s in np.unique(who[pool]):
            tr=pool&(who!=s);te=pool&(who==s)
            z[te]=timing(D[tr],D[te])
    assert np.isfinite(z).all()
    return z

def fit(src):
    i=np.flatnonzero(src.sel)
    P=src.P[i];Y=src.Y[i];D=src.D[i];s=src.who[i]
    f=folds_by_subject(s)
    E=nested_erp(P,f,erp_cache(P,Y,f))
    X=np.empty(D.shape+(2,))
    for j in range(5):
        test=f==j
        for d in np.unique(src.m.phase.to_numpy()[i]):
            membership=src.m.phase.to_numpy()[i]==d
            te=test&membership;tr=~test&membership
            X[te]=timing(D[tr],D[te])
    Q=np.concatenate([E[:,:,None],X],axis=2)
    return dict(timing=event_fit(X,Y),joint=event_fit(Q,Y),
                interior=event_fit(X[:,:,:1],Y),hybrid11=event_fit(Q[:,:,:2],Y))

def apply(model,E,D,who,sources,pilot,extra=None,allow_group=False):
    u=crossref(D,who)
    v=timing(pilot,D)
    t=model['timing'];b=model['joint']
    R=rotate(sources)
    direct=u.sum(2)
    r=np.zeros_like(E)
    for i,j in enumerate(D):r[i,:11]=ranks(j[:11],j[:11])
    base=dict(uniform=np.zeros_like(E),eeg=E,unweighted=direct,timing=u@t,joint=b[0]*E+u@b[1:],
              interior=u[:,:,:1]@model['interior'],joint11=model['hybrid11'][0]*E+u[:,:,0]*model['hybrid11'][1],
              pilot=v@t,pilot_unweighted=v.sum(2),pilot_joint=b[0]*E+v@b[1:],
              shift=u[R]@t,shift_joint=b[0]*E+u[R]@b[1:],within=r,
              within_joint=model['hybrid11'][0]*E+r*model['hybrid11'][1])
    if extra is not None:
        pooled=extra
        base['pooled']=pooled@t
        base['pooled_joint']=b[0]*E+pooled@b[1:]
    if not allow_group:
        assert np.all(who[R]==who)
    return base

def summarize(comp,who,info,out,eff):
    scores=pd.DataFrame(comp).groupby(who).mean()
    ii=idx(info['test'],[0]*len(scores),seed=461)
    for name,v in scores.items():out.append(dict(**info,model=name,**interval(v.to_numpy(),ii)))
    for left,right,key in [('timing','uniform','timing'),('joint','eeg','gain'),
                           ('joint','tick_joint','vs_tick'),('unweighted','uniform','label_free'),
                           ('joint','shift_joint','shift'),('pilot','uniform','pilot'),
                           ('pilot_joint','eeg','pilot_gain'),('joint11','eeg','interior_gain'),
                           ('interior','uniform','interior')]:
        v=(scores[left]-scores[right]).to_numpy()
        pos,neg,p=sign_test(v)
        eff.append(dict(**info,contrast=key,pos=pos,neg=neg,p=p,**interval(v,ii)))

def run():
    sites={'BI2014a':site('bi2014'),'Cattan':site('vr')}
    models={name:fit(a)for name,a in sites.items()}
    pars=[]
    for name,d in models.items():
        save(OUT/(name+'_model.npz'),**d)
        for k,v in d.items():
            for j,x in enumerate(v):
                pars.append(dict(source=name,head=k,coef=j,value=x))
    out=[];eff=[];qc=[]
    for source,test,tag in [('BI2014a','Cattan','PC'),('BI2014a','Cattan','VR'),('Cattan','BI2014a','recorded')]:
        siteview=sites[test];a=siteview
        sel=a.sel&(a.m.phase==tag).to_numpy();I=np.flatnonzero(sel)
        who=a.who[I];D=a.D[I]
        with np.load(POINT/(source+'_'+tag+'.npz'))as z:
            np.testing.assert_array_equal(I,z['ix'])
            E=z['eeg'];tick=z['joint12'];td=z['density12']
        # Reference comes solely from physical markers. Pre-filter no
        # exposure by response. An independent clock-only check below
        # requires matched complete rosters for every primary observation.
        keep=(a.D[:,-1]>0)&a.m.canonical.to_numpy()
        exposure=(a.m.phase==tag).to_numpy()&keep&np.isin(a.who,np.unique(who))
        assert np.array_equal(exposure,sel),'status censoring affects timing-reference set'
        pilot=a.D[(a.who==1)&keep&(a.m.phase==tag).to_numpy()]
        pooled=None
        if test=='Cattan':
            allsite=a.sel
            full=crossref(a.D[allsite],a.who[allsite])
            pooled=full[sel[allsite]]
        S=apply(models[source],E,D,who,a.m.source.to_numpy()[I],pilot,pooled)
        S.update(tick_joint=tick,tick_only=td)
        with np.load(OBS/(('vr'if test=='Cattan'else 'bi2014')+'_'+tag+'_'+tag+'_primary.npz'))as old:
            S['ordinal']=old['ordinal']
            S['local_joint']=old['joint12']
        p=timing(pilot,D)
        shifted=timing(pilot.astype(np.int64)**2+7,D.astype(np.int64)**2+7)
        np.testing.assert_array_equal(p,shifted)
        qc.append(dict(train=source,test=tag,people=len(set(who)),exposures=len(D),pilot_groups=len(pilot),
                       min_reference=len(D)-np.unique(who,return_counts=True)[1].max(),
                       max_transformation_diff=np.abs(p-shifted).max()))
        y=a.Y[I]
        save(OUT/(source+'_'+tag+'.npz'),Y=y,people=who,I=I,**S)
        info=dict(train=source,test=tag,people=len(set(who)))
        c={key:physical_scores(val,y)['pair']for key,val in S.items()}
        summarize(c,who,dict(**info,m=1,groups=len(who)),out,eff)
        if test=='Cattan':
            Y,C,ans,valid=data(tag,np.unique(who))
            np.testing.assert_array_equal(Y,y)
            c={key:votes(pool(val,C,5))[valid][np.arange(valid.sum()),ans[valid]]for key,val in S.items()}
            summarize(c,who[::5][valid],dict(**info,m=5,groups=int(valid.sum())),out,eff)
    primary=[v for v in eff if v['m']==1 and v['contrast']in ('timing','gain','vs_tick','label_free')]
    assert len(primary)==12
    for v,x in zip(primary,adjust([r['p']for r in primary])):v['holm']=x
    for k,d in [('coefficients',pars),('scores',out),('effects',eff),('primary',primary),('design',qc)]:tab(461,k,d)
    print(pd.DataFrame(out).pivot(index=['test','m'],columns='model',values='estimate')[
        ['eeg','timing','unweighted','pilot','joint','pilot_joint','tick_joint','local_joint']].round(4).to_string())

if __name__=='__main__':run()
