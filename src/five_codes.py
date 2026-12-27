"""S455. Aggregate stable *file codes*, without claiming an unobserved physical map."""
import sys
from itertools import product
import numpy as np
import pandas as pd
from independent_clock import OUT as CHECK
from terminal_observers import OUT as OBS
from marker_inference import adjust
from appliance_eeg import idx,interval
from composition_scores import sign_test
from first_order import BASE,tab
from rotation_decomposition import save

OUT=BASE/'s455out'
MODELS=['chance','identity','physical','first','ordinal','ordinal_group','position','eeg','outgoing',
        'density11','density12','joint11','joint12','shift_joint','role_joint','swap_terminal']
MAIN=['timing11','timing12','gain11','gain12']

def votes(X):
    a=X.reshape(-1,2,6)
    top=np.isclose(a,a.max(2,keepdims=True),rtol=0,atol=1e-10)
    v=top/top.sum(2,keepdims=True)
    return (v[:,0,:,None]*v[:,1,None,:]).reshape(-1,36)

def pool(scores,ids,m):
    assert scores.shape==ids.shape and ids.shape[-1]==12 and len(ids)%5==0
    assert np.all(np.sort(ids,axis=1)==np.arange(12))
    s=np.take_along_axis(scores,np.argsort(ids,axis=1),axis=1)
    return s.reshape(-1,5,12)[:,:m].sum(1)

def remove(held,h,mode):
    """Reconstruct affine coefficients for parity only from three already held
    predictions, without outcomes. Centering across the six alternatives
    eliminates the average schedule term under all six cyclic shifts.
    """
    E=held['eeg'];J=held['joint'+mode];D=held['density'+mode]
    x=E.copy()
    err=[];c=[]
    for f in np.unique(h):
        v=h==f
        d=np.stack([E[v],D[v]],axis=-1).reshape(-1,2)
        coef=np.linalg.lstsq(d,J[v].ravel(),rcond=None)[0]
        err.append(np.max(np.abs((d@coef)-J[v].ravel())))
        c.append(coef[0])
        assert err[-1]<1e-8 and coef[0]>0
        q=D[v].reshape(-1,2,6)
        neutral=np.mean([np.roll(q,i,axis=2)for i in range(6)],axis=0)
        assert np.max(np.ptp(neutral,axis=-1))<1e-10
        x[v]=E[v]*coef[0]+neutral.reshape(-1,12)*coef[1]
    return x,max(err),min(c)

def data(dev,people):
    y=[];clean=[];label=[];eligible=[]
    for person in people:
        with np.load(CHECK/'eval'/(dev+'_%02d.npz'%person))as z:
            y.append(z['Y']);clean.append(z['C']);label.extend(z['choice'][:,0]);eligible.extend(z['stable'])
    return np.concatenate(y),np.concatenate(clean),np.array(label),np.array(eligible)

def summarize(source,dev,held,Y,C,label,elig,subset='primary',external=False):
    p=held['people'];h=held['fold']
    assert np.array_equal(held['Y'],Y)
    assert len(p)==5*len(elig)and np.all(np.ptp(p.reshape(-1,5),axis=1)==0)
    assert np.all(np.ptp(h.reshape(-1,5),axis=1)==0)
    who=p[::5][elig];ans=label[elig]
    M={k:held[k]for k in MODELS if k in held}
    q=[];out=[];changes=[]
    for method in ['11','12']:
        key='joint'+method
        if key not in M or external:continue
        M['neutral'+method],err,c=remove(M,h,method)
        q.append(dict(subset=subset,train=source,test=dev,model=key,
                  original=len(label),usable=len(who),max_residual=err,min_positive_coef=c))
    K=len(np.unique(who))
    B=idx(dev,[0]*K,seed=455)
    preds={}
    for n in range(1,6):
        model={k:votes(pool(a,C,n))[elig]for k,a in M.items()}
        if not external:
            for mode in ['11','12']:np.testing.assert_allclose(model['eeg'],model['neutral'+mode],atol=1e-10)
        v=pd.DataFrame({k:x[np.arange(len(ans)),ans]for k,x in model.items()})
        x=v.groupby(who).mean()
        meta=dict(subset=subset,train=source,test=dev,m=n,people=K,blocks=len(who))
        for name,a in x.items():
            out.append(dict(**meta,model=name,**interval(a.to_numpy(),B)))
            preds[name+'_'+str(n)]=model[name]
        for a,b,k in [('density11','chance','timing11'),('density12','chance','timing12'),
                ('joint11','eeg','gain11'),('joint12','eeg','gain12'),
                ('joint12','shift_joint','change12'),('joint12','joint11','end_gain'),
                ('density12','density11','end_time'),('physical','chance','physical'),
                ('ordinal_group','chance','ordinal_group')]:
            if (a not in x)or (b not in x):continue
            w=(x[a]-x[b]).to_numpy()
            pos,neg,p=sign_test(w)
            changes.append(dict(**meta,contrast=k,pos=pos,neg=neg,p=p,**interval(w,B)))
    dest=OUT if not external else BASE/'s456out'
    save(dest/(source+'_'+dev+'_'+subset+'_choices.npz'),target=ans,person=who,**preds)
    return out,changes,q

def run():
    scores=[];eff=[];qc=[]
    for subset in ['primary','all']:
        for src,dev in product(('PC','VR'),repeat=2):
            with np.load(OBS/('vr_'+src+'_'+dev+'_'+subset+'.npz'))as a:held=dict(a)
            people=np.unique(held['people'])
            assert np.array_equal(held['people'],np.repeat(people,60))
            s,e,q=summarize(src,dev,held,*data(dev,people),subset)
            scores.extend(s);eff.extend(e);qc.extend(q)
    P=[r for r in eff if r['subset']=='primary'and r['m']==5 and r['contrast']in MAIN]
    assert len(P)==16
    for row,v in zip(P,adjust([r['p']for r in P])):row['holm']=v
    for k,a in [('accuracy',scores),('effects',eff),('primary',P),('parity',qc)]:tab(455,k,a)
    print(pd.DataFrame(scores).query("subset=='primary'and m==5").pivot(index=['train','test'],
           columns='model',values='estimate')[['physical','ordinal_group','density11','density12','eeg','joint11','joint12','shift_joint']].round(4).to_string())

if __name__=='__main__':run()
