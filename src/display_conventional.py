"""S463. Same candidate voting and subject folds for ordinary and overlap-aware decoders.
Array columns are stripped before epochs are scored. Work in 512 Hz sample units.
The primary outcome is a stored pair of group IDs, not physical symbol identity.
"""
from types import SimpleNamespace
from pathlib import Path
import warnings,sys,gc
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.svm import SVC
from first_order import BASE,tab
from marker_inference import adjust
from additional_marker_sources import HOME as RAW,filenames
from independent_clock import isolate
from relative_times import OFFSETS,relations
from bag_boundary import preprocess
from command_traces import node
from common_commands import train
from frozen_schedule import erp_cache,nested_erp
from five_codes import votes
from appliance_eeg import interval,idx
from composition_scores import sign_test
from rotation_decomposition import save
from rest_controls import DEST as REST

DEST=BASE/'s463out'
DEVS=('PC','VR')
MODES=('real','clock','disjoint','fixation','mismatched')

def donors():
    # Determine eligibility without examining any scores.
    paths=sorted(REST.glob('[0-9][0-9]/checks.csv'))
    if len(paths)!=11:raise ValueError('incomplete donor inventory')
    d=pd.concat([pd.read_csv(s) for s in paths],ignore_index=True)
    q=d[d.condition=='fixing_before']
    assert q.person.nunique()==len(q)==43
    ok=set(q.person[q.usable==1].tolist())-{1}
    reserve=iter(sorted(ok-set(range(2,22))))
    dest={v:v if v in ok else next(reserve)for v in range(2,22)}
    assert len(set(dest.values()))==20
    return dest

def records(dev):
    for j,name in enumerate(filenames('vr')):
        p=int(name.split('_')[1])
        if not name.endswith('_'+dev+'.mat')or p==1:continue
        x=loadmat(RAW/'vr'/('%02d'%(j//6+1))/name)['data']
        if x.shape[1]!=22:x=x.T
        dt,seconds,t,stop,y,c,pair=isolate(x)
        assert np.all(pair==pair[:,:1])
        assert np.all(np.diff(t.ravel())[11::12]>len(OFFSETS)), 'cross-repetition overlap'
        a=x[:,1:17]
        assert np.isfinite(a).all()
        yield p,a,t.reshape(12,60),c.reshape(12,60),pair[:,0]

def common(dev):
    n=240
    ident=np.repeat(np.arange(2,22),12)
    fold=(ident-2)%5
    code=np.empty((n,60),int)
    choice=np.empty(n,int)
    for j,(p,x,t,b,u)in enumerate(records(dev)):
        assert j==p-2
        choice[j*12:(j+1)*12]=u
        code[j*12:(j+1)*12]=b
    assert j==19
    mask=(np.arange(12)[None,:]==choice[:,None]//6)|(np.arange(12)[None,:]==6+choice[:,None]%6)
    assert np.all(mask.sum(1)==2)
    with np.load(BASE/'s462out'/(dev+'.npz'))as a:
        np.testing.assert_array_equal(a['y'],choice)
        np.testing.assert_array_equal(a['fold'],fold)
    return SimpleNamespace(dev=dev,people=ident,fold=fold,y=choice,code=code,label=mask,k=36)

def event_erp(x):
    """Match the existing 50 ms bins with an epoch-local 200 ms baseline."""
    q=np.rint(np.arange(-4,13)*512/20).astype(int)-OFFSETS[0]
    if x.shape[1]!=q[-1]or q[0]!=0:raise ValueError('epoch width')
    c=np.stack([x[:,i:j].mean(1)for i,j in zip(q[:-1],q[1:])],axis=1)
    z=c[:,4:]-c[:,:4].mean(1,keepdims=True)
    z-=z.mean(2,keepdims=True)
    d=np.sqrt(np.mean(z*z,axis=(1,2),keepdims=True))
    return np.divide(z,d,out=np.zeros_like(z),where=d>0).reshape(len(x),-1).astype(np.float32)

def bag(x,c):
    if len(x)!=60 or not np.all(np.bincount(c,minlength=12)==5):raise ValueError('unbalanced code roster')
    # Code IDs are used as routing keys, never as amplitude features.
    means=np.stack([x[c==j].mean(0)for j in range(12)])
    a=preprocess(means)
    d=np.sqrt(np.mean(a*a))
    if not np.isfinite(d)or d<=0:raise ValueError('unusable signal')
    return (a/d).transpose(0,2,1)

def cut(x,t,mode,rng,back=None):
    if mode=='real':
        if t.min()+OFFSETS[0]<0 or t.max()+OFFSETS[-1]>=len(x):raise ValueError('raw bounds')
        return x[t[:,None]+OFFSETS]
    u=t-t[0]
    J=u[:,None]+np.arange(len(OFFSETS))
    if mode=='clock':
        z=rng.normal(size=(J[-1,-1]+1,x.shape[1]))
        return z[J]
    if mode=='disjoint':
        return rng.normal(size=J.shape+(x.shape[1],))
    if mode in ('fixation','mismatched'):
        if len(back)<J.max()+1:raise ValueError('background too short')
        b=rng.integers(0,len(back),size=1 if mode=='fixation'else len(u))
        return back[(J+b[:,None])%len(back)].astype(float)
    raise ValueError(mode)

def examples(a,modes):
    d=donors()if 'fixation'in modes else {}
    n=len(a.y)
    out={m:np.empty((n,12,8 if d else 16,len(OFFSETS)))for m in modes}
    M={}
    for m in modes:
        if m in ('fixation','mismatched'):continue
        M[m]=SimpleNamespace(**vars(a))
        s=M[m]
        s.C=np.zeros((n,3,60,2),int)
        s.X=np.empty((n,60,192),np.float32)
        s.Y=np.empty((n,60),bool)
        s.membership=np.empty((n,60,36),bool)
    for j,(p,x,t,c,ans)in enumerate(records(a.dev)):
        back=None
        if d:
            paths=list(REST.glob('??/%02d.npz'%d[p]))
            assert len(paths)==1
            with np.load(paths[0])as q:back=q['fixing_before']
            assert back.shape==(60*512,8)and np.isfinite(back).all()
        for b in range(12):
            i=j*12+b
            assert a.people[i]==p and a.y[i]==ans[b]
            seed=[463,DEVS.index(a.dev),p,b]
            order=np.random.default_rng(seed+[8]).permutation(60)
            code=c[b,order]
            for m in modes:
                seed_m=3 if m in ('fixation','mismatched')else MODES.index(m)
                x0=cut(x,t[b],m,np.random.default_rng(seed+[seed_m]),back)[order]
                out[m][i]=bag(x0,code)
                if m not in M:continue
                s=M[m]
                s.X[i]=event_erp(x0)
                s.Y[i]=a.label[i,code]
                s.membership[i]=((code[:,None]==np.arange(36)//6)|(code[:,None]==6+np.arange(36)%6))
                if m!='real':
                    # Both branches read the same single tensor. No indices or
                    # timestamps can reach relations, including repeat positions.
                    g=node(relations(x0))
                    s.C[i,0]=g
                    s.C[i,1]=g
                    s.C[i,2,:,0]=1
                    if m=='disjoint':assert np.array_equal(g,s.C[i,2])
    for s in M.values():
        assert np.all(s.membership.sum(1)==10)
        assert np.array_equal(s.Y,s.membership[np.arange(n),:,a.y])
    return out,M,d

def fit_covariance(x,y,tr,te,extra=None):
    from held_appliance import xd,shrink,TangentSpace
    trial=x.reshape(-1,*x.shape[2:])
    oracle=xd().fit(trial[tr],y[tr])
    def fast(v):
        B=oracle.Xd_.filters_;Y=oracle.P_
        C=[]
        for j in range(0,len(v),100):
            z=B@v[j:j+100]
            u=np.concatenate([np.broadcast_to(Y,z.shape),z],axis=1)
            u-=u.mean(2,keepdims=True)
            t=u.shape[-1]
            C.append(shrink((u@u.transpose(0,2,1))/t,t))
        return np.concatenate(C)
    U=fast(trial)
    ref=oracle.transform(trial[te])
    delta=abs(ref-U[te]).max()
    np.testing.assert_allclose(ref,U[te],atol=1.e-8,rtol=1.e-8)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        ts=TangentSpace(metric='riemann')
        z=ts.fit_transform(U[tr])
    info=[str(r.message)for r in w]
    if not all('converge'in v or 'iterations'in v for v in info):raise RuntimeError(info)
    model=SVC(C=1.,kernel='linear',cache_size=400).fit(z,y[tr])
    assert not model.fit_status_
    def logit(C):return model.decision_function(ts.transform(C)).reshape(-1,12)
    result=logit(U[te])
    err=abs(result-logit(ref)).max()
    assert err<1e-6,err
    others={}
    if extra:
        for name,v in extra.items():others[name]=logit(fast(v.reshape(-1,*v.shape[2:])[te]))
    return result,others,dict(max_cov_diff=delta,max_score_diff=err,warnings=len(w))

def ordinary(a,X,d):
    S={};qc=[]
    y=a.label.ravel().astype(int)
    for k in range(5):
        ix=a.fold==k
        tr=np.flatnonzero(np.repeat(~ix,12));te=np.flatnonzero(np.repeat(ix,12))
        train=set(a.people[~ix]);test=set(a.people[ix])
        assert len(train)==16 and len(test)==4 and train.isdisjoint(test)
        if d:assert set(d[i]for i in train).isdisjoint(d[i]for i in test)
        for mode,x in X.items():
            extra={s:X[s]for s in ('clock','disjoint')}if mode=='real'else None
            z,u,check=fit_covariance(x,y,tr,te,extra)
            qc.append(dict(device=a.dev,arm=mode,fold=k,subjects=len(test),n=ix.sum(),
                            donors=len(test) if d else 0,**check))
            for lab,v in [(mode,z)]+[('real_to_'+l,b)for l,b in u.items()]:
                S.setdefault(lab,np.full((len(ix),12),np.nan))[ix]=v
        print(a.dev,'xDAWN',list(X),k,flush=True)
    return {'xd_'+name:votes(q)for name,q in S.items()},qc,S

def predict(x):
    ok=np.isclose(x,x.max(1,keepdims=True),rtol=0,atol=1e-10)
    return ok/ok.sum(1,keepdims=True)

def waveform(a,M):
    scores={}
    for m,s in M.items():
        cache=erp_cache(s.X,s.Y,s.fold)
        parts={}
        for k in range(5):
            if m=='real':
                q=np.flatnonzero(s.fold==k)
                z=nested_erp(s.X,s.fold,cache,k)[q]
                pred=dict(eeg=np.einsum('nek,ne->nk',s.membership[q],z))
            else:
                q,pred,w,scale=train(s,cache,k)
            for key in (['eeg']if m=='real'else ['eeg','schedule_real','joint_real','neutral']):
                parts.setdefault(key,np.zeros((len(s.y),36)))[q]=predict(pred[key])
        for key,v in parts.items():
            name=dict(eeg='oas',schedule_real='graph',joint_real='both',neutral='neutral')[key]
            scores[name+'_'+m]=v
        if m=='real':
            with np.load(BASE/'s462out'/(a.dev+'.npz'))as ref:
                np.testing.assert_array_equal(predict(ref['eeg']),parts['eeg'])
        print(a.dev,m,'event controls done',flush=True)
    return scores

def run(device,which):
    a=common(device)
    modes=MODES[:3]if which=='task'else MODES[3:]
    X,M,d=examples(a,modes)
    S,ch,V=ordinary(a,X,d)
    S.update(waveform(a,M))
    assert all(np.allclose(q.sum(1),1)and np.isfinite(q).all()for q in S.values())
    fname=device+'_'+which
    save(DEST/(fname+'.npz'),**S,y=a.y,person=a.people,fold=a.fold)
    save(DEST/(fname+'_evidence.npz'),**V)
    if d:save(DEST/(fname+'_coupling.npz'),receiver=np.array(list(d)),donor=np.array(list(d.values())))
    pd.DataFrame(ch).to_csv(DEST/(fname+'_checks.csv'),index=False)
    print(device,which,{key:round(q[np.arange(len(q)),a.y].mean(),5)for key,q in S.items()},flush=True)

def scores(dev):
    P={'uniform':np.ones((240,36))/36}
    for which in ('task','rest'):
        with np.load(DEST/(dev+'_'+which+'.npz'))as z:
            if which=='task':who=z['person'];y=z['y'];h=z['fold']
            else:
                np.testing.assert_array_equal(who,z['person'])
                np.testing.assert_array_equal(y,z['y'])
                np.testing.assert_array_equal(h,z['fold'])
            P.update({k:v for k,v in z.items()if k not in ['y','fold','person']})
    return P,who,y,h

def report():
    q=[];out=[];ef=[];perclass=[]
    for dev in DEVS:
        P,who,y,h=scores(dev)
        for which in ('task','rest'):
            q.append(pd.read_csv(DEST/(dev+'_'+which+'_checks.csv')))
        z=pd.DataFrame({name:p[np.arange(len(y)),y]for name,p in P.items()})
        b=z.groupby(who).mean()
        ii=idx(dev,[0]*len(b),seed=463)
        meta=dict(device=dev,n=len(who),people=len(b))
        for name,v in b.items():
            cl=z[name].groupby(y).agg(['mean','size'])
            out.append(dict(**meta,model=name,hits=z[name].sum(),ties=(P[name].max(1)<1).sum(),
                macro_class=cl['mean'].mean(),**interval(v.to_numpy(),ii)))
            for c,r in cl.iterrows():
                perclass.append(dict(device=dev,model=name,code=int(c),count=int(r['size']),accuracy=r['mean']))
        for l,r in [('xd_clock','uniform'),('xd_clock','xd_disjoint'),('xd_fixation','xd_mismatched'),
                    ('xd_real','uniform'),('oas_clock','oas_disjoint'),('graph_clock','graph_disjoint'),
                    ('both_clock','both_disjoint'),('xd_real_to_clock','xd_real_to_disjoint'),
                    ('both_clock','oas_clock'),('xd_fixation','uniform')]:
            v=(b[l]-b[r]).to_numpy();pos,neg,p=sign_test(v)
            ef.append(dict(**meta,left=l,right=r,pos=pos,neg=neg,sign_p=p,**interval(v,ii)))
    pr=[r for r in ef if r['left']=='xd_clock'or r['right']=='xd_mismatched']
    assert len(pr)==6
    for r,p in zip(pr,adjust([r['sign_p']for r in pr])):r['holm']=p
    for key,d in [('accuracy',out),('contrasts',ef),('primary',pr),('by_class',perclass),('implementation',pd.concat(q))]:
        tab(463,key,d)
    print(pd.DataFrame(out).pivot(index='model',columns='device',values='estimate').round(5).to_string())

if __name__=='__main__':
    for spec in sys.argv[1:]:
        if spec=='report':report()
        else:
            assert spec in ('task','rest')
            for dev in DEVS:run(dev,spec);gc.collect()
