"""S419. Refit the consumer under an evaluator-side covariance transport."""
from itertools import combinations
from pathlib import Path
import warnings,sys,time,gc
import numpy as np
import pandas as pd
from held_appliance import (pool,chunks,moments,project,maps,TangentSpace,SVC)
from first_order import LCD,BASE,tab
from bag_boundary import preprocess
from noise_pretraining import features,newton
from transfer_panel import OUT as REF
from appliance_eeg import center,idx,interval,hit,fit_logit,bits
from nuisance_pairs import save,OUT as UNCHANGED

OUT=BASE/'s419out'


def refit(name):
    OUT.mkdir(exist_ok=True)
    frames,p,y,fold=pool(name)
    k=frames[0].k
    with np.load(BASE/'s409derived'/(name+'_real.npz'))as z:
        v=z['valid'].astype(bool)
        F=z['X'][v]
    test_ids=np.flatnonzero(v)
    X=np.empty((len(test_ids),k,31,400))
    err=0
    for i,j in enumerate(test_ids):
        f=frames[j]
        with np.load(BASE/'s409features'/f.g/(f.stream+'.npz'))as a:x=preprocess(a['transformed'])
        x=x/np.sqrt((x*x).mean())
        X[i]=x.transpose(0,2,1)
        err=max(err,abs(features(x)[0]-F[i]).max())
    assert err<1e-3,err
    X=X.reshape(-1,31,400)
    labels=y[v]
    Y=np.eye(k,dtype='i')[labels].ravel()
    G,mu=moments(X)
    A=np.full((5,len(labels),k),np.nan)
    start=time.monotonic()
    for n in (1,2):
        for groups in combinations(range(5),n):
            spec=''.join(map(str,groups))
            path=OUT/(name+'-fold-'+spec+'.npz')
            held=np.isin(fold[v],groups)
            train=np.flatnonzero(~held)
            test=np.flatnonzero(held)
            assert not set(p[v][train])&set(p[v][test])
            it=chunks(train,k);iq=chunks(test,k)
            if not path.exists():
                model=project(X,G,mu,Y,it)
                C=maps(model,X)
                with warnings.catch_warnings(record=True)as warn:
                    warnings.simplefilter('always')
                    space=TangentSpace(metric='riemann')
                    feat=space.fit_transform(C[it])
                assert all(('iterations'in str(x.message)or 'converge'in str(x.message))for x in warn)
                svm=SVC(kernel='linear',C=1.,cache_size=400).fit(feat,Y[it])
                assert svm.fit_status_==0
                S=svm.decision_function(space.transform(C[iq])).reshape(-1,k)
                save(path,held=test_ids[test],train=test_ids[train],S=S,warnings=len(warn),residual=np.linalg.norm(feat.mean(0)))
                print('transport refit',name,spec,round(time.monotonic()-start,1),flush=True)
                del C,model,feat,space,svm
                gc.collect()
            with np.load(path)as z:
                assert np.array_equal(z['held'],test_ids[test])and np.array_equal(z['train'],test_ids[train])
                S=z['S']
            for i in groups:
                # Inner scores for all other folded training examples, outer scores for fold i.
                d=(fold[v][test]==i)if n==1 else(fold[v][test]!=i)
                assert np.isnan(A[i,test[d]]).all()
                A[i,test[d]]=S[d]
    assert np.isfinite(A).all()
    prediction={}
    for i in range(5):
        tr=fold[v]!=i
        q=~tr
        mat=center(A[i])
        z=mat/np.sqrt((mat[tr]**2).mean())
        scale=np.sqrt(np.mean(F[tr]**2,axis=(0,1)))
        r=np.concatenate([z[...,None],F/scale],axis=-1)
        a=newton(r[tr],labels[tr])
        b=newton(r[tr,:,1:],labels[tr])
        v0=fit_logit(r[tr,:,:1],labels[tr])
        values=dict(svm=A[i,q],lag=r[q,:,1:]@b,joint=r[q]@a,zero_lag=z[q]*a[0],calibrated=z[q]*v0[0])
        for key,value in values.items():
            if key not in prediction:prediction[key]=np.full((len(labels),k),np.nan)
            prediction[key][q]=value
    assert all(np.isfinite(v).all() for v in prediction.values())
    save(OUT/(name+'-trained.npz'),indices=test_ids,feature_error=err,**prediction)
    print(name,{k:round(hit(r,labels).mean(),5)for k,r in prediction.items()},flush=True)


def probe(name):
    OUT.mkdir(exist_ok=True)
    fr,p,y,fold=pool(name)
    H={}
    with np.load(BASE/'s409derived'/(name+'_real.npz'))as a:v=a['valid'].astype(bool)
    ix=np.flatnonzero(v)
    for j in ix:
        f=fr[j]
        with np.load(BASE/'s409out'/f.g/(f.stream+'.npz'))as a:
            for view in ('real','clock','colored'):
                for state in ('before','after'):
                    key=view+'_'+state
                    H.setdefault(key,[]).append(a[key+'__X'])
    L={}
    for k,x in H.items():
        F=np.stack(x)
        for label in ['first','last']:
            pos=0 if label=='first'else -1
            truth=np.array([fr[j].digits[pos]-1 for j in ix])
            h=np.full(F.shape[:2],np.nan)
            for i in range(5):
                train=fold[ix]!=i
                d=F[train]
                assert not set(p[ix][train])&set(p[ix][~train])
                scale=np.sqrt(np.mean(d*d,axis=(0,1)))
                w=newton(d/scale,truth[train])/scale
                h[~train]=F[~train]@w
            assert np.isfinite(h).all()
            L[k+'_'+label]=h
        print('time',name,k,round(hit(L[k+'_first'],np.array([fr[j].digits[0]-1 for j in ix])).mean(),4),flush=True)
    save(OUT/(name+'-probes.npz'),indices=ix,**L)


def rows(name):
    fr,p,y,fold=pool(name)
    with np.load(OUT/(name+'-trained.npz'))as a:
        trained=dict(a)
    original=trained.pop('indices')
    err=trained.pop('feature_error')
    print(name,'input parity',float(err),flush=True)
    labels=dict(first=np.array([fr[j].digits[0]-1 for j in original]),last=np.array([fr[j].digits[-1]-1 for j in original]),cue=y[original])
    m={}
    with np.load(REF/('group-'+name+'-real-real.npz'))as old:
        reference={k:old[v][original]for k,v in [('svm','svm'),('calibrated','calibrated'),('lag','empirical'),('joint','joint_empirical')]}
    frozen={}
    for i in range(5):
        with np.load(UNCHANGED/(name+'-transport-'+str(i)+'.npz'))as a:
            q=np.flatnonzero(fold[original]==i)
            assert np.array_equal(a['test'],original[q])
            for key in ('svm','lag','joint'):
                if key not in frozen:frozen[key]=np.full_like(reference[key],np.nan)
                frozen[key][q]=a[key+'_0.0'][:,0]
    assert all(np.isfinite(r).all()for r in frozen.values())
    for key,d in [('native',reference),('frozen',frozen),('refit',trained)]:
        for tag,L in d.items():m['real',key,tag]=L
    with np.load(OUT/(name+'-probes.npz'))as a:
        assert np.array_equal(original,a['indices'])
        for key in a:
            if key=='indices':continue
            view,condition,target=key.split('_')
            m[view,condition,'learn_'+target]=a[key]
    result=[]
    for (view,condition,method),s in m.items():
        for end,truth in labels.items():
            if view!='real' and end=='cue':continue
            d=pd.DataFrame(dict(g=[fr[j].g for j in original],person=p[original],id=original,view=view,model=method,
                scheme=condition,endpoint=end,accuracy=hit(s,truth),loss=bits(s,truth)if method!='svm'else np.nan))
            result.append(d)
    return pd.concat(result,ignore_index=True)


def summary(names):
    d=pd.concat([rows(name)for name in names],ignore_index=True)
    d.to_csv(OUT/'outcomes.csv',index=False)
    acc=[];eff=[]
    for g in (list(LCD)+['LCD'] if 'LCD'in names else [])+(['BS']if 'BS'in names else []):
        h=d[d.g.isin(LCD)if g=='LCD'else d.g==g]
        for (view,end),z in h.groupby(['view','endpoint']):
            for stat in ('accuracy','loss'):
                q=z.pivot_table(index=['g','person'],columns=['scheme','model'],values=stat)
                if q.empty:continue
                meta=dict(g=g,view=view,endpoint=end,stat=stat,people=len(q),blocks=z.id.nunique())
                I=idx(g,q.index.get_level_values('g'),seed=419)
                for scheme,model in q.columns:
                    a=q[scheme,model]
                    acc.append(dict(**meta,scheme=scheme,model=model,**interval(a.to_numpy(),I)))
                    comparisons=dict(after=[('before',model)],refit=[('native',model),('frozen',model)],
                        frozen=[('native',model)]).get(scheme,[])
                    if model=='joint':comparisons.append((scheme,'svm'if stat=='accuracy'else 'calibrated'))
                    for key in comparisons:
                        if key not in q:continue
                        diff=a-q[key]
                        eff.append(dict(**meta,scheme=scheme,model=model,comparator=key[0],reference=key[1],**interval(diff.to_numpy(),I)))
    tab(419,'accuracy',acc);tab(419,'effects',eff)
    print(pd.DataFrame(acc).query("g in ['LCD','BS'] and view=='real' and stat=='accuracy' and endpoint=='cue'").pivot(
                 index=['g','scheme'],columns='model',values='estimate').round(4).to_string(),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:refit(g);probe(g)
