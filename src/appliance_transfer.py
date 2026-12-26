"""S413. Fit a stack on disjoint appliances and keep every held trial."""
import sys,time,warnings,gc
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from first_order import BASE,LCD,tab
from held_appliance import pool,data,chunks,moments,project,maps,scores,TangentSpace,SVC,OUT as STORED
from transfer_panel import lag,check_views
from appliance_eeg import hit,bits,center,idx,interval,fit_logit
from noise_pretraining import newton,weights
from antisymmetric_lag import split
from nuisance_pairs import save

OUT=BASE/'s413out'
MODES=('real','clock','disjoint')


def train(X,G,mu,Y,tr):
    sel=chunks(tr,4)
    model=project(X,G,mu,Y,sel)
    C=maps(model,X)
    with warnings.catch_warnings(record=True)as warnings_seen:
        warnings.simplefilter('always')
        space=TangentSpace(metric='riemann')
        feat=space.fit_transform(C[sel])
    assert all('converge'in str(u.message)or 'iterations'in str(u.message)for u in warnings_seen)
    svm=SVC(kernel='linear',C=1.,cache_size=400).fit(feat,Y[sel])
    assert svm.fit_status_==0
    return model,space,svm,len(warnings_seen),np.linalg.norm(feat.mean(0))


def readouts(groups):
    OUT.mkdir(exist_ok=True)
    X,Y,people,fold,k=data('LCD','real')
    fr,p,y,b=pool('LCD')
    assert k==4 and np.array_equal(people,p)and np.array_equal(fold,b)
    g=np.array([f.g for f in fr])
    G,mu=moments(X)
    for tag in groups:
        path=OUT/(tag+'-svm.npz')
        if path.exists():continue
        bs=tag=='BS'
        tr=np.flatnonzero(g!=tag)
        assert len(tr)
        target=np.arange(len(pool('BS')[0]))if bs else np.flatnonzero(g==tag)
        if not bs:assert len(target)and not set(p[target])&set(p[tr])
        t=time.monotonic()
        warnings_seen=[];residuals=[]
        inner=np.full((len(p),4),np.nan)
        for i in range(5):
            q=tr[fold[tr]==i]
            src=tr[fold[tr]!=i]
            assert not set(p[q])&set(p[src])
            if bs:
                with np.load(STORED/('LCD-real-g'+str(i)+'.npz'))as a:
                    assert np.array_equal(q,a['held_indices'])
                    inner[q]=a['held']
            else:
                model,space,svm,z,r=train(X,G,mu,Y,src)
                warnings_seen.append(z);residuals.append(r)
                inner[q]=scores(model,space,svm,X[chunks(q,4)]).reshape(-1,4)
                del model,space,svm
                gc.collect()
        assert np.isfinite(inner[tr]).all()
        model,space,svm,z,r=train(X,G,mu,Y,tr)
        warnings_seen.append(z);residuals.append(r)
        result=dict(train=tr,test=target,inner=inner[tr],warnings=warnings_seen,residuals=residuals)
        for mode in MODES:
            signal=data('BS' if bs else 'LCD',mode,target)[0]
            result[mode]=scores(model,space,svm,signal).reshape(-1,6 if bs else 4)
            del signal
        if bs:
            with np.load(STORED/'LCD-real-full.npz')as a:assert np.allclose(result['real'],a['transfer'])
        save(path,**result)
        print('held',tag,len(tr),len(target),round(time.monotonic()-t,1),flush=True)
        del model,space,svm
        gc.collect()


def combine(tag):
    bs=tag=='BS'
    fr,p,y,fold=pool('LCD')
    target='BS' if bs else 'LCD'
    frames,persons,truth,_=pool(target)
    with np.load(OUT/(tag+'-svm.npz'))as a:sv=dict(a)
    tr=sv['train'];test=sv['test']
    F=lag('LCD','real')['empirical'][tr]
    z=center(sv['inner'])
    es=np.sqrt((z*z).mean())
    E=z[...,None]/es
    origin=check_views('LCD')[0]
    calibrate=fit_logit(E,y[tr])
    w,_=weights(4)
    pars={}
    for kind in ('empirical','synthetic','order'):
        if bs and kind=='order':continue
        v=dict(empirical=F,synthetic=(F@w)[...,None],order=origin[tr])[kind]
        s=np.sqrt((v*v).mean((0,1)))
        s=np.where(s>0,s,1.)
        solve=newton if kind=='empirical'else fit_logit
        u=solve(v/s,y[tr])/s
        a=solve(np.concatenate([E,v/s],2),y[tr])
        pars[kind]=u,a[0],a[1:]/s
    first=np.array([frames[j].digits[0]-1 for j in test])
    for mode in MODES:
        e=center(sv[mode])/es
        f=lag(target,mode)['empirical'][test]
        if bs:f=interp1d(np.linspace(-2,2,f.shape[-1]),f,axis=-1)(np.linspace(-2,2,257))
        r=dict(svm=sv[mode],calibrated=e*calibrate.item())
        for kind,(u,a,h)in pars.items():
            x=f if kind=='empirical'else (f@w)[...,None]if kind=='synthetic'else origin[test]
            r[kind]=x@u
            r['joint_'+kind]=e*a+x@h
            r['erase_'+kind]=e*a
            if kind!='order':
                coeff=h if kind=='empirical'else h.item()*w
                r['reverse_'+kind]=e*a+f@coeff[::-1]
                odd,even=split(coeff)
                r['erase_direction_'+kind]=e*a+f@even
        save(OUT/(tag+'-'+mode+'-readout.npz'),index=test,y=truth[test],first=first,**r)
        print(tag,mode,{key:round(hit(r[key],truth[test]).mean(),4)for key in ['svm','empirical','joint_empirical']},flush=True)


def summary():
    rows=[];diag=[]
    for tag in (*LCD,'BS'):
        name='BS' if tag=='BS'else 'LCD'
        fr,p,y,fold=pool(name)
        with np.load(OUT/(tag+'-svm.npz'))as d:
            diag.append(dict(test=tag,training=len(d['train']),testing=len(d['test']),
                warnings=d['warnings'].sum(),max_residual=max(d['residuals'])))
        for mode in MODES:
            with np.load(OUT/(tag+'-'+mode+'-readout.npz'))as a:z=dict(a)
            ix=z.pop('index')
            endpoints=dict(cue=z.pop('y'),first=z.pop('first'))
            assert np.array_equal(y[ix],endpoints['cue'])
            if tag!='BS':assert np.array_equal(endpoints['cue'],endpoints['first'])
            for endpoint,cue in endpoints.items():
                for model,r in z.items():
                    a=pd.DataFrame(dict(person=p[ix],accuracy=hit(r,cue),loss=bits(r,cue)))
                    a=a.groupby('person',as_index=False).mean()
                    rows.append(a.assign(endpoint=endpoint,model=model,test=tag,mode=mode))
    h=pd.concat(rows,ignore_index=True)
    h.to_csv(OUT/'people.csv',index=False)
    out=[];effects=[]
    for test in (*LCD,'LCD','BS'):
        sub=h[h.test.isin(LCD)if test=='LCD'else h.test==test]
        for (mode,endpoint),q in sub.groupby(['mode','endpoint']):
            for metric in ['accuracy','loss']:
                m=q.pivot(index=['test','person'],columns='model',values=metric)
                ii=idx(test,m.index.get_level_values('test'),seed=413)
                meta=dict(test=test,view=mode,endpoint=endpoint,metric=metric,people=len(m))
                for model in m:
                    if model=='svm' and metric=='loss':continue
                    out.append(dict(**meta,model=model,**interval(m[model].to_numpy(),ii)))
                for model in ['empirical','synthetic','order']:
                    if model not in m:continue
                    for ref in ['svm','erase_'+model,'reverse_'+model,'erase_direction_'+model,'calibrated']:
                        if ref not in m or (ref=='svm'and metric=='loss'):continue
                        u=m['joint_'+model]-m[ref]
                        effects.append(dict(**meta,model='joint_'+model,reference=ref,positive=(u>0).sum(),negative=(u<0).sum(),
                                       **interval(u.to_numpy(),ii)))
    tab(413,'check',diag);tab(413,'transfer',out);tab(413,'changes',effects)
    print(pd.DataFrame(effects).query("model=='joint_empirical' and reference=='svm' and metric=='accuracy' and endpoint=='cue'")[
        ['test','view','estimate','ci025','ci975']].round(4).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:
        readouts(sys.argv[1:])
        for g in sys.argv[1:]:combine(g)
