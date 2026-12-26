"""S397. No chronological input at candidate readout: cross-fitted flash means and signed lag.
Compare full model, zero lag, and refit flash only. Native commands are always the evaluation unit.
"""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab
from appliance_eeg import collect,bins,flat,crossflash,route,hit,bits,idx,interval,center
from appliance_eeg import fit_logit,OUT as REF
from lag_designs import arrays
from noise_pretraining import weights,features,newton
from antisymmetric_lag import split

OUT=BASE/'s397out'


def standardized(a):
    q=a-a.mean(1,keepdims=True)
    z=np.sqrt(np.mean(q**2,axis=(0,1)))
    z=np.where(z>0,z,1.)
    return q/z,z


def projections(X):
    w,_=weights(4)
    o,e=split(w)
    return dict(frozen=(X@w)[...,None],odd=(X@o)[...,None],even=(X@e)[...,None],empirical=X)


def book(rows,field,meta,person,truth):
    for column,a in field.items():
        h=hit(a,truth)
        v=bits(a,truth)
        rows.append(dict(**meta,person=person,readout=column,n=len(h),accuracy=h.mean(),
                     loss=v.mean(),worst=v.max(),count=h.sum(),ties=int(np.sum(np.isclose(
                     a,a.max(1,keepdims=True),rtol=0,atol=1e-10).sum(1)>1))))


def run(g):
    z=arrays(g)
    raw=collect(g,['key','person','phase','frame','cue','digits','flash'])
    x=flat(bins(raw.flash,'post'))
    del raw.flash
    ix={(a,int(b),c):i for i,(a,b,c)in enumerate(zip(z['key'],z['num'],z['view']))}
    assert len(ix)==len(z['key'])
    real=np.array([ix[a,int(b),'real']for a,b in zip(raw.key,raw.frame)])
    assert np.array_equal(z['person'][real],raw.person) and np.array_equal(z['cue'][real],raw.cue)
    trainX=projections(z['X'][real])
    rows=[];pred={};coef=[]
    for person in np.unique(raw.person[raw.phase=='Q']):
        sel=raw.person==person
        tr=sel&(raw.phase!='Q')
        q=sel&(raw.phase=='Q')
        own=tr.any()
        if not own:tr=raw.phase!='Q'
        y,yq=raw.cue[tr],raw.cue[q]
        d=raw.digits[tr];t=raw.digits[q]
        rng=np.random.default_rng(37800+100*LCD.index(g)+int(person))
        fold=rng.permutation(len(y))%5 if own else np.unique(raw.person[tr],return_inverse=True)[1]%5
        m,u=crossflash(x[tr],d==y[:,None],x[q],fold)
        a,_=route(m,d,4);b,_=route(u,t,4)
        ee,es=standardized(a.mean(1)[...,None])
        test=center(b.mean(1))[...,None]/es
        v=fit_logit(ee,y)
        with np.load(REF/g/('%02d.npz'%person))as ctrl:
            assert np.array_equal(ctrl['answer'],yq)and np.array_equal(ctrl['key'],raw.key[q])
            assert np.allclose(test@v,ctrl['eeg_10'],atol=1e-8)
        state={'real':(test,projections(z['X'][real[q]]))}
        for kind in ('circular','independent','contiguous'):
            look=np.array([ix[key,int(num),kind]for key,num in zip(raw.key[q],raw.frame[q])])
            assert np.array_equal(z['cue'][look],yq) and (z['donor'][look]!=raw.key[q]).all()
            state[kind]=(center(z['wave'][look])[...,None]/es,projections(z['X'][look]))
        # Destruction of cross-candidate phase with the original anonymous EEG scalar fixed.
        # This is a readout intervention; shifted means no longer represent the original event traces.
        alt=[]
        for key in raw.key[q]:
            with np.load(BASE/'s383features'/g/(str(key)+'.npz'))as obj:S=obj['sums'].astype(float)
            alt.append(features(np.stack([np.roll(t,rng.integers(len(t)),axis=0)for t in S]))[0])
        state['phase_removed']=(test,projections(np.stack(alt)))
        pred[str(person)+'_truth']=yq
        for kind,X in trainX.items():
            a,s=standardized(X[tr])
            design=np.concatenate([ee,a],2)
            if kind=='empirical':
                w=newton(design,y)
                h=newton(a,y)
            else:
                w=fit_logit(design,y)
                h=fit_logit(a,y)
            pred[str(person)+'_'+kind+'_w']=w
            pred[str(person)+'_'+kind+'_s']=s
            pred[str(person)+'_'+kind+'_h']=h
            coef.append(dict(g=g,person=person,own=int(own),kind=kind,train=len(y),eeg_coef=float(w[0]),
                  s_norm=np.linalg.norm(w[1:]),signed=float(w[1]) if len(w)==2 else np.nan,
                  single=float(h[0]) if len(h)==1 else np.nan))
            for view,(eeg,A) in state.items():
                meta=dict(g=g,kind=kind,view=view,own=int(own))
                F=A[kind]/s
                L=F@w[1:]
                T=eeg[...,0]*w[0]
                outputs=dict(eeg=eeg@v,lag=F@h,joint=L+T,zero_lag=T,zero_eeg=L)
                book(rows,outputs,meta,person,yq)
                for name,score in outputs.items():pred['_'.join([str(person),kind,view,name])]=score
    OUT.mkdir(exist_ok=True)
    if (OUT/(g+'.npz')).exists():
        with np.load(OUT/(g+'.npz'))as prev:
            for name in prev:np.testing.assert_allclose(prev[name],pred[name],atol=1.e-8)
    np.savez_compressed(OUT/(g+'.npz'),**pred)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/(g+'.csv'),index=False)
    pd.DataFrame(coef).to_csv(OUT/(g+'_coeff.csv'),index=False)
    print(g,df.groupby(['view','kind','readout']).accuracy.mean().unstack().round(4).to_string(),flush=True)


def summary():
    d=pd.concat([pd.read_csv(OUT/(g+'.csv'))for g in LCD],ignore_index=True)
    s=[];b=[];diag=[]
    for name,t in [(k,d[d.g==k])for k in LCD]+[('LCD',d),('own',d[d.own==1])]:
        for (kind,view),v in t.groupby(['kind','view']):
            meta=dict(g=name,kind=kind,view=view)
            for stat in ['accuracy','loss']:
                r=v.pivot(index=['g','person'],columns='readout',values=stat)
                assert r.notna().all().all()
                j=idx(name,r.index.get_level_values('g'),seed=397)
                for model in r:
                    a=r[model]
                    s.append(dict(**meta,stat=stat,model=model,people=len(a),blocks=v[v.readout==model].n.sum(),
                       median=a.median(),**interval(a.to_numpy(),j)))
                for ref in ['eeg','zero_lag','lag']:
                    x=(r.joint-r[ref]).to_numpy()
                    b.append(dict(**meta,stat=stat,contrast='joint_minus_'+ref,
                           positive=int((x>1e-10).sum()),negative=int((x< -1e-10).sum()),
                           **interval(x,j)))
        for (kind,readout),a in t.groupby(['kind','readout']):
            w=a.pivot(index=['g','person'],columns='view',values='accuracy')
            j=idx(name,w.index.get_level_values('g'),seed=397)
            for x,y in [('circular','independent'),('contiguous','independent'),('real','phase_removed')]:
                diag.append(dict(g=name,kind=kind,readout=readout,contrast=x+'_minus_'+y,
                       **interval((w[x]-w[y]).to_numpy(),j)))
    tab(397,'scores',s);tab(397,'paired',b);tab(397,'controls',diag)
    print(pd.DataFrame(s).query("g=='LCD' and stat=='accuracy'").pivot(index=['view','kind'],columns='model',
                                  values='estimate').round(4).to_string())


if __name__=='__main__':
    for param in sys.argv[1:]:
        if param=='summary':summary()
        else:run(param)
