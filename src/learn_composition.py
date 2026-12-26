"""S428. Estimate sensitivity of learned shortcuts to an evaluation mixture."""
import sys
from itertools import chain
import numpy as np
import pandas as pd
from scipy.special import softmax,logsumexp
from scipy.linalg import solve
from first_order import BASE,tab
from unordered_choices import HOME,OUT
from appliance_eeg import hit,idx,interval,bits
from composition_scores import sign_test
from rotation_decomposition import save

FEATURES=dict(erp=np.arange(96),interactions=np.arange(96,132),
              joint=np.arange(132),negative=np.r_[0:96,132:168])
KEY=['tag','person','command','axis']
POLICY={'uniform':1/6,'half':.5}


def fit(X,y,w):
    """Conditional logit, fixed unit L2 penalty and a common total weight."""
    n,k,d=X.shape
    assert len(y)==n and w.min()>0 and np.isclose(w.sum(),n)
    h=np.zeros(d)
    Z=X.reshape(-1,d)
    target=w@X[np.arange(n),y]
    def objective(a):
        return w@logsumexp((Z@a).reshape(n,k),axis=1)-a@target+.5*a@a
    for it in range(101):
        p=softmax((Z@h).reshape(n,k),axis=1)
        z=np.einsum('nk,nkd->nd',p,X)
        grad=w@z-target+h
        if np.linalg.norm(grad)<1e-5:return h,it,np.linalg.norm(grad)
        H=(Z.T*(w[:,None]*p).ravel())@Z-(z.T*w)@z+np.eye(d)
        delta=solve(H,grad,assume_a='pos')
        step=1
        L=objective(h)
        while objective(h-step*delta)>L-.01*step*(delta@grad)+1e-8:
            step*=.5
            if step<1e-12:raise ArithmeticError('step vanished')
        h-=step*delta
    raise ArithmeticError('nonconvergence')


def load(g):
    d=pd.read_csv(HOME/(g+'-records.csv'))
    x=np.load(HOME/(g+'-features.npy'),allow_pickle=False)
    assert x.shape==(len(d),6,168)
    assert np.array_equal(d.slot==0,d.y==d['first'])
    d['F']=d.slot==0
    d['source']=g
    a=d.groupby(KEY)['F']
    support=a.transform('nunique')==2
    d['supported']=support
    d['count']=d.groupby(KEY+['F']).y.transform('size')
    return d,x


def weights(d,mass):
    assert d.supported.all()
    n=d[KEY+['source']].drop_duplicates().groupby('source').size()
    q=np.where(d.F,mass,1-mass)/d['count'].to_numpy()
    x=d.copy();x['q']=q
    np.testing.assert_allclose(x.groupby(KEY)['q'].sum(),1)
    w=q/d.source.map(n).to_numpy()
    x['w']=w
    np.testing.assert_allclose(x.groupby('source')['w'].sum(),1)
    return w*len(w)/w.sum()


def run(groups,foreign=False):
    OUT.mkdir(exist_ok=True)
    items=[load(g)for g in groups]
    data=pd.concat([d for d,_ in items],ignore_index=True)
    values=np.concatenate([x for d,x in items],axis=0)
    del items
    scope='transfer'if foreign else 'local'
    metrics=[];diag=[]
    for tag in sorted(data.tag.unique()):
        this=data.tag==tag
        hold=data.source[this].iloc[0]
        select=(data.source!=hold)if foreign else this
        tr=select&(data.test==0)&data.supported
        te=this&(data.test==1)&data.with_train
        train=data[tr].reset_index(drop=True)
        test=data[te].reset_index(drop=True)
        if not len(test)or not len(train):continue
        if foreign:assert hold not in set(train.source)
        assert not set(map(tuple,train[['tag','command']].values))&set(map(tuple,test[['tag','command']].values))
        log=dict(scope=scope,group=tag,train=len(train),train_people=len(train[['tag','person']].drop_duplicates()),
                 train_partitions=len(train[KEY].drop_duplicates()),test=len(test),test_supported=int(test.supported.sum()),
                 test_partitions=len(test[test.supported][KEY].drop_duplicates()),sources=train.source.nunique())
        U,V=values[tr].astype(float),values[te].astype(float)
        U-=U.mean(1,keepdims=True);V-=V.mean(1,keepdims=True)
        scale=np.sqrt((U**2).mean((0,1)))
        assert np.isfinite(scale).all() and (scale>0).all()
        U/=scale;V/=scale
        saved=dict(scale=scale,train=np.where(tr)[0],test=np.where(te)[0])
        for policy,mass in POLICY.items():
            a=weights(train,mass)
            for name,ix in FEATURES.items():
                h,steps,err=fit(np.ascontiguousarray(U[:,:,ix]),train.y.to_numpy(),a)
                pred=V[:,:,ix]@h
                assert np.isfinite(pred).all()
                lab=test.y.to_numpy();first=test['first'].to_numpy()
                z=test[KEY+['pilot','supported','F','rep','y','slot']].copy()
                z['correct']=hit(pred,lab)
                z['order']=hit(pred,first)
                z['loss']=bits(pred,lab)
                z['training']=policy;z['model']=name
                metrics.append(z)
                diag.append(dict(**log,train_policy=policy,model=name,grad=err,steps=steps,
                    effective=len(a)**2/(a@a),max_weight=a.max(),norm=np.linalg.norm(h)))
                saved[policy+'_'+name]=h;saved[policy+'_'+name+'_score']=pred
            print(scope,tag,policy,len(train),len(test),flush=True)
        save(OUT/(scope+'-'+tag+'.npz'),**saved)
    pd.concat(metrics,ignore_index=True).to_csv(OUT/(scope+'-'+''.join(groups)+'.csv.gz'),index=False)
    pd.DataFrame(diag).to_csv(OUT/(scope+'-'+''.join(groups)+'-checks.csv'),index=False)


def summary(scopes):
    coverage=[];out=[];contrasts=[]
    for slug in scopes:
        d=pd.read_csv(OUT/(slug+'.csv.gz'),dtype={'person':str},low_memory=False)
        scope=slug.split('-')[0]
        coverage+=pd.read_csv(OUT/(slug+'-checks.csv')).to_dict('records')
        for tag,q in d.groupby('tag'):
            for subset,r in [('all',q),('pilot_removed',q[~q.pilot.astype(bool)])]:
                if subset!='all'and (len(q)==len(r)or not len(r)):continue
                k=r.loc[r.supported]
                for metric in ['correct','order','loss']:
                    # Each model, each training policy, identical real trials.
                    table=k.pivot_table(index=KEY+['F'],columns=['training','model'],values=metric)
                    assert not table.isna().any().any()
                    f=table.xs(True,level='F')
                    n=table.xs(False,level='F').loc[f.index]
                    native=r.pivot_table(index=KEY,columns=['training','model'],values=metric)
                    def people(a):
                        return a.groupby(level='person').mean()
                    rates={m:people(n+(f-n)*alpha)for m,alpha in POLICY.items()}
                    rates.update(first=people(f),other=people(n),native=people(native))
                    for key,b in rates.items():
                        ii=idx(tag,[tag]*len(b),seed=428)
                        for (train,model),a in b.items():
                            out.append(dict(scope=scope,group=tag,subset=subset,endpoint=metric,
                                train=train,test=key,model=model,people=len(a),**interval(a.to_numpy(),ii)))
                    gain=lambda x,t,m:x[t,m]-x[t,'erp']
                    for model in ['joint','negative','interactions']:
                        h,u=rates['half'],rates['uniform']
                        effects={
                            'interaction':gain(h-u,'half',model)-gain(h-u,'uniform',model),
                            'sensitivity_half':gain(h-u,'half',model),
                            'sensitivity_uniform':gain(h-u,'uniform',model),
                            'gain_under_half':gain(h,'half',model),
                            'gain_under_uniform':gain(u,'half',model),
                            'gain_uniform_fit_uniform':gain(u,'uniform',model),
                            'train_effect_half':h['half',model]-h['uniform',model],
                            'train_effect_uniform':u['half',model]-u['uniform',model],
                            'native_gain_half':gain(rates['native'],'half',model),
                            'native_gain_uniform':gain(rates['native'],'uniform',model)}
                        for name,z in effects.items():
                            a=z.dropna().to_numpy()
                            if not len(a):continue
                            ii=idx(tag,[tag]*len(a),seed=428)
                            p,m,v=sign_test(a)
                            contrasts.append(dict(scope=scope,group=tag,subset=subset,endpoint=metric,
                                model=model,contrast=name,people=len(a),pos=p,neg=m,p=v,**interval(a,ii)))
    test=pd.DataFrame(contrasts);test['holm_primary']=np.nan
    for mode in test.scope.unique():
        q=test[(test.scope==mode)&(test.subset=='all')&(test.endpoint=='correct')&
               (test.contrast=='interaction')&(test.model=='joint')&
               test.group.isin(['EP','SP_FF','SP_Inv','L_RC'])].sort_values('p')
        assert len(q)==4
        test.loc[q.index,'holm_primary']=np.minimum(1,np.maximum.accumulate(q.p.to_numpy()*np.arange(len(q),0,-1)))
    tab(428,'fit',coverage)
    tab(428,'performance',out);tab(428,'effects',test.to_dict('records'))
    a=test[(test.subset=='all')&(test.endpoint=='correct')&(test.contrast=='interaction')]
    print(a[['scope','group','model','people','pos','neg','estimate','ci025','ci975','holm_primary']].round(5).to_string(index=False))
    a=test[(test.subset=='all')&(test.endpoint=='correct')&(test.model=='joint')]
    print(a.pivot(index=['scope','group'],columns='contrast',values='estimate').round(4).to_string())


if __name__=='__main__':
    mode=sys.argv[1];groups=sys.argv[2:]
    if mode=='summary':summary(groups)
    else:run(groups,mode=='transfer')
