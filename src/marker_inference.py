"""S423/S425/S426/S433. Learn on blind marker views; no annotation bit in any feature."""
import sys
import numpy as np
import pandas as pd
from scipy import linalg
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from first_order import BASE,tab
from marker_views import HOME,OUT,LINK_NAMES
from appliance_eeg import regularized_direction,idx,interval
from composition_scores import sign_test
from script_transfer import adjust

PUBLIC={'bi2012':423,'bi2014':425,'bi2015':426,'bi2013':446,'vr':445}
EXPECTED={'bi2012':25,'bi2014':64,'bi2015':43,'bi2013':24,'vr':21}


def read(g):
    paths=sorted((HOME/g).glob('??/recordings.csv'))
    receipts=[];streams=[];signals=[]
    for p in paths:
        d=pd.read_csv(p)
        receipts.append(d)
        for row in d.itertuples():
            with np.load(p.parent/(row.key+'.npz'))as a:
                if not a.files:continue
                data=dict(a)
            assert len(data['labels'])==row.valid_eeg
            s=dict(person=row.person,phase=row.phase,source=row.key,clean=row.bad_segments==0,
                   index=data['ordinal'],canonical=data['canonical'])
            streams.append(pd.DataFrame(s));signals.append(data)
    r=pd.concat(receipts,ignore_index=True)
    assert r.person.nunique()==EXPECTED[g]and not r.key.duplicated().any()
    assert r.unknown_label.sum()==r.offgrid.sum()==0
    m=pd.concat(streams,ignore_index=True)
    z={key:np.concatenate([u[key]for u in signals])for key in signals[0]}
    assert z['labels'].sum()==r.targets.sum() or r.remainder.sum()+r.complete.sum()-r.valid_eeg.sum()>0
    if g in ('vr','bi2014'):
        assert r.check_mismatch.sum()==0
        assert (z['clean']>=0).all()and (z['clean']<=11).all()
    return r,m,z


def sufficient(X,Y):
    p=X.reshape(-1,X.shape[-1]).astype(float)
    label=Y.ravel().astype(int)
    S=np.stack([p[label==j].sum(0)for j in range(2)])
    N=np.bincount(label,minlength=2)
    return N,S,p.T@p


def direction(summary):
    """OAS from sums of disjoint training subsets; no repeated EEG fitting on test."""
    (a,b,c)=(sum(s)for s in zip(*summary))
    m=b/a[:,None]
    n=a.sum();d=b.shape[1]
    V=(c-m.T@b)/n
    tr=np.trace(V)/d
    u=np.mean(V**2)
    den=(n+1)*(u-tr**2/d)
    rho=min((u+tr**2)/den,1.) if den>0 else 1.
    V*=1-rho
    V.flat[::d+1]+=rho*tr
    return linalg.solve(V,m[1]-m[0],assume_a='pos')


def retry_event_fit(data,w,objective,start):
    """Newton equations for the same unit-ridge loss if L-BFGS line search fails."""
    n=len(w);p=len(start)
    b=np.asarray(start,dtype=float).copy()
    if not np.isfinite(b).all():raise ArithmeticError('invalid initialization')
    for _ in range(35):
        value,g=objective(b)
        if np.linalg.norm(g)<=1.e-7:return b
        P=softmax((data@b).reshape(n,-1),axis=1)
        mu=np.einsum('ij,ijd->id',P,data.reshape(n,-1,p))
        H=(data.T@((P*w[:,None]).reshape(-1,1)*data)-mu.T@(w[:,None]*mu))+np.eye(p)
        step=linalg.solve(H,g,assume_a='pos')
        alpha=1.
        tol=32.*np.finfo(float).eps*max(abs(value),1.)
        while objective(b-alpha*step)[0]>value-.0001*alpha*(g@step)+tol:
            alpha*=.5
            if alpha<2.**-30:raise ArithmeticError('no Newton descent')
        b-=alpha*step
    raise ArithmeticError('unresolved unit-ridge conditional gradient')


def event_fit(X,Y):
    """Conditional event loss. Two positives are two contributions per complete repetition."""
    n,k,p=X.shape
    X=X-X.mean(1,keepdims=True)
    rms=np.sqrt((X*X).mean((0,1)))
    rms[rms==0]=1
    data=(X/rms).reshape(-1,p)
    w=Y.sum(1).astype(float)
    t=data.T@Y.ravel().astype(float)
    def objective(b):
        v=(data@b).reshape(n,k)
        val=w@logsumexp(v,axis=1)-t@b+.5*(b@b)
        grad=data.T@(softmax(v,axis=1)*w[:,None]).ravel()-t+b
        return val,grad
    fit=minimize(objective,np.zeros(p),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1.e-13,'gtol':1.e-7})
    if not fit.success and np.linalg.norm(fit.jac)>1.e-4:
        b=retry_event_fit(data,w,objective,fit.x)
        value,grad=objective(b)
        print('conditional Newton retry',n,k,p,'gradient',
              float(np.linalg.norm(fit.jac)),float(np.linalg.norm(grad)),
              'loss delta',float(value-objective(fit.x)[0]),flush=True)
        return b/rms
    return fit.x/rms


def metrics(S,Y):
    n,k=Y.shape
    m=Y.sum(1)
    assert k==12 and np.all((m>0)&(m<12))
    # Higher logit denotes a positive. Equal counts produce fractional success.
    delta=S[:,:,None]-S[:,None,:]
    q=(delta>1.e-10)+.5*(abs(delta)<=1.e-10)
    auc=(q*(Y[:,:,None]&~Y[:,None,:])).sum((1,2))/(m*(k-m))
    threshold=np.sort(S,axis=1)[:,-2,None]
    high=S>threshold+1.e-10
    tied=np.isclose(S,threshold,atol=1.e-10,rtol=0)
    selected=high+tied*((2-high.sum(1))/tied.sum(1))[:,None]
    np.testing.assert_allclose(selected.sum(1),2)
    recall=(selected*Y).sum(1)/m
    return dict(auc=auc,recall=recall)


def physical_scores(S,Y):
    a=S.reshape(-1,2,6);b=Y.reshape(-1,2,6)
    ok=(b.sum(2)==1).all(1)
    z=np.isclose(a,a.max(2,keepdims=True),rtol=0,atol=1.e-10)
    p=(b*z).sum(2)/z.sum(2)
    return {name:np.where(ok,val,np.nan)for name,val in [
        ('first_family',p[:,0]),('second_family',p[:,1]),('pair',p.prod(1))]}


def features(g,z,ix):
    n=len(ix)
    P=np.broadcast_to(np.eye(12),(n,12,12))
    a=np.log(z['gaps'][ix])
    gaps=np.stack([np.pad(a,((0,0),(1,0))),np.pad(a,((0,0),(0,1)))],2)
    G=np.concatenate([gaps,gaps*gaps],2)
    d=dict(position=P,interval=G,graph=z['links'][ix].astype(float))
    if g in ('vr','bi2014'):
        I=np.eye(12)[z['clean'][ix]]
        before=I.cumsum(1)-I
        prev=np.pad(I[:,:-1],((0,0),(1,0),(0,0)))
        nxt=np.pad(I[:,1:],((0,0),(0,1),(0,0)))
        d.update(identity=I,physical=np.concatenate([I,P,prev,nxt,before],axis=2))
        d['order']=np.concatenate([d['physical'],G],axis=2)
    else:d['order']=np.concatenate([P,G],axis=2)
    return d


def folds_by_subject(people):
    who,inv=np.unique(people,return_inverse=True)
    assert len(who)>=5
    return inv%5


def infer(g,tag,m,z,ids,external=None):
    """Independent people throughout. External is an optional held session index set."""
    n=len(ids)
    who=m.person.to_numpy()[ids]
    if external is None:
        h=folds_by_subject(who)
        held=np.arange(5)
    else:
        h=np.full(n,-1,int)
        ext=np.isin(ids,external)
        h[~ext]=folds_by_subject(who[~ext])
        held=[-1]
        assert h.min()==-1
    labels=z['labels'][ids]
    physical=features(g,z,ids)
    cache={}
    for key in ('pre','post'):
        cache[key]={j:sufficient(z[key][ids[h==j]],labels[h==j])for j in range(5)}
    rows=[]
    for fold in held:
        tr=np.where(h!=fold)[0];te=np.where(h==fold)[0]
        assert len(te)>0
        if external is None:assert not set(who[tr])&set(who[te])
        else:
            assert set(m.phase[ids[tr]])=={'training'}and set(m.phase[ids[te]])=={'online'}
        train=set(h[tr])
        def fit(key,minus=-2):
            return direction([cache[key][j]for j in sorted(train-{minus})])
        post=np.full((n,12),np.nan)
        for j in train:
            sub=np.flatnonzero(h==j)
            post[sub]=z['post'][ids[sub]]@fit('post',j)
        post[te]=z['post'][ids[te]]@fit('post')
        scores=dict(pre=z['pre'][ids[te]]@fit('pre'),eeg=post[te])
        assert np.isfinite(post).all()
        joined=dict(**physical,joint=np.concatenate([post[:,:,None],physical['order']],axis=2))
        for name,x in joined.items():
            w=event_fit(x[tr],labels[tr])
            scores[name]=x[te]@w
        scores['uniform']=np.zeros((len(te),12))
        scores['first']=np.tile(np.isin(np.arange(12),[0,6]).astype(float),(len(te),1))
        scores['last']=scores['first'][:,::-1]
        Y=labels[te]
        for name,s in scores.items():
            result=metrics(s,Y)
            if g in ('vr','bi2014'):result.update(physical_scores(s,Y))
            rows.append(pd.DataFrame(dict(tag=tag,phase=m.phase.to_numpy()[ids[te]],person=who[te],
                    ix=ids[te],fold=fold,model=name,targets=Y.sum(1),**result)))
    return pd.concat(rows,ignore_index=True)


def assess(g):
    r,m,z=read(g)
    out=OUT/g;out.mkdir(exist_ok=True,parents=True)
    public=PUBLIC[g]
    r.to_csv(out/'receipts.csv',index=False)
    sizes=[]
    for name,d in r.groupby('phase'):
        a=d.drop(columns=['phase','file','key','fs','person','session','run','matrix'],errors='ignore').sum().to_dict()
        a['longest']=int(d.longest.max())
        sizes.append(dict(phase=name,people=d.person.nunique(),sessions=len(d),clean=int((d.bad_segments==0).sum()),**a))
    tab(public,'coverage',sizes)
    y=z['labels']
    valid=y.sum(1)==2
    if g in ('vr','bi2014'):valid&=m.canonical.to_numpy()
    results=[]
    for subset,include in [('all',np.ones(len(m),bool)),('no_pilot',m.person.to_numpy()!=1)]:
        if g=='bi2012':
            tr=(m.phase=='training').to_numpy()
            clean=m.clean.to_numpy()
            groups=dict(online=~tr&valid,training=tr&valid&clean,all_training=tr&valid,
                     expanded=tr&(y.sum(1)>0)&(y.sum(1)<12))
        elif g=='bi2014':
            groups=dict(recorded=valid)
        else:groups=dict(pooled=valid)
        for key,v in groups.items():
            ix=np.where(v&include)[0]
            if len(np.unique(m.person.to_numpy()[ix]))<5:continue
            q=infer(g,key,m,z,ix)
            q['subset']=subset
            results.append(q)
            print(g,key,subset,len(ix),flush=True)
        if g=='bi2012':
            test=np.where(~tr&valid&include)[0]
            ids=np.where(((tr&clean)|~tr)&valid&include)[0]
            q=infer(g,'held_session',m,z,ids,test);q['subset']=subset;results.append(q)
    score=pd.concat(results,ignore_index=True)
    score.to_csv(out/'scored.csv.gz',index=False)
    groups=[]
    for (subset,tag),h in score.groupby(['subset','tag']):
        groups.append((subset,tag,'all_phases',h))
        if tag=='pooled':
            for phase,q in h.groupby('phase'):groups.append((subset,tag,phase,q))
    perf=[];eff=[];slots=[];links=[]
    for subset,tag,phase,h in groups:
        meta=dict(subset=subset,comparison=tag,phase=phase)
        for field in ['auc','recall']+(['first_family','second_family','pair']if g in ('vr','bi2014') else []):
            p=h.pivot(index=['person','ix'],columns='model',values=field).dropna()
            if p.empty:continue
            a=p.groupby(level='person').mean()
            ii=idx(g,[g]*len(a),seed=433)
            info=dict(**meta,metric=field,people=len(a),groups=len(p))
            for name in a:
                perf.append(dict(**info,model=name,**interval(a[name].to_numpy(),ii)))
            for i,j in [('order','uniform'),('position','uniform'),('interval','uniform'),('graph','uniform'),
                       ('pre','uniform'),('eeg','uniform'),('joint','eeg')]+(
                       [('physical','identity'),('identity','uniform')]if g in ('vr','bi2014')else []):
                b=(a[i]-a[j]).to_numpy();pos,neg,v=sign_test(b)
                eff.append(dict(**info,model=i,ref=j,**interval(b,ii),pos=pos,neg=neg,p=v))
        index=h.ix.unique()
        if tag!='expanded':
            B=pd.DataFrame(y[index].astype(float)).groupby(m.person.to_numpy()[index]).mean()
            ii=idx(g,[g]*len(B),seed=433)
            for j in range(12):
                v=B[j].to_numpy();pos,neg,p=sign_test(v-1/6)
                slots.append(dict(**meta,from_start=j+1,from_end=12-j,people=len(v),n=len(index),
                               pos=pos,neg=neg,p=p,**interval(v,ii)))
        G=pd.DataFrame(z['link_check'][index],columns=LINK_NAMES)
        links.append(dict(**meta,people=m.person[index].nunique(),groups=len(index),edges=11*len(index),
                            **G.sum().to_dict()))
    for key,L in [('performance',perf),('effects',eff),('slots',slots),('links',links)]:
        if 'p'in L[0]:
            for subset in ['all','no_pilot']:
                q=[x for x in L if x['subset']==subset]
                for a,b in zip(q,adjust([x['p']for x in q])):a['holm']=b
        tab(public,key,L)
    print(pd.DataFrame(perf).query("subset=='no_pilot' and metric in ['auc','recall','pair']").pivot(
        index=['comparison','phase','metric'],columns='model',values='estimate').round(4).to_string())


if __name__=='__main__':
    for g in sys.argv[1:]:assess(g)
