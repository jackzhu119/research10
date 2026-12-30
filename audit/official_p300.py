"""S687. End-to-end rerun of the v1.7.2 MOABB within-session P300 example.
See results/S686/sources.csv for the public example tag and exact blob.
Two original parameter sets, expanded native sessions, seed and grouped arm.
This script never passes stimulus labels or the audit columns to classifiers.
"""
from concurrent.futures import ProcessPoolExecutor
import warnings,sys,time
from collections import Counter
import numpy as np,pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from moabb_source import (ROOT,BASE,SOURCE,PLAN,HOME,FIT,SETS,ARMS,KINDS,config,spec,make_cv,
                          dataset,path,ids,sessions,tab)
from moabb_native import confirm,record
from rotation_decomposition import save
from typing_packets import digest
from count_ledger import pairs,rate

OFF=BASE/'s687receipts'


def examples():
    from mne.decoding import Vectorizer
    from pyriemann.estimation import Xdawn,XdawnCovariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    # Parameter audit against the pinned tagged example, never execute a downloaded script.
    spec()
    src=''.join((SOURCE/'plot_within_session_p300.py').read_text().split())
    assert 'labels_dict={"Target":1,"NonTarget":0}'in src
    assert 'paradigm=P300(resample=128)'in src
    assert 'XdawnCovariances(nfilter=2,classes=[labels_dict["Target"]],estimator="lwf",xdawn_estimator="scm"),TangentSpace()'in src
    assert 'Xdawn(nfilter=2,estimator="scm"),Vectorizer()'in src
    assert src.count('LDA(solver="lsqr",shrinkage="auto")')==2
    def lda():return LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
    a=XdawnCovariances(classes=[1],nfilter=2,xdawn_estimator='scm',estimator='lwf')
    b=Xdawn(estimator='scm',nfilter=2)
    return {KINDS[0]:make_pipeline(a,TangentSpace(),lda()),KINDS[1]:make_pipeline(b,Vectorizer(),lda())}


def save_warnings(name,values):
    w=Counter((e.category.__name__,str(e.message))for e in values)
    pd.DataFrame([dict(category=a,text=b,amount=n)for (a,b),n in w.items()],
                 columns=['category','text','amount']).to_csv(OFF/(name+'.warnings.csv'),index=False)
    return len(values)


def official(job):
    import moabb
    moabb.set_log_level('error')
    g,arm=job
    name=g+'_'+arm
    start=time.time()
    with warnings.catch_warnings(record=True)as seen:
        warnings.simplefilter('always')
        ev=make_cv(dataset(g),arm,'native_'+name)
        f=ev.process(examples())
    n=save_warnings(name,seen)
    assert 'score'in f and f.score.between(0,1).all()and set(f.pipeline)==set(KINDS)
    f=f.copy();f['subject']=f.subject.astype(int);f['session']=f.session.astype(int)
    obs=set(zip(f.subject,f.session,f.pipeline))
    ref={(i,s,k)for h,i,s in sessions()if h==g for k in KINDS}
    assert len(f)==len(obs)and obs==ref
    f.to_csv(OFF/(name+'.csv'),index=False,float_format='%.17g')
    print(g,arm,'official',len(f),'warnings',n,'seconds',round(time.time()-start),flush=True)
    return dict(dataset=g,arm=arm,sessions=int(len(f)//2),fits=len(f)*5,warnings=n)


def replicate(job):
    g,i,s=job
    data=record(g,i,s);y=data['y'];x=data['x']
    models=examples()
    rows=[];out={}
    with np.load(path(PLAN,g,i,s))as a:arms=dict(a)
    for arm in ARMS:
        f=arms[arm]
        table=pd.read_csv(OFF/(g+'_'+arm+'.csv')).set_index(['subject','session','pipeline'])
        for name,pipe in models.items():
            key=arm+'_'+name
            scores=np.full(len(y),np.nan)
            folds=[]
            with warnings.catch_warnings(record=True)as seen:
                warnings.simplefilter('always')
                for j in range(5):
                    test=f==j
                    clf=clone(pipe)
                    clf.fit(x[~test],y[~test])
                    assert np.array_equal(clf.classes_,[0,1])
                    v=clf.decision_function(x[test])
                    assert v.ndim==1 and np.isfinite(v).all()and np.isnan(scores[test]).all()
                    scores[test]=v
                    u=roc_auc_score(y[test],v)
                    rr=rate(pairs(y[test],v,np.zeros(len(v),int)))
                    np.testing.assert_allclose(u,rr,rtol=0,atol=2e-14)
                    folds.append(rr)
            assert np.isfinite(scores).all()
            goal=float(table.loc[(i,s,name),'score'])
            n=save_warnings(f'{g}_{i}_{s}_{key}',seen)if seen else 0
            out[key]=scores
            out[key+'_auc']=np.array(folds)
            rows.append(dict(dataset=g,person=i,session=s,arm=arm,model=name,events=len(y),official=goal,
                 manual=np.mean(folds),gap=abs(goal-np.mean(folds)),warnings=n))
    save(path(FIT,g,i,s),**out)
    print(g,i,s,'replication',max(v['gap']for v in rows),flush=True)
    return rows


def design_receipt():
    return digest([OFF/(g+'_'+a+'.csv')for g in SETS for a in ARMS])


def sealed():
    confirm()
    assert design_receipt()==pd.read_csv(ROOT/'results/S687/official.csv').iloc[0].to_dict()


def checked():
    sealed()
    assert digest([path(FIT,*k)for k in sessions()])==pd.read_csv(ROOT/'results/S687/refit.csv').iloc[0].to_dict()


def main(mode):
    if mode=='official':
        config();confirm()
        OFF.mkdir(exist_ok=True)
        with ProcessPoolExecutor(3)as pool:
            a=list(pool.map(official,[(g,t)for t in ARMS for g in SETS]))
        tab(687,'coverage',a)
        tab(687,'official',[design_receipt()])
        sealed()
    elif mode=='replicate':
        sealed()
        with ProcessPoolExecutor(3)as pool:
            z=pd.DataFrame([v for part in pool.map(replicate,list(sessions()))for v in part])
        assert len(z)==4*48
        # Public HDF score storage may use float32. Require agreement within one float32 ULP.
        t=z.groupby(['dataset','model','arm']).agg(sessions=('person','size'),flashes=('events','sum'),
              warnings=('warnings','sum'),mean_official=('official','mean'),mean_refit=('manual','mean'),
              worst_discrepancy=('gap','max')).reset_index()
        print(t.to_string(index=False))
        assert z.gap.max()<=np.finfo('f4').eps
        z.to_csv(OFF/'refits.csv',index=False,float_format='%.17g')
        tab(687,'verification',t)
        tab(687,'refit',[digest([path(FIT,*k)for k in sessions()])])
        checked()
    else:raise ValueError()


if __name__=='__main__':main(sys.argv[1])
