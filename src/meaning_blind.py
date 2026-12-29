"""S614-615. Before computing transfer, save frozen predictions in a label-free view."""
import numpy as np
import pandas as pd
from hashlib import sha256
from functools import lru_cache
from first_order import BASE,ROOT,tab
from rest_sources import VIEWS,CHECK,digest
from rest_compare import read
from rest_ready import verify,PRIMARY,load_head
from rest_mdm import FULL,MOTOR,subset,measured
from bipolar_seal import models,infer
import bipolar_centroid as bp
from multiday_blind import sealed,mask_scores
from tess_features import prepared,tag
from rotation_decomposition import save
from label_mirror import ROOT as FILES

PANEL={'PhysioNet':'PhysioNet1_MI','Dreyer':'Dreyer1_MI','Lee':'Lee1_test'}
EXTRA=BASE/'s608extra'
STORE=BASE/'s615transfer'
OUT=STORE/'scores'
SITES=['ForenzoMDM','ForenzoCentroid','PhysioNet','Dreyer','Lee']


def case_view(k):
    with np.load(VIEWS/'inputs'/(k+'.npz'))as w:
        return measured(w['task'],subset(FULL,MOTOR))


def sources():
    sets0=dict(verify());rows=[];pool={}
    for name,label in PANEL.items():
        keys=sets0[label]
        results=[case_view(k)for k in keys]
        y=np.concatenate([read(k)[0]for k in keys])
        pid=np.repeat(np.arange(len(keys)),[len(a)for a in results])
        x=np.concatenate(results)
        fit=bp.train(bp.covariances(x),y,pid)
        pool[name]=bp.Centroids(MOTOR,fit[None])
        rows.append(dict(source=name,people=len(keys),trials=len(y),left=int((y==0).sum()),
                     right=int(y.sum()),weight_sha=sha256(fit.tobytes()).hexdigest()))
    tab(615,'reference',rows)
    save(STORE/'sources.npz',**{k:a.prototypes for k,a in pool.items()})
    return pool


@lru_cache(None)
def context():
    return models()[0],load_head(7),sources()


def predict(a):
    head,h,pool=context()
    x=bp.covariances(a)
    return np.stack([h.raw(a).mean(0),head.margin(x),*[pool[k].margin(x)for k in PANEL]])


def marked(rows,cohort,pid,key,inputs):
    f=OUT/(key+'.npz')
    save(f,**{label:predict(x)for label,x in inputs.items()})
    rows.append(dict(cohort=cohort,i=pid,key=key,sha256=digest(f),
              n=sum(len(a)for a in inputs.values())))


def main_seal():
    context()
    sets0=dict(verify());rows=[]
    for label,name in PANEL.items():
        for i,k in enumerate(sets0[name]):
            marked(rows,label,i,k,dict(execution=case_view(k)))
    v=pd.read_csv(FILES/'matched1.csv')
    assert len(v)==80
    for r in v.itertuples():
        p=FILES/'views'/(r.code+'.npz')
        assert digest(p)==r.fingerprint
        with np.load(p)as w:
            marked(rows,'offline',r.person,r.code,{k:w[k]for k in ('four','cue','execution')})
    sub=prepared(1)
    for r in sub[sub.kind=='online'].itertuples():
        p=tag(r.code)
        assert digest(p)==r.feature_hash and r.eligible
        with np.load(p)as w:
            marked(rows,'online',r.person,r.code,{k:w[k]for k in ('cue','execution')})
    result=pd.DataFrame(rows)
    assert result.key.is_unique
    result.to_csv(STORE/'cases.csv',index=False)
    out=[]
    for label,q in result.groupby('cohort'):
        out.append(dict(cohort=label,n=q.i.nunique(),cases=len(q),scored_windows=q.n.sum(),
             digest=sha256(''.join(q.sha256).encode()).hexdigest(),roster=digest(STORE/'cases.csv')))
    tab(615,'forecast',out)
    print(pd.DataFrame(out).iloc[:,:4].to_string(index=False),flush=True)


def all_attempts():
    # Alternative unit: a physical prompt, even when that run was restarted.
    h=load_head(7)
    v=prepared(1).set_index('code')
    seen={};rows=[]
    for r,old in sealed(1):
        blocks=[];observations=0
        for name in r.records.split():
            if v.loc[name,'extra_cue']>0:
                with np.load(EXTRA/(name+'_signals.npz'))as z:
                    blocks.append(z['execution']);observations+=len(blocks[-1])
            with np.load(tag(name))as z:blocks.append(z['execution'])
        a=np.concatenate(blocks)
        s=h.raw(a).mean(0)
        mask=infer(a,None,MOTOR)['zero']
        out=dict(execution_7=s,refit=mask[1,1:8][::-1],bipolar_zero=mask)
        if r.person in seen:
            out['past_pair']=mask_scores(h,s,a,np.zeros(5),seen[r.person])
        seen[r.person]=a[:20]
        if not observations:np.testing.assert_allclose(s,old['execution_7'],atol=1.e-11)
        f=STORE/'extra'/(r.code+'.npz')
        save(f,**out)
        rows.append(dict(code=r.code,n=len(s),extra=observations,sha256=digest(f)))
    t=pd.DataFrame(rows)
    assert t.n.sum()==9165
    t.to_csv(STORE/'extra.csv',index=False)
    tab(615,'physical',[dict(visits=len(rows),trials=t.n.sum(),interruptions=t.extra.sum(),
                             roster=digest(STORE/'extra.csv'))])


if __name__=='__main__':
    main_seal();all_attempts()
