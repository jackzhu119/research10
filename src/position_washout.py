"""S394. Fixed omission at both fit and evaluation. Real signals are not re-randomized."""
import sys
import numpy as np
import pandas as pd
from appliance_eeg import (collect, flat, bins, crossflash, route, hit, bits, candidate_models, idx,
           interval, OUT as CHECK)
from script_transfer import adjust
from first_order import BASE, LCD, tab

OUT=BASE/'s394out'
BUDGETS={'all':(0,10),'early8':(0,8),'tail8':(2,10),'early7':(0,7),'tail7':(3,10)}


def rotated(score,y):
    a=np.isclose(score,score.max(1,keepdims=True),rtol=0,atol=1e-10)
    z=a/a.sum(1,keepdims=True)
    i=np.arange(len(y))
    rr=z[i,y[(i[:,None]+i)%len(i)]].mean(1)
    assert np.allclose(rr[0],hit(score,y).mean())
    return rr


def fit(g):
    raw=collect(g,['key','frame','person','phase','cue','digits','flash'])
    OUT.mkdir(exist_ok=True)
    metrics=[];details={}
    for budget,(skip,stop) in BUDGETS.items():
        s=slice(skip*4,stop*4)
        x=np.concatenate([flat(bins(raw.flash[q,s],'post')) for q in np.array_split(np.arange(len(raw.cue)),32)])
        d=raw.digits[:,s]
        for person in np.unique(raw.person[raw.phase=='Q']):
            sub=raw.person==person
            q=sub&(raw.phase=='Q')
            tr=sub&(raw.phase!='Q')
            own=tr.any()
            if not own:tr=raw.phase!='Q'
            y,yq=raw.cue[tr],raw.cue[q]
            rng=np.random.default_rng(37800+100*LCD.index(g)+int(person))
            if own:fold=rng.permutation(len(y))%5
            else:fold=np.unique(raw.person[tr],return_inverse=True)[1]%5
            z,v=crossflash(x[tr],d[tr]==y[:,None],x[q],fold)
            a,slot=route(z,d[tr],4);b,qs=route(v,d[q],4)
            pred,_,w=candidate_models(a,slot,y,b,qs,4)
            if budget=='all':
                with np.load(CHECK/g/('%02d.npz'%person))as ctrl:
                    assert np.array_equal(ctrl['answer'],yq)
                    assert np.allclose(ctrl['flash'],v)
                    for name in ['eeg','order','joint','sym_joint']:
                        assert np.allclose(ctrl[name+'_10'],pred[name],atol=1e-7)
            pred.update(first=np.eye(4)[d[q,0]],eeg_raw=b.mean(1),
                        prior=np.broadcast_to(np.bincount(y,minlength=4),(len(yq),4)))
            bykey=np.lexsort((raw.frame[q],raw.key[q]))
            label=budget+'_'+str(person)+'_'
            details[label+'truth']=yq[bykey]
            for model in ('first','order','zero_eeg','eeg_raw','eeg','joint','sym_joint','prior'):
                r=pred[model]
                token=label+model
                details[token]=r[bykey]
                h=hit(r,yq)
                null=rotated(r[bykey],yq[bykey])
                metrics.append(dict(g=g,person=person,budget=budget,model=model,accuracy=h.mean(),
                          train=len(y),own=int(own),n=len(yq),baseline=null.mean(),contrast=h.mean()-null.mean(),
                          loss=bits(r,yq).mean() if model not in ('eeg_raw','first','prior')else np.nan,
                          calibrated_sign=np.sign(w['eeg_only']),joint_sign=np.sign(w['weight_eeg'])))
        print(g,budget,flush=True)
        del x
    pd.DataFrame(metrics).to_csv(OUT/(g+'.csv'),index=False)
    np.savez_compressed(OUT/(g+'.npz'),**details)


def uniform_bounds(frozen_accuracy,k,only_order):
    """Intervene on cue alone, uniformly reassigned independent of each fixed schedule.
    The counterfactual recording may change if the cue is different.
    """
    if k<2 or not 0<=frozen_accuracy<=1:raise ValueError('expected probabilities')
    return (1/k,1/k)if only_order else (frozen_accuracy/k,1-(1-frozen_accuracy)/k)


def summary():
    d=pd.concat([pd.read_csv(OUT/(g+'.csv'))for g in LCD])
    r=[];delta=[];tests=[];bounds=[]
    for name in [*LCD,'LCD','own']:
        z=d if name=='LCD'else d[d.own==1]if name=='own'else d[d.g==name]
        p=z.pivot(index=['g','person'],columns=['budget','model'],values='accuracy')
        ii=idx(name,p.index.get_level_values('g'),seed=394)
        assert p.notna().all().all()
        for (budget,m),h in z.sort_values(['g','person']).groupby(['budget','model']):
            meta=dict(g=name,model=m,budget=budget,people=len(h),blocks=int(h.n.sum()))
            s=p[budget,m]
            assert np.allclose(s,h.accuracy)
            r.append(dict(**meta,micro=np.average(s,weights=h.n),shift=h.baseline.mean(),
              lift=h.contrast.mean(),mean_bits=h.loss.mean(),negative_eeg_weight=(h.calibrated_sign<0).sum(),
              **interval(s.to_numpy(),ii)))
            if budget=='all':
                only=m in ('first','order','zero_eeg','prior')
                lo,hi=uniform_bounds(float(s.mean()),4,only)
                bounds.append(dict(**meta,observed=s.mean(),uniform_lower=lo,uniform_upper=hi,
                    observed_delta_min=s.mean()-hi,observed_delta_max=s.mean()-lo))
        def pair(b,m,c,n):
            u=(p[b,m]-p[c,n]).to_numpy()
            delta.append(dict(g=name,budget=b,model=m,reference_budget=c,reference=n,
               people=len(u),positive=int((u>1e-10).sum()),negative=int((u< -1e-10).sum()),**interval(u,ii)))
        for b in BUDGETS:
            for m,n in [('joint','sym_joint'),('joint','eeg'),('order','prior'),('eeg_raw','prior')]:pair(b,m,b,n)
        for b in ('tail8','tail7'):
            for m in ('eeg_raw','eeg','order','joint','sym_joint','first','zero_eeg'):
                for c in ('all','early'+b[-1]):pair(b,m,c,m)
    args=[(b,m) for b in ('tail8','tail7')for m in ('first','order','zero_eeg')]
    nulls={key:[]for key in args}
    rng=np.random.default_rng(394)
    for g in LCD:
        with np.load(OUT/(g+'.npz'))as f:
            for who in d[d.g==g].person.unique():
                u=str(who)
                y=f['all_'+u+'_truth']
                shifts=rng.integers(len(y),size=10000)
                for key in args:
                    label=key[0]+'_'+u+'_'
                    assert np.array_equal(y,f[label+'truth'])
                    nulls[key].append(rotated(f[label+key[1]],y)[shifts])
    for (b,m),v in nulls.items():
        observed=d[(d.model==m)&(d.budget==b)].accuracy.mean()
        u=np.mean(v,axis=0)
        tests.append(dict(budget=b,model=m,observed=observed,shifted=u.mean(),
            lift=observed-u.mean(),p=(1+int(np.sum(u>=observed-1e-10)))/10001))
    for x,y in zip(tests,adjust([v['p']for v in tests])):x['holm']=y
    for a,b in [('accuracy',r),('paired',delta),('shifts',tests),('identification',bounds)]:tab(394,a,b)
    print(pd.DataFrame(r).query("g=='LCD'").pivot(index='model',columns='budget',values='estimate').round(4).to_string())
    print(pd.DataFrame(tests).round(4))


if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='summary':summary()
        else:fit(arg)
