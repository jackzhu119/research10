"""S658 held comparison after waveform match, scoring and assignment seals."""
from yagan_signal import Y,ROOT,BASE,M,G,verify,save,tab
import numpy as np,pandas as pd,json
from cycle_bias import forecast
from fold_exposure import probe,combine,pairs,summarize
from impact_value import finish,stats
from rest_compare import auc

RESULT=BASE/'s658out'
RULE=forecast(13,2,15)


def arrays(i,component):
    with np.load(Y/component/f'p{i:02d}.npz',allow_pickle=False)as z:return dict(z)


def link(i):
    frozen=arrays(i,'hidden')
    gold=arrays(i,'assessment')
    ix=gold['index']
    fold=frozen['fold']
    y=gold['y']
    a={k:frozen[k]for k in ['observed','shared','independent']}
    a['known']=ix
    scores=dict(eeg=frozen['raw'][ix])
    out={};cover={}
    for k,groups in a.items():
        q,f,bad=probe(y,groups,fold,check=True)
        scores[k]=q[ix]
        scores[k+'joint']=combine(scores['eeg'],f[ix])
        out[k+'_force']=f[ix];out[k+'_q']=q[ix]
        cover[k+'_forced']=int(np.count_nonzero(f[ix]))
        cover[k+'_wrong']=int(np.sum((f[ix]!=0)&((f[ix]>0)!=y[ix])))
        cover[k+'_inconsistent']=bad
    scores['forced']=out['observed_force']
    q,f,bad=probe(y,frozen['observed'],fold,M,30)
    scores['character']=q[ix]
    # Full-character holdout, no labels from this character provided to the rule.
    # Each inferred chain is checked to be one complete true character for this control.
    orders={tuple(r) for r in ix}
    assert all(tuple(r)in orders for r in a['observed'])
    u=np.zeros_like(y,dtype=int)
    u[ix]=np.arange(len(ix))[:,None]%5
    q,f,bad=probe(y,a['observed'],u)
    assert not bad and not np.any(f)and np.all(q==2/13)
    scores['protected']=q[ix]
    keys,r=pairs(y[ix],fold[ix],G,scores)
    info=summarize(keys,r)
    def predict(block):
        if block[:,2,0].sum()==0:return 0.
        # A zero block selection contributes no cross-cycle loss.
        return RULE['cross_loss_fraction']*(block[:,3,0]-block[:,3,1]).sum()/r[:,2,0].sum()
    recovered={tuple(q)for q in a['observed']}
    supported=np.array([tuple(v)in recovered for v in ix])
    expected=predict(r)
    enabled=predict(r[supported])
    # Independent verification on complete all-positive vs negative vectors.
    lab=y[ix]
    if np.all(lab.sum(1)==30):
        v=0.
        for t,b in zip(lab,scores['eeg']):v+=auc(t,b)
        np.testing.assert_allclose(v/len(lab),info['all_eeg'],atol=1.e-12)
    equal=(lab.reshape(-1,G).sum(1)==2)
    count=dict(people=1,commands=len(ix),trials=ix.size,cycles=len(equal),invalid_cycles=int((~equal).sum()),
               bad_totals=int((lab.sum(1)!=30).sum()),**cover)
    record=dict(**info,**count,design_gain=expected,coverage_gain=enabled,
                observed_gain=info['observedjoint']-info['eeg'],observed_rate=cover['observed_forced']/ix.size)
    store=dict(keys=keys,counts=r,**out)
    save(RESULT/f'p{i:02d}.npz',**store)
    return count,record


def run():
    for k in ['hidden','assessment']:verify(k)
    assert json.loads((ROOT/'results/S658/advance.json').read_text())==RULE
    data=[link(i)for i in range(1,19)]
    pilots,held=data[:1],data[1:]
    cover=[];levels=[];checks=[];primary=[]
    for series,sel in [('pilot',pilots),('held',held)]:
        c=pd.DataFrame([q[0]for q in sel])
        t=pd.DataFrame([q[1]for q in sel])
        cover.append(dict(series=series,**c.sum().to_dict(),pairs=int(t.pairs.sum()),within=int(t.within_pairs.sum())))
        if series=='pilot':continue
        assert len(t)==17
        for name in ['eeg','character','observed','forced','observedjoint','shared','sharedjoint',
                     'independent','independentjoint','known','knownjoint','protected']:
            u=stats(t[name],658)
            levels.append(dict(method=name,people=len(t),auc=u['mean'],low=u['lo'],high=u['hi'],
                    cycle_auc=t['cycle_'+name].mean(),between_auc=((t.pairs*t[name]-t.within_pairs*t['cycle_'+name])/(t.pairs-t.within_pairs)).mean(),
                    pooled_held=t.pairs@t[name]/t.pairs.sum()))
        for name,model,ref in [('quota','observed',.5),('increment','observedjoint','eeg')]:
            r=t[ref]if isinstance(ref,str)else ref
            primary.append(dict(metric=name,model=t[model].mean(),reference=np.mean(r),**stats(t[model]-r,658)))
        for name,x,v in [('quota_observed',t.observed,RULE['command_auc']),
                         ('quota_known',t.known,RULE['command_auc']),('forced',t.forced,RULE['command_force_only_auc']),
                         ('rate',t.observed_rate,RULE['fraction_forced']),
                         ('gain',t.observed_gain,t.design_gain),
                         ('gain_detected',t.observed_gain,t.coverage_gain),
                         ('gain_known',t.knownjoint-t.eeg,t.design_gain),
                         ('within_cycle_delta',t.cycle_observedjoint,t.cycle_eeg)]:
            u=stats(x-v,658)
            checks.append(dict(metric=name,observed=x.mean(),forecast=np.mean(v),error=u['mean'],
                    lo=u['lo'],hi=u['hi'],mean_absolute_difference=np.mean(abs(x-v))))
        save(RESULT/'summary.npz',keys=t.columns.to_numpy(dtype=str),values=t.values)
    finish(658,primary)
    tab(658,'diagnostic',checks);tab(658,'coverage',cover);tab(658,'ranking',levels)


if __name__=='__main__':run()
