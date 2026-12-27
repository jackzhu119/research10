"""S505. File-level held-out typed command scoring with stronger individual comparators."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from language_inputs import TAGS
from typing_effects import data,score,OUT as READY
from typing_reconcile import OUT
from marker_inference import direction
from prompt_calibration import calibrate
from prompt_pairs import aligned
from whole_run_inference import auc
from appliance_eeg import idx,interval
from rotation_decomposition import save

REGIMES=['other_people','own_same_mode','own_other_modes']


def eligible(a,pool,regime):
    if regime==REGIMES[0]:return [z for z in pool if z.tag==a.tag and z.person!=a.person]
    if regime in REGIMES[1:]:
        return [z for z in pool if z.person==a.person and z.prompt!=a.prompt
                and (z.tag==a.tag)==(regime==REGIMES[1])]
    raise ValueError('unknown calibration')


def predict(train,a):
    if not train or a.key in {b.key for b in train}:raise ValueError('file held out')
    X=np.concatenate([t.X for t in train])
    Y=np.concatenate([t.Y for t in train])
    w,err=calibrate(X,Y)
    v=direction([t.fit for t in train])
    np.testing.assert_allclose(v,w,rtol=1.e-8,atol=1.e-8)
    s,f=score(a,v)
    manual=np.empty_like(s)
    for j,(m,g)in enumerate(zip(a.mask,f.reshape(10,-1))):
        manual[j]=[np.mean(g[column])for column in m.T]
    np.testing.assert_allclose(s,manual,rtol=1.e-12,atol=1.e-12)
    return s,f,dict(ntrain=len(X),cov_error=err,stack_error=np.max(abs(w-v)),mean_error=np.max(abs(s-manual)))


def run():
    by={tag:data(tag)for tag in TAGS}
    pool=sum(by.values(),[])
    assert len({z.key for z in pool})==66
    OUT.mkdir(exist_ok=True)
    checks=[];rows=[]
    for tag,items in by.items():
        records={}
        with np.load(READY/(tag+'.npz'))as store:
            for p in sorted(set(a.person for a in items)):
                pair=[i for i,a in enumerate(items)if a.person==p]
                assert len(pair)==2
                prior=np.eye(36)[np.stack([u.label for u in items if u.person!=p])].mean(0)
                y=np.stack([items[j].label for j in pair])
                for regime,n in zip(REGIMES,[20,1,2]):
                    predictions=[];evt=[]
                    for j in pair:
                        a=items[j]
                        donor=eligible(a,pool,regime)
                        assert len(donor)==n and len(set(b.key for b in donor))==n
                        s,f,b=predict(donor,a)
                        if regime=='other_people':
                            np.testing.assert_equal(s,store[f'{j}_scores'])
                            np.testing.assert_equal(f,store[f'{j}_event'])
                        predictions.append(s);evt.append(auc(f,a.Y))
                        checks.append(dict(key=a.key,regime=regime,files=n,flash_auc=evt[-1],**b))
                        records[f'{j}_{regime}_scores']=s
                        records[f'{j}_{regime}_event']=f
                    m=aligned(np.stack(predictions),y,prior)
                    assert m['positions']==9 and m['covered']==18
                    rows.append(dict(mode=tag,regime=regime,person=p,flash_auc=np.mean(evt),**m))
        save(OUT/(tag+'.npz'),**records)
    c=pd.DataFrame(checks)
    c.to_csv(OUT/'models.csv',index=False)
    tab(505,'numerics',c.groupby('regime').agg(fits=('key','size'),train_files=('files','max'),
        min_events=('ntrain','min'),max_events=('ntrain','max'),max_cov_error=('cov_error','max'),
        max_stack_error=('stack_error','max'),max_aggregation_error=('mean_error','max')).reset_index())
    v=pd.DataFrame(rows)
    v.to_csv(OUT/'comparisons.csv',index=False)
    metrics=['flash_auc','prior_raw','prior_matched','wave_raw','joint_raw','wave_hit','joint_hit',
             'boost','wave_matched','joint_matched']
    readout=[];effects=[];reversals=[]
    for mode,d in [('all',v),*v.groupby('mode')]:
        groups={s:t.groupby('person')[metrics].mean().sort_index()for s,t in d.groupby('regime')}
        held=groups['other_people']
        I=idx(mode,[0]*len(held),seed=505)
        for s,t in groups.items():
            assert len(t)==11 and t.index.equals(held.index)
            base=dict(mode=mode,regime=s,people=len(t),commands=20*len(d[d.regime==s]))
            reversals.append(dict(**base,below_half=(t.flash_auc<.5).sum(),
                 restored=((t.flash_auc>=.5)&(held.flash_auc<.5)).sum(),lost=((t.flash_auc<.5)&(held.flash_auc>=.5)).sum()))
            for k in metrics:
                x=t[k].to_numpy()
                readout.append(dict(**base,metric=k,**interval(x,I)))
                if s!='other_people'and k not in ['prior_raw','prior_matched','joint_matched']:
                    delta=x-held[k].to_numpy()
                    effects.append(dict(**base,metric=k,vs='other_people',**interval(delta,I)))
    tab(505,'reversals',reversals)
    tab(505,'scores',readout)
    tab(505,'effects',effects)
    r=pd.DataFrame(readout)
    print(r[r['mode']=='all'].pivot(index='metric',columns='regime',values='estimate').round(5))
    print(r[(r['mode']=='all')&(r.metric=='boost')].round(5).to_string(index=False))
    print(pd.DataFrame(reversals).head(3).to_string(index=False))


if __name__=='__main__':run()
