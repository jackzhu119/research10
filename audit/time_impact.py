"""S617. Same exact trial, fixed causal decoder, two calibration joins.
The future comparison is intentionally inadmissible as a deployment policy.
"""
import numpy as np
import pandas as pd
from time_links import OUT,hashfile,BASE,ROOT,tab
from tess_features import CHECK
from multiday_blind import sealed
from rest_compare import assess,auc,true_metrics
FOLDER=BASE/'s617readout'


def check():
    info=pd.read_csv(ROOT/'results/S617/seal.csv')
    assert set(info.links)=={hashfile(OUT/'links.csv')}
    assert set(info.margins)=={hashfile(OUT/'margins.csv')}
    items=pd.read_csv(OUT/'links.csv',keep_default_na=False).merge(pd.read_csv(OUT/'margins.csv'),
          on=['code','d'],validate='one_to_one')
    assert len(items)==info.runs.sum()==295 and (items.n==items.n_kept).all()
    return items


def measures(y,v,old):
    d=true_metrics(y,v,old)
    d.update(rank=auc(y,v),flips=1-d['agree'],changed=int(np.sum((v>0)!=(old>0))))
    return d


def replay():
    t=check()
    compare={}
    for d in [2,3,4]:
        for r,u in sealed(d,True):
            for j,code in enumerate(r.records.split()):compare[code]=(j,u)
    assert len(compare)==163
    out=[]
    for r in t.itertuples():
        file=OUT/'margins'/(r.code+'.npz')
        assert hashfile(file)==r.sha
        with np.load(file)as w:h={k:w[k]for k in w.files}
        with np.load(CHECK/f'd{r.d}'/(r.code+'.npz'))as z:
            y=z['y'].astype(int)
            short=(z['end']-z['execution']<512).sum()
            assert (z['execution']-z['cue']>=512).all()
        assert len(y)==20 and 0<y.sum()<20
        assert (r.code in compare)==bool(r.same_day)
        if r.same_day:
            before=compare[r.code]
            j,w=before
            for q in (7,14):
                for k in ['execution','cue']:
                    np.testing.assert_allclose(w[f'{k}_{q}'][20*j:20*(j+1)],h[f'{k}_{q}'],atol=2.e-12)
                for k in ['start','post']:
                    np.testing.assert_allclose(w[f'{k}_{q}'],h[f'same_day_{k}_{q}'],atol=2.e-12)
        for n in [14,7]:
            for phase in ['execution','cue']:
                v=h[f'{phase}_{n}']
                rank=auc(y,v)
                for offset in ['post','start']:
                    a={m:float(h[f'{m}_{offset}_{n}'])for m in ['nominal','history','same_day']}
                    a['zero']=0.
                    for method,reference in [('nominal','history'),('nominal','zero'),('history','zero'),('same_day','zero')]:
                        new=v-a[method];old=v-a[reference]
                        first=measures(y,new,old);base=measures(y,old,old)
                        np.testing.assert_allclose([rank,rank],[first['rank'],base['rank']],atol=2.e-13)
                        alt=true_metrics(1-y,new,old)
                        b=true_metrics(1-y,old,old)
                        for f in ['gap','agree']:np.testing.assert_allclose(first[f],alt[f],atol=1.e-13)
                        for f in ['ba','accuracy']:np.testing.assert_allclose(first[f]+alt[f],1.,atol=1.e-13)
                        for obj,flipped in [(first,alt),(base,b)]:
                            for f in ['ba','lower','accuracy','corrected','broken']:obj[f+'_course']=flipped[f]
                        out.append(dict(archive=r.d,i=r.person,code=r.code,day=r.day,pilot=r.s1_pilot,
                            status=r.nominal_status,has_history=bool(r.history),has_same=bool(r.same_day),
                            trials=len(y),early=short if phase=='execution'else 0,sites=n,phase=phase,offset=offset,
                            method=method,reference=reference,shift=a[method],reference_shift=a[reference],
                            lead_hours=-float(r.nominal_gap)/3600 if r.nominal_gap!=''else np.nan,
                            **first,
                            **{'delta_'+k:first[k]-base[k]for k in first.keys()}))
    s=pd.DataFrame(out)
    FOLDER.mkdir(exist_ok=True)
    s.to_csv(FOLDER/'runs.csv',index=False)


def assess_cases():
    r=pd.read_csv(FOLDER/'runs.csv')
    f=r.status=='future';p=r.status=='past'
    masks={'future':f,'future_prev':f&r.has_history,'future_zero':f&~r.has_history,'nominal_matches':p|f,
          'common':p,'same_day':r.has_same,'same_day_omitted':r.has_same&~p,'all':np.ones(len(r),bool)}
    results=[];coverage=[];levels=[]
    groups=['sites','phase','offset','method','reference']
    metrics=['flips','delta_ba','delta_ba_course','delta_gap','delta_lower','delta_lower_course',
             'delta_accuracy','delta_accuracy_course','corrected','broken','delta_rank']
    cols=['ba','ba_course','lower','lower_course','gap','accuracy','rank','flips','corrected','broken']
    for pilot in [True,False]:
        for label,mask in masks.items():
            part=r[mask&((r.pilot==0)|pilot)]
            for key,v in part.groupby(groups):
                site,phase,offset,method,ref=key
                if label.startswith('same_day')and method!='same_day':continue
                if label.startswith('future')and method=='same_day':continue
                if label in ('common','nominal_matches')and method!='nominal':continue
                info=dict(population='all'if pilot else 'nonpilot',panel=label,**dict(zip(groups,key)))
                assert v.code.is_unique
                a=v.groupby(['i','day'])[sorted(set(cols+metrics))].mean().groupby('i').mean()
                counts=dict(**info,days=len(v[['i','day']].drop_duplicates()),runs=len(v),
                    trials=v.trials.sum(),early=v.early.sum(),changes=v.changed.sum(),runs_changed=(v.changed>0).sum(),
                    min_end_lead_hours=v.lead_hours.min(),max_end_lead_hours=v.lead_hours.max())
                coverage.append(dict(**counts,n=len(a)))
                levels.append(dict(**info,n=len(a),**a[cols].mean().to_dict()))
                if method=='nominal'and label.startswith('future')or label=='all':
                    for k in metrics:
                        results.append(dict(**info,metric=k,**assess(a[k].values,617)))
    q=pd.DataFrame(results)
    c=pd.DataFrame(coverage)
    tab(617,'coverage',c);tab(617,'levels',levels);tab(617,'impact',q)
    keep=q[(q.panel=='future')&(q.phase=='execution')&(q.sites==14)&(q.method=='nominal')&
           (q.offset=='post')&(q.reference=='history')].copy()
    tab(617,'future',keep)
    print(keep[keep.population=='all'][['metric','n','mean','lo','hi','better','worse','tied']].round(5).to_string(index=False))
    print(c[(c.population=='all')&(c.panel.str.startswith('future'))&(c.sites==14)&(c.phase=='execution')&
          (c.offset=='post')&(c.method=='nominal')&(c.reference=='history')].to_string(index=False))


if __name__=='__main__':replay();assess_cases()
