"""S616-7. Full clock joins with independent verification before score extraction."""
from dataclasses import asdict
import pandas as pd
import numpy as np
from causal_join import align,Interval
from tess_features import prepared,verified,BASE,ROOT,tab,save,hashfile,SEVEN,CHANNELS
from rest_ready import load_head,shift
from multiday_blind import seven
OUT=BASE/'s617forecast'


def joins(d,uncertain=False):
    a=prepared(d)
    r=a[a.eligible&(a.kind=='online')].copy()
    q=a[a.eligible&(a.kind=='quiet')]
    assert len(r)==sum(a.kind=='online') and r.chronology_ok.all()
    # Sensitivity: cover the observed difference to the independently parsed
    # name-clock for this recording. The file-end duration stays unchanged.
    def interval(v):
        margin=abs(v.clock_delta)if uncertain else 0.
        return Interval(v.code,str(d),str(v.person),str(v.day),str(v.session),v.gdf_time,v.end_time,margin)
    result=align(map(interval,q.itertuples()),map(interval,r.itertuples()))
    t=pd.DataFrame(map(asdict,result)).set_index('query').loc[r.code]
    r=r.set_index('code')
    if not uncertain:
        assert (t.same_day==r.before).all()and(t.nominal==r.nominal).all()
        assert (t.nominal_status.eq('future')==r.future_match).all()
        assert (t.history_status!='ambiguous_latest').all()
    t=t.join(r[['d','day','person','s1_pilot','n_kept','gdf_time','end_time']])
    quiet=q.set_index('code')
    for k in ['nominal','history','same_day']:
        t[k+'_gap']=t.gdf_time-t[k].map(quiet.end_time)
    assert (t.history_gap.dropna()>=0).all()
    return t.rename_axis('code').reset_index()


def tables():
    OUT.mkdir(exist_ok=True)
    rows=[];allfiles=[]
    for d in [2,3,4]:
        t=joins(d)
        u=joins(d,True)
        allfiles.append(t)
        assert t.code.equals(u.code)
        for mode in ['all','nonpilot']:
            v=t if mode=='all'else t[t.s1_pilot==0]
            w=u.loc[v.index]
            past=v.nominal_status=='past';future=v.nominal_status=='future'
            both=(v.same_day!='')&(v.nominal!='')
            rows.append(dict(arm=d,mode=mode,people=v.person.nunique(),runs=len(v),n=v.n_kept.sum(),
                nominal=sum(v.nominal!=''),nominal_past=past.sum(),nominal_future=future.sum(),
                same_day=(v.same_day!='').sum(),history=(v.history!='').sum(),
                future_with_history=(future&(v.history!='')).sum(),future_with_zero=(future&(v.history=='')).sum(),
                same_day_only=((v.same_day!='')&(v.nominal=='')).sum(),
                common=both.sum(),common_same=(both&(v.same_day==v.nominal)).sum(),
                different_mapping=(v.same_day!=v.nominal).sum(),
                clock_bounds_changed=((w.same_day!=v.same_day)|(w.history!=v.history)|
                      (w.nominal_status!=v.nominal_status)).sum()))
    z=pd.concat(allfiles,ignore_index=True)
    assert z.code.is_unique and z.n_kept.eq(20).all()
    z.to_csv(OUT/'links.csv',index=False)
    a=pd.DataFrame(rows)
    tab(616,'joining',a)
    print(a[a['mode']=='all'].to_string(index=False),flush=True)
    return z


def build():
    z=tables()
    entries=[]
    for d,g in z.groupby('d'):
        passed=prepared(d)
        registry={r.code:r for r in passed[passed.eligible].itertuples()}
        offsets={}
        for key,r in registry.items():
            if r.kind!='quiet':continue
            v=verified(r);assert list(v['channels'])==CHANNELS
            for lead in [7,14]:
                h=load_head(lead)
                for part in ['start','post']:
                    c=v[part]if lead==14 else seven(v[part],CHANNELS)
                    offsets[(key,lead,part)]=shift(h.raw(c)).mean()
        for r in g.itertuples():
            v=verified(registry[r.code])
            assert list(v['channels'])==CHANNELS
            u={}
            for lead in [7,14]:
                h=load_head(lead)
                for task in ['cue','execution']:
                    c=v[task]if lead==14 else seven(v[task],CHANNELS)
                    u[f'{task}_{lead}']=h.raw(c).mean(0)
                for join in ['nominal','same_day','history']:
                    key=getattr(r,join)
                    for part in ['start','post']:
                        u[f'{join}_{part}_{lead}']=offsets[(key,lead,part)]if key else 0.
            file=OUT/'margins'/(r.code+'.npz')
            save(file,**u)
            entries.append(dict(code=r.code,d=d,n=r.n_kept,sha=hashfile(file)))
    q=pd.DataFrame(entries)
    q.to_csv(OUT/'margins.csv',index=False)
    tab(617,'seal',[dict(arm=d,runs=len(g),trials=g.n.sum(),links=hashfile(OUT/'links.csv'),
        margins=hashfile(OUT/'margins.csv'))for d,g in q.groupby('d')])


if __name__=='__main__':build()
