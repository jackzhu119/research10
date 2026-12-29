"""S609-611. Freeze same-day and past-only scores without reading hand, response or terminal trace arrays."""
from functools import lru_cache
from hashlib import sha256
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tess_features import prepared,verified,CHECK,BASE,ROOT,tab,CHANNELS,SEVEN,save,hashfile
from rest_mdm import (measured,subset,score,interpolate,normalize,shift)
from rest_ready import load_head
from bipolar_seal import infer
from mi_replay import Replay

OUT=BASE/'s609blind'


def select(d):
    w=prepared(d)
    a=w[w.eligible&(w.kind=='online')].copy()
    assert a.n_kept.gt(0).all()
    if not a.chronology_ok.all():
        raise ValueError('Adjudicate clocks before operating')
    a=a.sort_values(['person','gdf_time'])
    if d>1:a=a[a.ready_rest]
    return a


def seven(a,ch):
    if ch==SEVEN:return a
    if ch!=CHANNELS:raise ValueError('Wrong electrode set')
    return measured(a,subset(ch,SEVEN))


def per_day(d):
    a=select(d)
    for (person,day),rows in a.groupby(['person','day'],sort=True):
        r=rows.sort_values('gdf_time')
        assert len(set(r.before))==1 and len(set(r.sites))==1
        assert len(r)>=1 and r.payload.is_unique
        yield person,day,r


def mask_scores(head,teacher,c,bias,reference):
    """First all commands, then missing signals only. Simulate same history on splines."""
    assert reference.shape==(20,6,6)
    model=Replay.prepare(head,reference,reference) # supplies loss state; bias replaced below
    primal=head.raw(reference)
    personal=[];splines=[]
    for i,site in enumerate(SEVEN):
        active=model.activate(site)
        p=subset(SEVEN,active.names)
        actual=measured(c,p)
        zero_delta=active.bias-model.bias
        new=active.scores(actual)+(model.bias-bias)[:,None]
        personal.append(new.mean(0))
        q=interpolate(i,'spline')
        predict=head.raw(measured(actual,q))
        old=head.raw(measured(measured(reference,p),q))
        splines.append((predict-(old-primal).mean(1)[:,None]-bias[:,None]).mean(0))
        np.testing.assert_allclose((active.scores(measured(reference,p))-primal).mean(1),-model.bias,atol=2.e-10)
        assert zero_delta.shape==(5,)
    np.testing.assert_allclose((head.raw(c)-bias[:,None]).mean(0),teacher,atol=1.e-11)
    return np.stack([personal,splines])


def single(d,r,previous):
    key='d%d-%04d'%(d,r.iloc[0].j)
    files=[verified(q)for q in r.itertuples()]
    channels=list(files[0]['channels'])
    assert all(list(q['channels'])==channels for q in files)
    assert channels==SEVEN or channels==CHANNELS
    inputs={k:np.concatenate([op[k]for op in files])for k in ('execution','cue')}
    assert len(inputs['cue'])==r.n_kept.sum()
    info=dict(code=key,d=d,person=int(r.person.iloc[0]),day=int(r.day.iloc[0]),runs=len(r),
            n=int(r.n_kept.sum()),first_time=float(r.gdf_time.min()),last_time=float(r.end_time.max()),
            pilot=int(r.s1_pilot.max()),records=' '.join(r.code),
            previous=''if previous is None else previous['code'])
    q7=None
    if d>1:
        a=prepared(d)
        b=a[a.code==r.before.iloc[0]]
        assert len(b)==1 and b.person.iloc[0]==info['person'] and b.day.iloc[0]==info['day']
        assert b.end_time.iloc[0]<=info['first_time']
        quiet=verified(next(b.itertuples()))
        assert channels==list(quiet['channels'])
        q7=seven(quiet['post'],channels)
        info['quiet']=b.code.iloc[0]
    c=seven(inputs['execution'],channels)
    h=load_head(7)
    bias=shift(h.raw(q7))if q7 is not None else np.zeros(5)
    u={k+'_7':h.raw(seven(a,channels)).mean(0)for k,a in inputs.items()}
    if d>1:
        for k in ('start','post'):
            u[k+'_7']=shift(h.raw(seven(quiet[k],channels))).mean()
        if channels==CHANNELS:
            w=load_head(14)
            for k in ('start','post'):u[k+'_14']=shift(w.raw(quiet[k])).mean()
            for k,a in inputs.items():u[k+'_14']=w.raw(a).mean(0)
    else:assert bias.sum()==0
    teacher=u['execution_7']-bias.mean()
    # Six-channel direct MDM; opposing site order in the subset enumeration.
    z=infer(inputs['execution'],quiet['post'] if d>1 else None,channels)
    control=z['ready'if d>1 else 'zero'][1]
    np.testing.assert_allclose(teacher,control[0],atol=1.e-9)
    u['refit']=control[1:8][::-1].copy()
    u.update({'bipolar_'+k:a for k,a in z.items()})
    if len(c)>=20:
        u['today']=mask_scores(h,teacher,c,bias,c[:20])
    if d>1:u['quiet_pair']=mask_scores(h,teacher,c,bias,q7)
    if d==1 and previous is not None:
        assert previous['time']<info['first_time']
        u['past_pair']=mask_scores(h,teacher,c,bias,previous['q'])
    assert all(np.isfinite(t).all()for t in u.values())
    f=OUT/f'd{d}'/(key+'.npz')
    save(f,**u)
    info['sha256']=hashfile(f)
    next_day=dict(code=key,q=c[:20].copy(),time=info['last_time'])if len(c)>=20 else previous
    return info,next_day


def seal(d):
    rows=[];earlier={}
    for person,day,r in per_day(d):
        a,prev=single(d,r,earlier.get(person))
        rows.append(a);earlier[person]=prev
    t=pd.DataFrame(rows)
    t.to_csv(OUT/f'd{d}.csv',index=False)
    out=[]
    for pilot,z in t.groupby('pilot'):
        q=sha256(''.join(z.sha256).encode()).hexdigest()
        out.append(dict(archive=d,pilot=pilot,people=z.person.nunique(),visits=len(z),runs=z.runs.sum(),trials=z.n.sum(),
            after_first=int((z.previous!='').sum()),seal=q,table=hashfile(OUT/f'd{d}.csv')))
    tab(610 if d==1 else 609,'seal'+str(d),out)
    print(pd.DataFrame(out).iloc[:,:7].to_string(index=False),flush=True)


def sealed(d,include_pilot=False):
    p=OUT/f'd{d}.csv'
    checks=pd.read_csv(ROOT/f"results/S{610 if d==1 else 609}/seal{d}.csv")
    assert set(checks.table)=={hashfile(p)}
    roster=pd.read_csv(p,keep_default_na=False)
    for row in roster.itertuples():
        if row.pilot and not include_pilot:continue
        f=OUT/f'd{d}'/(row.code+'.npz')
        if hashfile(f)!=row.sha256:raise ValueError('Score file changed')
        with np.load(f)as z:yield row,{k:z[k]for k in z.files}


if __name__=='__main__':
    for d in sys.argv[1:]:seal(int(d))
