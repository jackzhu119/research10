"""S523. Exact predecessor substitution and rank protection for fixed BCI-FIT forecasts."""
from itertools import product
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from fit_forecasts import load,OUT as PRE
from feedback_scores import paired,BY
from fit_clinical_score import personmean
from invariant_auc import evaluate
from typing_packets import digest
from script_transfer import adjust
from appliance_eeg import idx,interval

OUT=BASE/'s523out'
KEYS=['history','same','same_joint','past','past_joint']


def substitute(u,sets,prev,cur):
    """Return the actual predecessor first, then all same-run alternatives."""
    if prev not in sets or cur not in sets or cur==prev:raise ValueError('wrong index')
    if len(u)!=14 or len(sets[cur])!=14:raise ValueError('14 items required')
    ix=[prev]+[i for i in sets if i!=prev and i!=cur]
    return np.stack([np.isin(u,sets[i])for i in ix]).astype(float)


def auc(z,y):
    if y.sum()!=1 or not np.isfinite(z).all():raise ValueError('invalid packet')
    d=z[...,y]-z[...,~y]
    return ((d>0)+.5*(d==0)).mean(-1)


def collect(r):
    f=r.file
    t=load('clock',f)
    x=load('display',f)['code'].astype(int)
    target=load('answers',f)['target']
    g=t['group']
    with np.load(PRE/'pred'/f'{f:03d}.npz')as a:z=dict(a)
    idxs=np.r_[0,1+np.flatnonzero(np.diff(g)),len(g)]
    views={j:x[a:b]for j,(a,b)in enumerate(zip(idxs,idxs[1:]))if b-a==14}
    rows=[];allq=[]
    for j,(a,b)in enumerate(zip(idxs,idxs[1:])):
        y=target[a:b]
        if not y.any():continue
        assert y.sum()==1 and t['valid'][:b].all()
        if r.phase=='copy':
            allq.append((y,x[a:b],{k:z[k][a:b]for k in KEYS}))
        if j not in views or j-1 not in views or len(views)<3:continue
        h=substitute(x[a:b],views,j-1,j)
        np.testing.assert_array_equal(h[0],z['history'][a:b])
        s=auc(h,y)
        row=dict(**{v:getattr(r,v)for v in BY},phase=r.phase,file=f,inquiry=j,alternatives=len(h)-1,
                 history=s[0],alt_history=s[1:].mean())
        if r.phase=='copy':
            for model in ['same','past']:
                v=z[model][a:b]
                q=v[None,:]+z['beta']*h
                np.testing.assert_array_equal(q[0],z[model+'_joint'][a:b])
                score=auc(q,y)
                row[model]=auc(v,y)
                row[model+'_joint']=score[0]
                row['alt_'+model+'_joint']=score[1:].mean()
        rows.append(row)
    return rows,allq


def evaluate_states(packets):
    rows=[]
    for (person,mode),part in packets.items():
        for family in ['membership','identity_and_membership']:
            joint=family!='membership'
            q=[(y,(x+28*z['history'])if joint else z['history'],z)for y,x,z in part]
            _,_,metrics=evaluate(q,{i:i//28 if joint else i for i in range(56)})
            for name,v in metrics.items():
                scores=v['auc']
                if v['mass']>0:
                    if name in ['protected','equal_levels']:
                        for k in ['past','same']:
                            assert abs(scores[k+'_joint']-scores[k])<1.e-12
                    if name!='original':assert abs(scores['history']-.5)<1.e-12
                rows.append(dict(person=person,mode=mode,state=family,method=name,
                             mass=v['mass'],covered=v['covered'],pairs=v['pairs'],packets=len(part),**scores))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'levels.csv',index=False)
    original=pd.read_csv(ROOT/'results/S517/estimates.csv')
    out=[]
    for (family,method),q in t.groupby(['state','method']):
        for mode,s in [('both',q),*q.groupby('mode')]:
            assert not s[KEYS].isna().any().any()
            x=personmean(s,['mass']+KEYS)
            v=x.mean()
            if method=='original':
                ref=original[(original['mode']==mode)&original.scope.eq('copy')].set_index('metric')
                np.testing.assert_allclose(v[KEYS],ref.loc[KEYS].estimate,rtol=0,atol=1.e-11)
            out.append(dict(state=family,method=method,mode=mode,people=len(x),layouts=len(s),
                      packets=s.packets.sum(),covered=s.covered.sum(),pairs=s.pairs.sum(),**v.to_dict()))
    tab(523,'levels',out);return pd.DataFrame(out)


def summarize(d):
    assert d.phase.eq('copy').sum()<=5620
    # Companion calibration estimate on the same visit, person, cap and layout.
    keep=d.groupby(BY).phase.transform('nunique').eq(2)
    out=[]
    for phase,t in [('copy',d[d.phase.eq('copy')]),('cal',d[d.phase.eq('cal')&keep])]:
        for mode,g in [('both',t),*t.groupby('mode')]:
            keys=['history']+(['past_joint','same_joint']if phase=='copy'else [])
            for name in keys:
                base=name.removesuffix('_joint')
                a=personmean(g,[name,'alt_'+name]+([base]if base!=name else []))
                delta=(a[name]-a['alt_'+name]).to_numpy()
                signs=np.array(list(product((-1,1),repeat=len(a))))
                p=np.mean(np.abs(signs@delta)>=abs(delta.sum())-1e-12)
                I=idx(mode,[0]*len(a),seed=523)
                out.append(dict(phase=phase,mode=mode,model=name,people=len(a),files=g.file.nunique(),
                        inquiries=len(g),alternatives=g.alternatives.sum(),baseline=a[base].mean()if name!=base else .5,
                        actual=a[name].mean(),alternative=a['alt_'+name].mean(),**interval(delta,I),
                        positive=(delta>1.e-12).sum(),negative=(delta< -1.e-12).sum(),signflip=p))
    main=[r for r in out if r['phase']=='copy'and r['mode']=='both']
    for r,p in zip(main,adjust([v['signflip']for v in main])):r['holm']=p
    tab(523,'alternative',out)
    return pd.DataFrame(out)


def run():
    assert digest(list((PRE/'pred').glob('*.npz')))==pd.read_csv(ROOT/'results/S517/seal.csv').iloc[0].to_dict()
    OUT.mkdir(exist_ok=True)
    groups={};rows=[]
    for r in paired().itertuples():
        a,b=collect(r)
        if b:groups.setdefault((r.person,r.mode),[]).extend(b)
        rows.extend(a)
    assert sum(map(len,groups.values()))==5620
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'predecessors.csv.gz',index=False)
    x=summarize(d);print(x[x['mode']=='both'].round(6).to_string(index=False),flush=True)
    b=evaluate_states(groups)
    print(b[b['mode']=='both'].round(6).to_string(index=False))


if __name__=='__main__':run()
