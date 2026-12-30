"""S682-683. Two cue-conditional predictions per person. The held study
supplies only quiet counts to the curve. Every fitted curve is expressed
in published aggregate coefficients. Previous data and results are known.
"""
from collections import defaultdict
import numpy as np,pandas as pd
from scipy.special import expit
import digital_lock as prior
import external_bits as ext
from quiet_risk import ErrorCurve,disagreement,rates
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest

PANEL=['OpenBMI','WBCIC_2C']
MDM=list(ext.SOURCES)
RAW=BASE/'s682risk'
AFTER=BASE/'s683risk'
MODELS=['curve','side','fraction','chance','common']


def study(g):
    if g in PANEL:return [k for a,k in prior.roster(g)]
    return ext.SOURCES[g]


def labels(g,k):
    if g in PANEL:return prior.target(k)
    return ext.verified(k,True)['y'].astype(int)


def confirm_sources():
    for g in PANEL:
        prior.seal_check(g)
        t=pd.read_csv(ROOT/'results/S675/seal.csv').set_index('panel').loc[g]
        meta=prior.aggregate(prior.artifacts(g,675))
        assert t[list(meta)].to_dict()==meta
    for g in MDM:
        for n,p in [(678,ext.OUT),(650,ext.PRIOR)]:
            t=pd.read_csv(ROOT/f'results/S{n}/seal.csv').set_index('panel'if n==678 else'dataset').loc[g]
            meta=ext.aggregate(ext.files(p,g))
            assert t[list(meta)].to_dict()==meta


def personal(g):
    for a,k in prior.roster(g):
        old=prior.subject(a);new=prior.subject(k)
        with np.load(prior.REST/(k+'.npz'))as z:window=z['native']
        with np.load(prior.NOM/(k+'.npz'))as z:bits=z['bits'];v=z['task']
        with np.load(prior.FORECAST/(k+'.npz'))as z:
            ref=z['raw'];names=z['models']
            np.testing.assert_array_equal(names,['raw','translated','aligned'])
        for j,kind in enumerate(prior.HEADS):
            head=prior.Fitted(old['x'],prior.target(a),old['quiet'],kind)
            quiet=head.score(window)
            np.testing.assert_array_equal(bits[j],quiet>0)
            q=new['quiet']
            delta=(head.score(q).sum()-head.anchor.sum())/52.
            other=[quiet,quiet-delta,head.align(q,window)]
            task=head.score(new['x'])
            expected=np.array([task,task-delta,head.align(q,new['x'])])
            np.testing.assert_allclose(task,v[j],atol=1e-9,rtol=0)
            np.testing.assert_allclose(expected,ref[j],atol=1e-9,rtol=0)
            np.testing.assert_array_equal(expected>0,ref[j]>0)
            for m,u,p in zip(names,other,ref[j]):
                assert len(u)==10
                yield g,kind,str(m),k,u>0,p>0


def population(g):
    h=ext.load_head(7)
    for k in study(g):
        with np.load(ext.OUT/(k+'.npz'))as a:
            bits=a['bits'];task=a['output']
        with np.load(ext.PRIOR/(k+'.npz'))as a:fixed=a['intact']
        r=ext.verified(k)
        q,t=[h.raw(ext.measured(r[part],ext.subset(ext.FULL,ext.MOTOR))).mean(0)for part in ['rest','task']]
        delta=q.sum()/52.
        np.testing.assert_array_equal(q>0,bits)
        np.testing.assert_array_equal(t>0,task)
        np.testing.assert_array_equal(t-delta>0,fixed>0)
        np.testing.assert_allclose(t-delta,fixed,atol=1e-9,rtol=0)
        assert len(bits)==20
        yield g,'mdm','raw',k,bits,task
        yield g,'mdm','translated',k,q-delta>0,fixed>0


def path(g,kind,m,k):
    folder=RAW if m=='raw'else AFTER
    return folder/f'{g}-{kind}-{m}-{k}.npz'


def combos():
    for g in PANEL+MDM:
        for h in (['mdm']if g in MDM else prior.HEADS):
            for m in (['raw','translated']if g in MDM else ['raw','translated','aligned']):
                yield g,h,m


def donors(g):
    return [v for v in (MDM if g in MDM else PANEL)if v!=g]


def fit(source):
    # Only foreign people can contribute error labels to these coefficients.
    q=np.stack([a[0]for a in source])
    e=np.stack([a[1]for a in source])
    c=ErrorCurve.fit(q,e)
    b=ErrorCurve.fit(q,e,False)
    ref=e.mean(0)
    x=2*np.stack([disagreement(t)for t in q])-1
    for head,side in [(c,True),(b,False)]:
        p=expit(np.array([head.left,head.right])+head.slope*x)
        np.testing.assert_allclose(p,[head.predict(t)for t in q],rtol=0,atol=1e-14)
        np.testing.assert_allclose((p-e).sum(0 if side else None),0.,rtol=0,atol=1e-9)
        assert abs(((p-e)*x).sum())<1e-9
    return c,ref,b


def predict(inputs,quiet):
    c,ref,b=inputs
    return np.stack([c.predict(quiet),ref,disagreement(quiet),np.full(2,.5),b.predict(quiet)])


def seal(g,h,m):
    files=[path(g,h,m,k)for k in study(g)]
    assert len(files)==len(set(files))
    return digest(files)


def check():
    for n in [682,683]:
        d=pd.read_csv(ROOT/f'results/S{n}/seal.csv')
        for a in d.itertuples():
            w=seal(a.panel,a.head,a.route)
            assert w=={j:getattr(a,j)for j in w}


def main():
    confirm_sources()
    bystudy=defaultdict(dict)
    for g in PANEL+MDM:
        for v,h,m,k,q,p in (personal(g)if g in PANEL else population(g)):
            assert v==g and k not in bystudy[g,h,m]
            bystudy[g,h,m][k]=(q,p)
    assert set(bystudy)==set(combos())
    locked=defaultdict(list);weights=defaultdict(list)
    for g,h,m in combos():
        n=682 if m=='raw'else 683
        d=donors(g)
        assert not set(d)&{g}
        s={k:(u,q,p)for u in d for k,(q,p)in bystudy[u,h,m].items()}
        assert len(s)==sum(len(study(u))for u in d)
        assert set(study(g)).isdisjoint(s)
        fitted=fit([(q,rates(labels(u,k),p))for k,(u,q,p)in s.items()])
        c,ref,b=fitted
        meta=dict(panel=g,head=h,route=m,sources='+'.join(d),training=len(s))
        weights[n].append(dict(**meta,left=c.left,right=c.right,slope=c.slope,side_left=ref[0],side_right=ref[1],
                             common_intercept=b.left,common_slope=b.slope))
        for k,(q,p)in bystudy[g,h,m].items():
            # No actual cue or task signal in this call.
            forecast=predict(fitted,q)
            assert forecast.shape==(5,2)
            save(path(g,h,m,k),quiet=q,predictions=forecast,models=MODELS,task=p)
        locked[n].append(dict(**meta,**seal(g,h,m)))
    for n in [682,683]:
        tab(n,'models',weights[n])
        tab(n,'seal',locked[n])
    check()
    print('Checks complete',[(k,len(v),sum(r['files']for r in v))for k,v in sorted(locked.items())])


if __name__=='__main__':main()
