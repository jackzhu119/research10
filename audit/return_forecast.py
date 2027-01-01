"""S739: two evaluations with the identical earlier personal decision rule.

The local receiver never fits the risk coefficients or uses either set of
assessment labels for a quiet prediction. Inherited data are not fresh
blind cohorts. Prediction receipts protect only against later changes.
"""
import sys
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from power_state import Fitted,HEADS
from return_source import LEE,SHU,SHIN,GROUPS,triples,name,summary,save,digest,target
import paired_risk as prior
import digital_lock as frozen
import prefix_forecast as prefix
from quiet_risk import ErrorCurve

OUT=BASE/'s739forecast'


def curve(g):
    if g==SHIN:
        t=pd.read_csv(ROOT/'results/S703/models.csv')
        t=t[t['head']==t.stream].rename(columns={'prior_left':'side_left','prior_right':'side_right'})
        assert set(t.training)=={103}
    else:
        t=pd.read_csv(ROOT/'results/S682/models.csv')
        t=t[(t.panel==g)&(t.route=='raw')]
        assert set(t.sources)=={LEE if g==SHU else SHU}
        assert set(t.training)=={53 if g==SHU else 50}
    assert tuple(t['head'])==HEADS
    return [ErrorCurve(v.left,v.right,v.slope)for v in t.itertuples()],t[['side_left','side_right']].values


def path(g):
    return OUT/(g+'.npz')


def three(g):
    frozen.seal_check(g)
    ref=prior.load(prior.SIGNALS,g)
    seq=prior.study(g)
    assert tuple(ref['models'])==HEADS
    for a,b,c in triples(g):
        assert (a,c)in frozen.roster(g)
        t=frozen.subject(a);s=frozen.subject(c)
        with np.load(name(b))as f:q=f['quiet'];x=f['task']
        with np.load(frozen.REST/(c+'.npz'))as f:r=f['native']
        j=seq.index(c)
        u,v=ref['offset'][j:j+2]
        yield (t['x'],target(a),t['quiet']),[(q,x),(r,s['x'])],[(1,ref['quiet'][j],ref['tasks'][:,u:v],None)]


def shin():
    prefix.verify()
    assert prefix.receipt(prefix.OUT)==pd.read_csv(ROOT/'results/S703/seal.csv').iloc[0].to_dict()
    for i in prefix.IDS:
        t=prefix.read(i)
        with np.load(prefix.name(prefix.OUT,i))as f:
            assert tuple(f['heads'])==HEADS
            prev=[(j,f['quiet'][j],f['task'][j],f['risk'][j,:,0,:])for j in (0,1)]
        yield (t['task'][0],t['train'],t['one'][0]),[(t['two'][j],t['task'][j])for j in (1,2)],prev


def forecast(g):
    mapper,side=curve(g)
    scores=[];qs=[];risks=[];lengths=[];error=0.;matched=0;pred_error=0.
    for train,checks,prior_runs in (shin()if g==SHIN else three(g)):
        models=[Fitted(*train,h)for h in HEADS]
        q=np.stack([[m.score(c)for m in models]for c,_ in checks])
        assert q.shape==(2,2,10)and np.isfinite(q).all()
        risk=np.stack([[m.predict(z>0)for z,m in zip(row,mapper)]for row in q])
        t=[np.stack([m.score(x)for m in models])for _,x in checks]
        assert all(np.isfinite(a).all()for a in t)
        for j,a,b,p in prior_runs:
            for v,w in ((a,q[j]),(b,t[j])):
                np.testing.assert_allclose(v,w,atol=1e-8,rtol=0)
                np.testing.assert_array_equal(v>0,w>0)
                error=max(error,float(abs(v-w).max()));matched+=v.size
            if p is not None:
                # S703 used full precision. Here the already archived
                # table coefficients have twelve significant digits.
                np.testing.assert_allclose(p,risk[j],atol=2e-11,rtol=0)
                pred_error=max(pred_error,float(abs(p-risk[j]).max()))
        qs.append(q);risks.append(risk);scores.extend(t)
        lengths.append([x.shape[-1]for x in t])
    assert len(qs)=={SHU:41,LEE:53,SHIN:29}[g]
    counts=np.array(lengths)
    save(path(g),quiet=np.stack(qs),task=np.concatenate(scores,axis=1),n=counts,
        risk=np.stack(risks),donor=side,heads=HEADS)
    return dict(panel=g,people=len(qs),earlier=int(counts[:,0].sum()),later=int(counts[:,1].sum()),
                checks=len(qs)*2,predictions=len(qs)*8,reverified=matched,decision_changes=0,
                max_margin_error=error,max_shin_rounding=pred_error,**digest([path(g)]))


def verify():
    t=pd.read_csv(ROOT/'results/S739/seal.csv').set_index('panel')
    for g in GROUPS:
        assert digest([path(g)])==t.loc[g,['files','size','sha256']].to_dict()


def freeze():
    prior.verify()
    ref=pd.read_csv(ROOT/'results/S739/inputs.csv').set_index('panel')
    for g in (SHU,LEE):
        z=summary(g)
        for k in ('files','size','sha256','events','bytes_checked'):assert z[k]==ref.loc[g,k]
    a=[forecast(g)for g in GROUPS]
    tab(739,'seal',a)
    verify()
    print(pd.DataFrame(a).drop(columns='sha256').to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:verify()
