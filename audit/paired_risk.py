"""S700/701: Two pre-existing decoders, their own and cross-calibrated inputs.
All destination predictions and single-session choices sealed before assessment.
"""
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from quiet_transfer import prior,ext,check,confirm_sources,PANEL,MDM,study,labels,path,donors
from quiet_risk import ErrorCurve,rates
from rotation_decomposition import save
from typing_packets import digest

PANELS=PANEL+MDM
SIGNALS=BASE/'s700read'
RISK=BASE/'s700risk'
CHOOSE=BASE/'s701choose'


def heads(g):
    return ['tangent','csp']if g in PANEL else['mdm7','mdm14']


def file(d,g):
    return d/(g+'.npz')


def seal(folder):
    return digest([file(folder,g)for g in PANELS])


def load(folder,g):
    with np.load(file(folder,g))as a:return dict(a)


def subject(g,k):
    if g in PANEL:
        old={v:u for u,v in prior.roster(g)}[k]
        t=prior.subject(old);obs=prior.subject(k)
        with np.load(prior.REST/(k+'.npz'))as z:q=z['native']
        for h in heads(g):
            classifier=prior.Fitted(t['x'],prior.target(old),t['quiet'],h)
            yield classifier.score(q),classifier.score(obs['x'])
    else:
        raw=ext.verified(k)
        assert np.array_equal(raw['ordinal'],np.arange(1,len(raw['task'])+1))
        for n in (7,14):
            h=ext.load_head(n)
            def score(v):
                r=raw[v]
                if n==7:r=ext.measured(r,ext.subset(ext.FULL,ext.MOTOR))
                return h.raw(r).mean(0)
            yield score('rest'),score('task')


def archive(g):
    quiet=[];tasks=[];offset=[0]
    for k in study(g):
        a=tuple(subject(g,k))
        assert len(a)==2
        z,x=map(np.stack,zip(*a))
        assert z.shape==(2,10 if g in PANEL else 20)
        assert np.isfinite(z).all()and np.isfinite(x).all()
        ref=['tangent','csp']if g in PANEL else['mdm']
        for j,h in enumerate(ref):
            with np.load(path(g,h,'raw',k))as f:
                np.testing.assert_array_equal(f['quiet'],z[j]>0)
                np.testing.assert_array_equal(f['task'],x[j]>0)
        quiet.append(z);tasks.append(x);offset.append(offset[-1]+x.shape[1])
    save(file(SIGNALS,g),quiet=np.stack(quiet),tasks=np.concatenate(tasks,axis=1),
         offset=offset,models=heads(g))
    return dict(panel=g,people=len(quiet),events=offset[-1],seconds=20,
                quiet_predictions=int(np.stack(quiet).size),task_predictions=offset[-1]*2,
                model1=heads(g)[0],model2=heads(g)[1],matched_prior_heads=len(ref))


def reference(g):
    """Error rates of the two deployed decoders by true requested cue."""
    a=load(SIGNALS,g)
    assert a['models'].tolist()==heads(g)
    truth=[];first_wrong=[];observed=[];first_side=[]
    for k,l,r in zip(study(g),a['offset'][:-1],a['offset'][1:]):
        v=a['tasks'][:,l:r]>0
        y=labels(g,k)
        assert v.shape==(2,len(y))and set(y)=={0,1}
        e=np.stack([rates(y,b)for b in v])
        truth.append(e);first_wrong.append((v[:,0]!=y[0]).astype(int))
        first_side.append(int(y[0]))
        observed.append((v!=y[None,:]).mean(1))
    q=a['quiet']>0
    assert len(truth)==len(q)==len(study(g))
    return q,np.stack(truth),np.stack(first_wrong),np.array(first_side),np.stack(observed)


def source(g):
    assert all(set(study(g)).isdisjoint(study(v))and v!=g for v in donors(g))
    return [reference(v)[:2]for v in donors(g)]


def run(g):
    q=load(SIGNALS,g)['quiet']>0
    train=source(g)
    x,e=[np.concatenate(r)for r in zip(*train)]
    rows=[];v=np.empty((len(q),2,2,2));coeff=np.zeros((2,2,3))
    for j,h in enumerate(heads(g)):
        for a in range(2):
            stream=a^j
            c=ErrorCurve.fit(x[:,stream],e[:,j])
            coeff[j,a]=c.left,c.right,c.slope
            v[:,j,a]=[c.predict(r)for r in q[:,stream]]
            rows.append(dict(panel=g,target=h,input=heads(g)[stream],mode=['own','cross'][a],donors=len(x),
                  left=c.left,right=c.right,slope=c.slope))
    for i,k in enumerate(study(g)):
        ref=['tangent','csp']if g in PANEL else['mdm']
        for j,h in enumerate(ref):
            with np.load(path(g,h,'raw',k))as f:
                np.testing.assert_allclose(f['predictions'][0],v[i,j,0],rtol=0,atol=1.e-12)
    save(file(RISK,g),prob=v,coeff=coeff)
    # Argmin resolves an exact tie in favour of index 0 throughout.
    policy=v[:,:,0].max(2).argmin(1)
    average=e.max(2).mean(0)
    fixed=int(average.argmin())
    save(file(CHOOSE,g),choice=policy,fixed=fixed,source=average)
    return rows,dict(panel=g,people=len(q),training=len(x),first=heads(g)[0],second=heads(g)[1],
               donor_minrecall1=1-average[0],donor_minrecall2=1-average[1],
               fixed=heads(g)[fixed],chose_first=int(sum(policy==0)),chose_second=int(sum(policy==1)),
               changed=int(sum(policy!=fixed)),ties=int((np.ptp(v[:,:,0].max(2),axis=1)==0).sum()))


def verify():
    for n,folder,name in [(700,SIGNALS,'inputs'),(700,RISK,'seal'),(701,CHOOSE,'seal')]:
        assert seal(folder)==pd.read_csv(ROOT/f'results/S{n}/{name}.csv').iloc[0].to_dict()


def main():
    check();confirm_sources()
    tab(700,'coverage',[archive(g)for g in PANELS])
    tab(700,'inputs',[seal(SIGNALS)])
    out=[run(g)for g in PANELS]
    tab(700,'models',[r for t,_ in out for r in t]);tab(700,'seal',[seal(RISK)])
    tab(701,'decisions',[v for _,v in out]);tab(701,'seal',[seal(CHOOSE)])
    verify()
    print('Verified',len(PANELS),'matched pairs on',sum(len(study(g))for g in PANELS),'people')


if __name__=='__main__':main()
