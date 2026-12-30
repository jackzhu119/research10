"""S685. Freeze both potential error estimates for every recording.
The three donor cohorts share the exact raw and shifted MDM model with
the two new recipients. Recipients supply no labels at this step.
"""
import numpy as np,pandas as pd
import impact_inputs as hold
from quiet_transfer import (check,MDM,ext,study,path,labels,fit,predict,BASE,ROOT,tab,save)
from quiet_risk import rates
from typing_packets import digest

OUT=BASE/'s685lock'
MODES=['raw','translated']


def foreign(m):
    source=[]
    for u in MDM:
        for k in study(u):
            with np.load(path(u,'mdm',m,k))as a:
                source.append((a['quiet'],rates(labels(u,k),a['task'])))
    assert len(source)==246
    return fit(source)


def commit(g,k,model,fits):
    # Verify the archived seven-site route, separately from the six-site work.
    q,x=hold.signal(k)
    quiet=model.raw(q).mean(0);v=model.raw(x).mean(0)
    assert quiet.shape==(20,)and np.isfinite(quiet).all()
    place=hold.HERE if g=='WBCIC_2C'else hold.PRIOR
    with np.load(place/(k+'.npz'))as a:ref=a['intact']
    delta=quiet.sum()/52.
    np.testing.assert_allclose(v-delta,ref,rtol=0,atol=1.e-9)
    np.testing.assert_array_equal((v-delta)>0,ref>0)
    outputs=np.stack([v,ref])>0
    bits=np.stack([quiet,quiet-delta])>0
    forecasts=np.stack([predict(f,q)for q,f in zip(bits,fits)])
    save(OUT/(k+'.npz'),bits=bits,task=outputs,forecasts=forecasts)
    return len(v),np.max(abs(v-delta-ref))


def seal(g):
    return digest([OUT/(k+'.npz')for names,ok in hold.roster(g)for k in names])


def verify():
    d=pd.read_csv(ROOT/'results/S685/seal.csv').set_index('panel')
    for g in hold.SETS:
        a=seal(g)
        assert a==d.loc[g,list(a)].to_dict()


def main():
    check();hold.verify_old()
    fits=[foreign(m)for m in MODES]
    tab(685,'curves',[dict(route=m,training=246,left=c.left,right=c.right,slope=c.slope,
            side_left=b[0],side_right=b[1],common=d.left,shared_slope=d.slope)
                     for m,(c,b,d)in zip(MODES,fits)])
    model=ext.load_head(7)
    t=[]
    for g in hold.SETS:
        v=hold.roster(g)
        assert all(any(z)for _,z in v)
        n=sum(sum(z)for _,z in v)
        assert n==dict(OpenBMI=53,WBCIC_2C=91)[g]
        t0=[commit(g,k,model,fits)for names,ok in v for k in names]
        t.append(dict(panel=g,people=len(v),updates=n,all_events=sum(i for i,e in t0),
                  score_gap=max(e for i,e in t0),**seal(g)))
    tab(685,'seal',t)
    verify()
    print(pd.DataFrame(t).to_string(index=False))


if __name__=='__main__':main()
