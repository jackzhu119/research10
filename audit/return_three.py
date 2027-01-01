"""S743: same personal head, fixed donor, three chronological evaluations."""
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from return_first import names,receipt,first
from return_source import LEE,summary,name,target
from return_forecast import curve,frozen,save,digest,Fitted,HEADS

OUT=BASE/'s743forecast'/f'{LEE}.npz'


def verify():
    r=pd.read_csv(ROOT/'results/S743/seal.csv').iloc[0]
    assert digest([OUT])=={k:r[k]for k in ('files','size','sha256')}


def evaluate(a,b,c,d):
    assert len({a,b,c,d})==4 and len({k.split('-')[1]for k in (a,b,c,d)})==1
    assert [k[7:]for k in [a,b,c,d]]==['1-train','1-test','2-train','2-test']
    assert (b,d)in frozen.roster(LEE)
    with np.load(first(a))as t:
        models=[Fitted(t['task'],target(a),t['one'],h)for h in HEADS]
    mapper,side=curve(LEE)
    with np.load(first(b))as t,np.load(name(c))as u,np.load(frozen.REST/(d+'.npz'))as v:
        rows=[(t['quiet'],t['task']),(u['quiet'],u['task']),(v['native'],frozen.subject(d)['x'])]
    quiet=np.stack([[m.score(q)for m in models]for q,x in rows])
    p=np.stack([[m.predict(z>0)for z,m in zip(row,mapper)]for row in quiet])
    s=np.stack([[m.score(x)for m in models]for q,x in rows])
    assert quiet.shape==(3,2,10)and p.shape==(3,2,2)and s.shape==(3,2,100)
    assert all(np.isfinite(z).all()for z in (quiet,p,s))
    return quiet,p,s


def main():
    frozen.seal_check(LEE)
    for k,f in [(739,summary(LEE)),(743,receipt())]:
        ref=pd.read_csv(ROOT/f'results/S{k}/inputs.csv').set_index('panel').loc[LEE]
        assert all(ref[h]==f[h]for h in ('files','size','sha256'))
    z=names()
    assert len(z)==53
    q,p,s=map(np.stack,zip(*(evaluate(*keys)for keys in z)))
    save(OUT,quiet=q,probability=p,task=s,heads=HEADS)
    rec=dict(panel=LEE,people=len(z),decoders=106,assessments=len(z)*3,risks=p.size,
             quiet_outputs=q.size,task_outputs=s.size,**digest([OUT]))
    tab(743,'seal',[rec]);verify()
    print(rec)


if __name__=='__main__':main()
