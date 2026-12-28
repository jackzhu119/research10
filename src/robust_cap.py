"""S576. Exact source-only cap design, with separate scoring after sealing."""
from functools import lru_cache
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys,json
import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh
from rest_mdm import FULL,MOTOR,measured,subset,fit,template,invroot,score,shift
from rest_sources import BASE,ROOT,VIEWS,CHECK,digest,tab
from rest_heads import train_cache
from rest_blind import heads

MODELS=BASE/'s576models'
DEPLOY=BASE/'s576blind'
DESIGNS=['robust','legacy','intact_opt']
CAP=MODELS/'cap.npz'


def loss_sets(t):
    return [t[:i]+t[i+1:] for i in range(len(t))]


def spread(template_pairs,sites):
    c=measured(template_pairs,subset(FULL,sites))
    w=invroot(c[:,0])
    v=np.linalg.eigvalsh(w@c[:,1]@w)
    return float((np.log(v)**2).sum(1).mean())


def direct_distance(pairs,t):
    P=subset(FULL,t)
    a,b=np.moveaxis(measured(pairs,P),1,0)
    return np.mean([sum(np.log(eigvalsh(i,j))**2)for i,j in zip(a,b)])


def design():
    pair=template(heads()['full_inverse'])
    values={q:spread(pair,q) for d in (6,7) for q in combinations(FULL,d)}
    assert len(values)==3003+3432
    candidates=[]
    for q in combinations(FULL,7):
        remaining=[values[t]for t in loss_sets(q)]
        candidates.append(dict(sites=' '.join(q),intact=values[q],minimum=min(remaining),
                               mean=np.mean(remaining),worst_site=q[np.argmin(remaining)]))
    t=pd.DataFrame(candidates)
    tab(576,'census',t)
    names=dict(robust=t.sites.iloc[t.minimum.argmax()],legacy=' '.join(MOTOR),intact_opt=t.sites.iloc[t.intact.argmax()])
    selected=[]
    for name,s in names.items():
        q=tuple(s.split())
        a=t.loc[t.sites==s].iloc[0].to_dict()
        e=max(abs(direct_distance(pair,r)-values[r])for r in [q]+loss_sets(q))
        assert e<1e-11
        selected.append(dict(design=name,**a,intact_rank=int(1+sum(t.intact>a['intact'])),
                             robust_rank=int(1+sum(t.minimum>a['minimum'])),verify_error=e))
    tab(576,'chosen',selected)
    return {k:tuple(s.split())for k,s in names.items()}


def one(arg):
    selected,fold=arg
    plan,boxes=train_cache()
    train=plan['folds'][str(fold)]['train']
    x=np.concatenate([boxes[i][0]for i in train])
    y=np.concatenate([boxes[i][1]for i in train])
    people=np.repeat(train,[len(boxes[i][0])for i in train])
    res={};scores={}
    for name,q in selected.items():
        for i,part in enumerate([q]+loss_sets(q)):
            if part not in scores:scores[part]=fit(measured(x,subset(FULL,part)),y,people)
            a,s=scores[part]
            if name=='legacy':
                head='intact' if not i else q[i-1]
                np.testing.assert_allclose(a,heads()[head+'_inverse'][fold-1],atol=1e-10,rtol=0.)
                np.testing.assert_allclose(s,heads()[head+'_scale'][fold-1],atol=1e-10,rtol=0.)
            res[f'{name}_{i}_inverse']=a
            res[f'{name}_{i}_scale']=s
    return res


def train():
    names=design()
    print(names,flush=True)
    with ProcessPoolExecutor(3)as pool:result=list(pool.map(one,[(names,k)for k in range(1,6)]))
    MODELS.mkdir(exist_ok=True)
    np.savez_compressed(CAP,**names,**{k:np.stack([r[k]for r in result])for k in result[0]})
    tab(576,'head_seal',[dict(sha=digest(CAP),candidates=3432,six=3003)])
    print('verified legacy and refits',digest(CAP))


@lru_cache(None)
def model():
    assert digest(CAP)==pd.read_csv(ROOT/'results/S576/head_seal.csv').sha[0]
    with np.load(CAP)as z:return {k:z[k]for k in z.files}


def forecast(k):
    h=model()
    f=VIEWS/'inputs'/(k+'.npz')
    assert digest(f)==json.loads((CHECK/(k+'.json')).read_text())['inputs']
    with np.load(f)as z:
        pre=z['ordinal']<=20
        raw=z['task'][~pre]
        ref=z['rest']if'rest'in z else z['pre'][pre]
    out={}
    for name in DESIGNS:
        q=list(h[name])
        rows=[]
        for i,sites in enumerate([q]+loss_sets(q)):
            P=subset(FULL,sites)
            head=h[name+'_'+str(i)+'_inverse'],h[name+'_'+str(i)+'_scale']
            off=shift(score(measured(ref,P),*head))
            rows.append(score(measured(raw,P),*head)-off[:,None])
        out[name]=np.stack(rows)
    # Compare independent computation, including the physically reduced mask.
    from rest_blind import OUT
    with np.load(OUT/(k+'.npz')) as z:
        np.testing.assert_array_equal(z['prefix'],pre)
        y=z['intact'][:,~pre]-z['intact_rest' if 'intact_rest'in z else 'intact_pre'][:,None]
        for i,v in enumerate([y]+[z[a+'_refit']for a in MOTOR]):
            np.testing.assert_allclose(out['legacy'][i],v,rtol=0.,atol=1.e-9)
            np.testing.assert_array_equal(out['legacy'][i]>0,v>0)
    DEPLOY.mkdir(exist_ok=True)
    target=DEPLOY/(k+'.npz')
    np.savez_compressed(target,**out)
    return digest(target)


def predict(tag):
    from rest_compare import roster
    rows=[]
    with ProcessPoolExecutor(3)as pool:
        for n,ks in roster(tag):
            seal=sha256(''.join(pool.map(forecast,ks)).encode()).hexdigest()
            rows.append(dict(dataset=n,n=len(ks),digest=seal))
    tab(576,'seal_'+tag,rows)
    print(tag,'verified matched legacy predictions',rows[0]['n'])


if __name__=='__main__':
    if sys.argv[1]=='train':train()
    else:predict(sys.argv[1])
