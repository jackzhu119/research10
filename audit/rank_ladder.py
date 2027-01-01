"""S746. Matched decisions at each level, preserving timing and candidate ties."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np,pandas as pd
from scipy.stats import rankdata,binomtest
from first_order import BASE,ROOT,tab
import forward_command as fc
import gain_lock as ref
from forward_design import ALL,GROUPS,ARMS,NAMES,ROSTER,path,SCORES,inputs,identity,save,digest
from forward_evaluation import win,auc,OUT as TEST
from choice_ladder import targets,choice_path,lexicographic,credit
from rest_compare import holm
from phase_transfer import check

OUT=BASE/'s746paired'
STATS=BASE/'s746summary'
FLASH=['pooled_auc','command_auc','cycle_auc','target_recall','exact_set']
FINAL=['first','prefix','final']
METRICS=FLASH+FINAL
RANK=['cv_event','cv_round','cv_command']+METRICS
POLICY=['eeg0','eeg1',*ref.RULES,'selected','joint0','joint1']
EPS=1.e-12


def average(a,b,w):
    return (1-w)*a+w*b


def verified():
    fc.verify();fc.verify(SCORES)
    assert fc.table(TEST)==pd.read_csv(ROOT/'results/S713/forward_seal.csv').to_dict('records')
    assert fc.table(fc.OUT)==pd.read_csv(ROOT/'results/S715/seal.csv').to_dict('records')
    for g in fc.MATCH.values():check(fc.SRC/f'{g}.npz',648,'panel',g)
    check(BASE/'s624views/scoring',624,'view','labels')
    ref.verify()


@lru_cache(None)
def reference(g,b):
    with np.load(ref.filename(fc.MATCH.get(g,g),b))as z:return dict(z)


def competitors(job,d):
    g,i,v=job
    arm=1-list(ROSTER[g]).index(i)%2
    a=reference(g,arm)
    assert i not in set(reference(g,1-arm)['person'])
    use=a['person']==i
    if g=='Lee':use&=a['phase']==v
    j=np.flatnonzero(use)
    j=j[np.lexsort((a['position'][j],a['phase'][j]))]
    assert len(j)==len(d) and np.array_equal(a['position'][j],np.arange(len(j)))
    if g=='Won':np.testing.assert_array_equal(a['phase'][j],np.repeat([8,9,10,11],7))
    r=a['forecast'][j].transpose(1,0,2)
    assert r.shape==(4,len(d),36)
    np.testing.assert_array_equal(a['rule_names'],ref.RULES)
    np.testing.assert_allclose(r.sum(-1),1.,rtol=0,atol=1.e-14)
    mask=r>0
    np.testing.assert_array_equal(r,mask/mask.sum(2,keepdims=True))
    np.testing.assert_array_equal(mask[1],d[:,0,:])
    return arm,int(a['rule']),mask


def roles(d,m):
    # Count memberships and represent n/d by exact integer order, including
    # coincidences of reduced fractions (e.g. 1/6 and 6/36).
    num=np.einsum('ctu,cu->ct',d,m.astype(int))
    den=m.sum(1)
    mult=int(np.lcm.reduce(den))
    assert 1<=mult<=2**54
    return num*(mult//den[:,None])


def checked_targets(x,y):
    z=targets(x,y)
    k=int(y[0,0].sum())
    a=x[y].reshape(*y.shape[:2],k)
    b=x[~y].reshape(*y.shape[:2],-1)
    gt=a[:,:,:,None]>b[:,:,None,:]
    eq=a[:,:,:,None]==b[:,:,None,:]
    np.testing.assert_array_equal(z['cycle_auc'],(2*gt+eq).mean((2,3))/2)
    # Direct within-tie probability of each true flash belonging to top k.
    n=(x[:,:,None,:]>a[:,:,:,None]).sum(3)
    m=(x[:,:,None,:]==a[:,:,:,None]).sum(3)
    u=np.clip((k-n)/m,0,1)
    np.testing.assert_allclose(u.mean(2),z['target_recall'],atol=1.e-14,rtol=0)
    assert (z['exact_set']<=z['target_recall']+EPS).all()
    np.testing.assert_allclose(auc(y.ravel().astype(int),x.ravel()),z['pooled_auc'],atol=1.e-14,rtol=0)
    return z


def issued(job,answer):
    assert job[0]=='Won'
    a=[];b=[]
    for v in range(8,12):
        with np.load(BASE/'s624views/scoring'/f'won_{job[1]:03d}_{v:02d}.npz')as z:
            a.extend(z['answer']);b.extend(z['observed'])
    np.testing.assert_array_equal(a,answer)
    b=np.array(b,int);assert b.shape==answer.shape and np.isin(b,np.arange(36)).all()
    return b


def record(job):
    g,i,v=job
    inp=inputs(job)
    n,k,r,x,y,run,_,t=inp
    with np.load(path(job))as z:
        assert z['fingerprint'].item()==identity(inp)
        np.testing.assert_array_equal(z['train'],y)
    d,answer,aliases=fc.design(job,n,k,r,t)
    with np.load(path(job,SCORES))as z:
        s=z['full'].reshape(2,len(d),r*n);kinds=z['kinds']
    with np.load(path(job,fc.OUT))as z:base=z['full'];selectors=z['selector'];actual=z['assessment']
    with np.load(path(job,TEST))as z:
        V=z['V'].mean((0,2));Q=z['Q'].mean((0,2))
        np.testing.assert_array_equal(z['heads'],kinds)
    arm,rule,m=competitors(job,d)
    p=np.array([roles(d,v0)for v0 in m])
    selected=p[rule]
    y1=t.astype(bool).reshape(len(d),r,n)
    choices=[];metrics=[];extra=[]
    for label in POLICY:
        if label in ref.RULES or label=='selected':
            h=rule if label=='selected'else ref.RULES.index(label)
            z=p[h];out=np.repeat(m[h,:,None,:],r,axis=1)
        else:
            h=int(label[-1])
            b=label.startswith('joint')
            z=lexicographic(selected,s[h])if b else s[h]
            out=choice_path(d,s[h],n,m[rule]if b else None)
        vals=checked_targets(z.reshape(len(d),r,n),y1)
        score=credit(out,answer)
        if label in ['eeg0','eeg1']:
            np.testing.assert_array_equal(score,base[h])
            np.testing.assert_allclose(vals['pooled_auc'],actual[h],atol=1.e-14,rtol=0)
        vals.update(first=score[:,0],prefix=score.mean(1),final=score[:,-1])
        metrics.append([np.mean(vals[j])for j in METRICS])
        extra.append([vals['command_auc'],vals['target_recall'].mean(1),vals['exact_set'].mean(1),score[:,-1]])
        choices.append(out[:,-1])
    metrics=np.array(metrics)
    assert np.isfinite(metrics).all()and np.all((metrics>=0)&(metrics<=1))
    np.testing.assert_array_equal(metrics[6],metrics[2+rule])
    np.testing.assert_allclose(metrics[2,:4],[.5,.5,.5,k/n],atol=1.e-14,rtol=0)
    np.testing.assert_allclose(metrics[2,5:],1/36,atol=1.e-14,rtol=0)
    actual=issued(job,answer)if g=='Won'else np.empty(0,int)
    save(path(job,OUT),metrics=metrics,columns=METRICS,names=POLICY,rule=rule,part=arm,
         kinds=kinds,V=V,Q=Q,selectors=selectors,extra=extra,choices=choices,answer=answer,issued=actual)
    return dict(dataset=g,histories=1,presentations=len(d),roles=len(t),aliases=aliases,
        slots=36*len(t),reads=len(choices)*len(t),online=len(actual),
        online_hits=int(sum(actual==answer))if len(actual)else 0)


def collect():
    verified()
    with ProcessPoolExecutor(3)as pool:df=pd.DataFrame(pool.map(record,ALL))
    t=df.groupby('dataset').sum().reset_index()
    assert tuple(t[['histories','presentations','roles','aliases','online','online_hits']].sum())==(216,6426,550560,107,1512,1391)
    tab(746,'checks',t.to_dict('records'));tab(746,'seal',fc.table(OUT))
    print(t.to_string(index=False))


if __name__=='__main__':collect()
