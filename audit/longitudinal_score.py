"""BCIAUT frozen assessment with all eligible tasks and all fixed alternatives."""
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from longitudinal_source import PEOPLE,VISITS,EDGES,JOBS,BASE,ROOT,SITES,save,name,digest,path,tab
from longitudinal_fit import verify,file,OUT as MODELS,TRIPLES,project,arm
from longitudinal_design import original,OUT as CONTROLS
from bipolar_choice import evaluate,centered
from spare_outcome import METRICS,points
from command_gain import NAMES,credit
from scipy.stats import binomtest
from rest_compare import holm
from common_pair import cross,resample
OUT=BASE/'s734test'
TOL=1.e-12
LAYOUT={tuple(t):j for j,t in enumerate(TRIPLES)}


def interval(x):
    return tuple(np.quantile(x,[.025,.975]))


def bootstrap(n,seed):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),20000)


def counts(x):
    a=int((x>TOL).sum());b=int((x< -TOL).sum())
    return dict(better=a,worse=b,tied=len(x)-a-b)


def sign(x,alternative='two-sided'):
    c=counts(x)
    a,b=c['better'],c['worse']
    return binomtest(a,a+b,.5,alternative=alternative).pvalue if a+b else 1.


def comparison(left,right,w,**header):
    z=left-right
    assert z.ndim==1 and len(z)==w.shape[1]
    lo,hi=interval(w@z/len(z))
    return dict(**header,n=len(z),candidate=left.mean(),reference=right.mean(),
            mean=z.mean(),lo=lo,hi=hi,**counts(z),p=sign(z))


def adjust(rows):
    for r,p in zip(rows,holm([v['p']for v in rows])):r['holm']=p


def get(f):
    with np.load(f)as d:return dict(d)


def readout(x,flash,y,now,base):
    # Reuse of first-visit coefficients and per-record refits are evaluated
    # at the exact same sites and on the identical object events.
    signals=[];packed=[]
    D=x.shape[1]
    for h in (base['pair'],now['pair']):
        assert h.shape==(28,13)
        for (u,v),c in zip(EDGES,h):
            signals.append(evaluate(x[:,[u,v]],(c[:-1],c[-1])))
            mat=np.zeros((D,12));mat[u]=c[:-1];mat[v]=-c[:-1]
            packed.append(np.r_[mat.ravel(),c[-1]])
    for t,c in zip(TRIPLES,now['trip']):
        signals.append(arm.predict(x[:,t],(c[:-1],c[-1])))
        w=c[:-1].reshape(3,12);mat=np.zeros((D,12));mat[t]=w-w.mean(0)
        packed.append(np.r_[mat.ravel(),c[-1]])
    c=now['dense']
    signals.append(project(x)@c[:-1]+c[-1])
    w=c[:-1].reshape(D,12)
    packed.append(np.r_[(w-w.mean(0)).ravel(),c[-1]])
    s=np.stack(signals)
    # Independent check moves reference operations to the coefficients.
    a=np.stack(packed)
    u=(centered(x).reshape(len(x),-1)@a[:,:-1].T).T+a[:,-1:]
    np.testing.assert_allclose(u,s,atol=1.e-10,rtol=1.e-11)
    assert np.isfinite(s).all()
    k=len(flash)//(50*8)
    f=flash.reshape(50,k*8)
    mask=np.eye(8)[f]
    assert (mask.sum(1)==k).all()
    score=np.einsum('mns,nsk->mnk',s.reshape(len(s),50,k*8),mask)
    # Use the actual occurrences even if a rotation is not a permutation.
    order=np.argsort(f,axis=1,kind='stable')+np.arange(50)[:,None]*k*8
    verify=u[:,order].reshape(len(s),50,8,k).sum(-1)
    np.testing.assert_allclose(score,verify,atol=1.e-9,rtol=1.e-10)
    best=score>=score.max(2,keepdims=True)-TOL
    assert np.array_equal(best,verify>=verify.max(2,keepdims=True)-TOL)
    hit=(best/best.sum(2,keepdims=True))[:,np.arange(50),y]
    assert hit.shape==(113,50)
    data=dict(commands=50,events=len(x),margins=s.size,credits=hit.size,
              tied_commands=int((best.sum(2)>1).sum()),margin_error=np.max(abs(u-s)),
              sum_error=np.max(abs(score-verify)))
    return hit,data


def evaluate_record(job):
    i,j=job
    b=get(path(i,j,'test'))
    assert set(b)=={'x','flash','sites'}and tuple(b['sites'])==SITES
    x=b['x'];flash=b['flash']
    from longitudinal_source import KEYS
    with np.load(KEYS/name(i,j))as d:
        y=d['test_object']
        np.testing.assert_array_equal(flash,d['test_flash'])
    now=get(file(i,j));base=get(file(i,1))
    hit,meta=readout(x,flash,y,now,base)
    later=hit[28:56].mean(1);full=hit[56:-1].mean(1)
    extra=[]
    for scheme in (now,base):
        assert tuple(scheme['methods'])==arm.METHODS
        ix=[LAYOUT[tuple(sorted(t))]for t in scheme['triples']]
        r=points(later,scheme['survivors'],full[ix],scheme['probability'],hit[-1].mean())
        np.testing.assert_allclose(r[:,3],np.full(4,scheme['choice']@later))
        for pos,t in zip(scheme['survivors'],scheme['triples']):
            assert all(set(w)==set(np.delete(t,h))for h,w in enumerate(EDGES[pos]))
        extra.append(r)
    save(OUT/name(i,j),hit=hit,extra=extra,policy=now['choice'],rank=now['rank'])
    return meta


def speller(y,dense):
    data=[]
    for r in [0,1]:
        q=get(CONTROLS/f'competitor{r}.npz')
        take=q['index'];win=int(q['rule'])
        assert np.array_equal(take,np.flatnonzero((np.indices(y.shape)[0].ravel()%2)!=r))
        gt=y.ravel()[take]
        eeg=dense.ravel()[take].reshape(7,-1).mean(1)
        benchmark=credit(q['predictions'],gt).reshape(7,-1,4).mean(1)
        row=comparison(eeg,benchmark[:,win],bootstrap(7,733),
                  reverse=r,rule=NAMES[win],commands=len(gt),**dict(zip(NAMES,benchmark.mean(0))))
        data.append(row)
    tab(733,'primary',data)
    print('S733',pd.DataFrame(data).round(5).to_string(index=False))


def pairs_core(rank,choice,hit,dense):
    n=len(PEOPLE);idx=np.arange(n)
    W=bootstrap(n,734)
    p=choice[:,0];src=rank[:,0]
    original=hit[:,1:,:28].mean(3)
    refit=hit[:,1:,28:56].mean(3)
    u=refit.mean(1)
    own=(p*u).sum(1)
    reuse=(p*original.mean(1)).sum(1)
    reselect=(choice[:,1:]*refit).sum(2).mean(1)
    shared,chosen=cross(src[None],u[None])
    with np.load(MODELS/'donors.npz')as q:
        np.testing.assert_array_equal(chosen[0],q['choice'])
        np.testing.assert_array_equal(src,q['source'])
    cloud,ceil,stability=resample(src[None],u[None],own,W)
    # Reassign layouts only. All visits retain their own recipient refit.
    cross_score=u@p.T
    disadvantage=(np.diag(cross_score).mean()-cross_score.mean())
    np.testing.assert_allclose(np.diag(cross_score),own,atol=1.e-12)
    rng=np.random.default_rng(734)
    perms=rng.permuted(np.broadcast_to(idx,(99999,n)),axis=1)
    mv=cross_score[idx,perms].mean(1)
    pp=(np.count_nonzero(mv>=own.mean()-TOL)+1)/100000
    lo,hi=interval(W@own/n-np.einsum('qi,ij,qj->q',W,cross_score,W)/n**2)
    names=['-'.join(SITES[i]for i in e)for e in EDGES]
    fixed=[]
    for j,a in enumerate(names):
        z=own-u[:,j]
        fixed.append(dict(sites=a,n=n,credit=u[:,j].mean(),mean=z.mean(),
                         **counts(z),p=sign(z,'greater')))
    tab(734,'fixed',fixed)
    least=max(fixed,key=lambda d:d['p']);best=max(fixed,key=lambda d:d['credit'])
    primary=[
        comparison(own,reuse,W,test='refit_vs_frozen',method='paired_sign_two_sided'),
        dict(test='refit_vs_reassigned',method='person_permutation_greater',n=n,
             candidate=own.mean(),reference=cross_score.mean(),mean=disadvantage,lo=lo,hi=hi,p=pp),
        dict(test='refit_vs_all_fixed',method='intersection_union_sign_greater',n=n,
             candidate=own.mean(),reference=least['credit'],mean=least['mean'],
             p=least['p'],**counts(own-u[:,names.index(least['sites'])]),
             least_favourable=least['sites'])]
    adjust(primary)
    tab(734,'primary',primary)
    ready=dense[:,1:].mean((1,2))
    rows=[]
    for key,value in [('frozen',reuse),('refit',own),('donor_fixed',shared),('reselected',reselect),
             ('eight_available',ready),('uniform_pair',u.mean(1)),
             ('best_fixed_hindsight',u.mean(0).max()+np.zeros(n)),
             ('best_pair_per_person_hindsight',u.max(1)),('best_pair_per_visit_hindsight',refit.max(2).mean(1))]:
        lo,hi=interval(cloud if key=='donor_fixed'else ceil if key=='best_fixed_hindsight'else W@(own-value)/n)
        rows.append(dict(layout=key,people=n,visits=84,commands=4200,credit=value.mean(),
                 personal_minus=(own-value).mean(),lo=lo,hi=hi))
    tab(734,'controls',rows)
    summary=[]
    for j in range(6):
        y=refit[:,j]
        summary.append(dict(visit=j+2,people=n,commands=700,refit=(p*y).sum(1).mean(),
                   reuse=(p*original[:,j]).sum(1).mean(),donor=(chosen[0]*y).sum(1).mean(),
                   reselect=(choice[:,j+1]*y).sum(1).mean(),dense=dense[:,j+1].mean()))
    tab(734,'visits',summary)
    tab(734,'choices',[dict(people=n,distinct_layouts=int((p.sum(0)>0).sum()),
              donor_stability=stability,personal_donor_match=(p*chosen[0]).sum()/n,
              hindsight_choice=best['sites'],mean_best_fixed=best['credit'])])
    save(OUT/'paired.npz',subject=own,cross=cross_score,null=mv,donor=shared,bootstrap=cloud)
    print('S734',pd.DataFrame(primary).round(5).to_string(index=False))
    print(pd.DataFrame(rows).round(5).to_string(index=False))


def spare(data):
    w=bootstrap(14,735)
    a=data[:,1:].mean(1)
    assert a.shape==(14,2,4,len(METRICS))
    rows=[];tests=[]
    for j,mode in enumerate(['same_visit','transfer']):
        for h,s in enumerate(arm.METHODS):
            rows.append(dict(mode=mode,method=s,people=14,visits=84,commands=4200,
                      **dict(zip(METRICS,a[:,j,h].mean(0)))))
        for e in ('worst','intact'):
            m=METRICS.index(e)
            tests.append(comparison(a[:,j,0,m],a[:,j,1,m],w,mode=mode,metric=e))
    adjust(tests)
    tab(735,'primary',tests);tab(735,'controls',rows)
    print('S735',pd.DataFrame(tests).round(5).to_string(index=False))


def main():
    verify()
    with ProcessPoolExecutor(3)as pool:checks=pd.DataFrame(pool.map(evaluate_record,JOBS))
    tab(734,'implementation',[{k:(s.max()if k.endswith('_error')else s.sum())for k,s in checks.items()}])
    d=[get(OUT/name(*j))for j in JOBS]
    def pack(k):
        z=np.stack([a[k]for a in d])
        return z.reshape(len(PEOPLE),len(VISITS),*z.shape[1:])
    hit=pack('hit');dense=hit[:,:,-1]
    speller(original()[0],dense)
    pairs_core(pack('rank'),pack('policy'),hit,dense)
    spare(pack('extra'))
    tab(734,'test_seal',[digest(list(OUT.glob('*.npz')))])


if __name__=='__main__':main()
