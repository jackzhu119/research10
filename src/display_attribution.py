"""S541. Position-matched diagnostic for nine-image list utility."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import logit
from first_order import ROOT,BASE,tab
from zheng_design import OUT as EARLY,tasks,load
from layout_prior import uniform,count
from typing_packets import digest
from rotation_decomposition import save

OUT=BASE/'s541out'
B=128
NAMES=('wave','edge','static','dynamic','exchanged')


def batch(s,k,d):
    """Vectorized, two-direction log recurrence on an unrestricted inner interval."""
    m,n=s.shape
    x=s-s.max(axis=1,keepdims=True)
    def table(z):
        v=np.full((n+1,m,k+1),-np.inf)
        v[:,:,0]=0.
        for j,b in enumerate(z.T):
            v[j+1,:,1:]=np.logaddexp(v[j,:,1:],v[max(0,j+1-d),:,:-1]+b[:,None])
        return v
    L=table(x);R=table(x[:,::-1])
    i=np.arange(n)
    z=L[np.maximum(0,i+1-d),:,:k]+R[np.maximum(0,n-i-d),:,k-1::-1]
    return np.logaddexp.reduce(z,axis=2).T+x-L[n,:,k,None]


@lru_cache(None)
def enumerate_legal():
    c=np.array(list(combinations(range(68),4)),dtype=np.int16)+np.array([0,4,8,12],dtype=np.int16)
    assert c.shape==(814385,4)and count(80,4,5)==len(c)
    return c


def exact(s):
    z=enumerate_legal()
    v=np.sum(s[z],1)
    w=np.exp(v-np.max(v))
    num=sum(np.bincount(q,weights=w,minlength=80)for q in z.T)
    return num/w.sum()


def reassignment(s,y,p,rng,B):
    """Evaluation only. Keep target slots fixed. Exchange non-target scores."""
    order=np.tile(np.arange(len(s)),(B,1))
    for h in np.unique(p):
        j=np.flatnonzero((p==h)&~y)
        if len(j)>1:order[:,j]=j[np.argsort(rng.random((B,len(j))),axis=1)]
    assert (p[order]==p).all()and (y[order]==y).all()and (order[:,y]==np.flatnonzero(y)).all()
    out=s[order]
    np.testing.assert_array_equal(np.sort(out,axis=1),np.broadcast_to(np.sort(s),out.shape))
    return out


def selected(s):
    v=np.atleast_2d(s)
    b=np.partition(v,v.shape[1]-9,axis=1)[:,-9]
    hi=v>b[:,None];eq=v==b[:,None]
    keep=hi+eq*((9-hi.sum(1))/eq.sum(1))[:,None]
    assert np.allclose(keep.sum(1),9,atol=1.e-13,rtol=0)
    return keep


def assess(job):
    who,files=job
    x=load(files)['y']
    with np.load(EARLY/'scores'/f'{who:03d}.npz')as f:
        scores=f['eeg'].reshape(-1,100)
        values=f['recorded'].reshape(-1,100,4)
    p=np.asarray(uniform(80,4,5))
    odds=logit(p)
    result=[];observed=[];recalls=[];vs=[]
    for h,(label,score,z)in enumerate(zip(x,scores,values)):
        y=label[10:-10];s=score[10:-10]
        assert y.sum()==4
        rng=np.random.default_rng([541,who,h])
        u=np.vstack([s,reassignment(s,y,p,rng,B)])
        a=batch(u,4,5)
        np.testing.assert_allclose(a[0],z[10:-10,3],atol=2.e-12)
        np.testing.assert_allclose(np.exp(a).sum(1),4,atol=1.e-12,rtol=0)
        if h%42==0:
            err=np.max(np.abs(exact(s)-np.exp(a[0])))
            assert err<=3.e-11
            vs.append(err)
        first=selected(score)[0]
        edge=selected(u);static=selected(u+odds);dynamic=selected(a)
        e1=(edge*y).sum(1);s1=(static*y).sum(1);d1=(dynamic*y).sum(1)
        assert np.ptp(e1)==np.ptp(s1)==0
        np.testing.assert_array_equal(edge[0],selected(z[10:-10,2])[0])
        mode=files[h//14]
        mask=''.join('1'if m else '0'for m in label)
        result.append(dict(person=who,dyad=(who+1)//2,run=mode,stream=h,day=h//42,pattern=mask,
            wave=float((first*label).sum()),edge=e1[0],static=s1[0],dynamic=d1[0],exchanged=d1[1:].mean(),
            right_added=float((dynamic[0]*(1-edge[0])*y).sum()),right_lost=float((edge[0]*(1-dynamic[0])*y).sum()),
            list_swaps=float((dynamic[0]*(1-edge[0])).sum()),edge_added=float(((1-first[10:-10])*edge[0]*y).sum()),
            actual_ties=int(np.any((dynamic[0]>0)&(dynamic[0]<1))),control_ties=int(((dynamic[1:]>0)&(dynamic[1:]<1)).any(1).sum()),former_unavailable=float(first[:10].sum()+first[90:].sum())))
        observed.append(np.stack([edge[0],static[0],dynamic[0]]));recalls.append(d1[1:])
    save(OUT/'pred'/f'{who:03d}.npz',lists=np.stack(observed),null=np.stack(recalls),exhaustive=np.array(vs))
    return result


def summarize(d):
    c=d.groupby('run').pattern.apply(''.join)
    assert len(c)==84 and c.nunique()==8
    d['script']=d.run.map(c)
    assert d.pattern.nunique()==112 and (d.dynamic-d.edge==d.right_added-d.right_lost).all()
    assert (d.edge-d.wave==d.edge_added).all()
    cmp=[]
    for name in ['dyad','pattern','script']:
        q=d.groupby(name)[list(NAMES)].mean()/4
        v=q.dynamic-q.edge
        cmp.append(dict(level=name,units=len(q),**q.mean().to_dict(),total=(q.dynamic-q.wave).mean(),
            gain_over_edge=v.mean(),gain_over_static=(q.dynamic-q.static).mean(),vs_rearranged=(q.dynamic-q.exchanged).mean(),
            positive=int((v>0).sum()),negative=int((v<0).sum()),tie=int((v==0).sum())))
    tab(541,'replication',cmp)
    omit=[]
    for name in ['dyad','script']:
        out=[]
        for k in d[name].unique():
            v=d[d[name]!=k]
            a=v[list(NAMES)].mean()/4
            out.append([a.dynamic-a.wave,a.dynamic-a.edge,a.dynamic-a.static,a.dynamic-a.exchanged])
        w=np.array(out)
        for j,m in enumerate(['wave','edge','static','exchanged']):
            omit.append(dict(omit=name,comparator=m,n=len(out),least=w[:,j].min(),largest=w[:,j].max()))
    tab(541,'leave_out',omit)
    errs=[];z=[]
    for f in sorted((OUT/'pred').glob('*.npz')):
        with np.load(f)as q:
            errs.extend(q['exhaustive']);z.append(q['null'])
    perdraw=np.concatenate(z).mean(0)/4
    report=dict(streams=len(d),targets=4*len(d),slots=9*len(d),
         **d[list(NAMES)+['actual_ties','control_ties','right_added','right_lost','list_swaps','edge_added','former_unavailable']].sum().to_dict(),
         swaps_improved=int((d.dynamic>d.edge).sum()),swaps_worse=int((d.dynamic<d.edge).sum()),
         draws=len(perdraw),exchange_sd=perdraw.std(ddof=1),exchange_mcse=perdraw.std(ddof=1)/np.sqrt(len(perdraw)),
         full_enumerations=len(errs),placements_each=len(enumerate_legal()),max_error=np.max(errs))
    tab(541,'mechanism',[report])
    print(pd.DataFrame(cmp).round(6).to_string(index=False));print(report)


def run():
    assert digest(list((EARLY/'scores').glob('*.npz')))==pd.read_csv(ROOT/'results/S540/seal.csv').iloc[0].to_dict()
    with ProcessPoolExecutor(3)as pool:
        d=pd.DataFrame([r for group in pool.map(assess,tasks())for r in group])
    d.to_csv(OUT/'observed.csv.gz',index=False)
    summarize(d)


if __name__=='__main__':run()
