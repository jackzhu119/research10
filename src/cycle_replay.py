"""S352. Fixed-mask transport, no counterfactual outcomes or response imputation."""
from itertools import product
import numpy as np
import pandas as pd
from measure_source import BASE,ROOT
from transition_design import reads,transitions,projection
from pair_cycles import schedule,rotation,separated,factor
from pair_cycle_checks import derive
def windows(y):
    assert y.shape==(5,48,2)
    return np.concatenate([y[:,:-1],y[:,1:]],axis=-1).reshape(-1,4)
def suite(seed):
    g=np.random.default_rng(seed)
    def tour(m,d):
        return schedule(m,d,2,seed=g)
    def orient(y):
        # Map each random component cycle to the fixed 0 -> 1 -> 2 -> 0.
        offset=y[1,0]//2-y[0,0]//2
        if offset%3==2:y=(6-2*(y//2))%6+y%2
        assert ((np.roll(y[:,0]//2,-1)-y[:,0]//2)%3==1).all()
        return y
    e=np.stack([orient(tour(3,2))for _ in range(5)])
    p=e.copy()
    for q in p:
        for j in range(3):
            ii=q[:,0]//2==j
            q[ii]=g.permutation(q[ii],axis=0)
    b=e.copy()
    b[1::2]=b[1::2,::-1]
    r=np.repeat(e[:1],5,axis=0)
    # Independently generated 72-cycles can meet at incompatible phases.
    # Align their component phase before joining and clipping at 240.
    def phase(y):return np.roll(y,-int(y[0,0]//3),axis=0)
    l=np.concatenate([phase(tour(2,3))for _ in range(4)])[:240].reshape(5,48,2)
    for method,y in zip('EPBRL',[e,p,b,r,l]):
        x=windows(y);assert separated(x).all()
        if method!='L':
            assert all(np.array_equal(np.unique(q,axis=0,return_counts=True)[1],np.full(12,4))for q in y)
        yield method,x
def encoding(x,d):
    # Encode disjoint-component products by their ordered components
    # and a pair of within-component edge indices.
    m=6//d
    a,b,c,e=np.moveaxis(x,-1,0)
    assert ((a//d)!=(c//d)).all()
    u=a//d*m+c//d
    i=2*(a%d)+(a!=b);j=2*(c%d)+(c!=e)
    return u*(2*d)**2+i*(2*d)+j
def fast(z,mask,d):
    s=len(z);m=6//d
    r=(z[:,mask]+144*np.arange(s)[:,None]).ravel()
    counts=np.bincount(r,minlength=144*s).reshape(s,m*m,4*d*d)
    loss=counts.min(axis=2)
    active=loss>0
    mass=counts.sum(axis=2)
    variance=(1/np.maximum(counts,1)).sum(axis=2)
    info=np.sum(active*d**4/variance,axis=1)
    return np.c_[info>0,16*info/mask.sum(),(active*mass).sum(axis=1)/mask.sum(),loss.sum(axis=1)]
def reference(x,mask,s):
    v=x[mask];f=factor(v,s)
    return np.array([f.w is not None,16*f.information/len(v),f.informative/len(v),f.min_losses])
def masks(t):
    ok=((t.Correctness==1)&(t.ReactionTime>0)).to_numpy().reshape(5,48)
    both=ok[:,1:]&ok[:,:-1]
    i=np.arange(5)[:,None]
    return dict(all=np.ones(235,bool),both=both.ravel(),current=ok[:,1:].ravel(),
                 first_two=(both&(i<2)).ravel(),drop_middle=(both&(i!=2)).ravel())
def run():
    dst=BASE/'s352out';dst.mkdir(exist_ok=True)
    out=ROOT/'results/S352';out.mkdir(exist_ok=True)
    # Common schedules across people. Monte Carlo draws are paired by
    # layout. No illusion of one fresh independent cohort per schedule.
    n=128
    draws=[dict(suite(i+2635200))for i in range(n)]
    enc={m:encoding(np.stack([t[m]for t in draws]),3 if m=='L'else 2)for m in 'EPBRL'}
    rows=[];errors=[];detail=[]
    labels=['supported','efficiency','informative','loss']
    for study,t in reads():
        if study=='picture'or study.startswith('sro'):continue
        for j,(_,v)in enumerate(t.groupby('id')):
            s=derive(v);x=transitions(v.reset_index(drop=True),1)[0]
            for tag,a in masks(v).items():
                results={'original':np.repeat(reference(x,a,s)[None,:],n,axis=0)}
                for m,z in enc.items():
                    d=3 if m=='L'else 2
                    res=fast(z,a,d)
                    h=(23*j+11*len(tag))%n
                    q=draws[h][m];p=rotation([d]*(6//d))
                    oracle=reference(q,a,p)
                    errors.append(np.max(np.abs(oracle-res[h])))
                    if j==0:
                        w=projection(q[a],3)[0]
                        assert (w is not None)==(oracle[0]>0)
                        if w is not None:
                            assert abs(16/(a.sum()*(w@w))-oracle[1])<1.e-8
                    results[m]=res
                results['E_minus_P']=results['E']-results['P']
                for m,arr in results.items():
                    if m!='E_minus_P':assert arr[:,:3].max()<=1+1.e-8
                    person=dict(study=study,person=j,mask=tag,method=m,available=int(a.sum()))
                    rows.append(dict(**person,**dict(zip(labels,arr.mean(0)))))
                    detail.append((study,tag,m,arr))
    assert max(errors)<1.e-8
    z=pd.DataFrame(rows)
    z.to_csv(dst/'units.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    table=[]
    for (k,c,m),t in z.groupby(['study','mask','method']):
        v=np.mean([a for s,b,j,a in detail if (s,b,j)==(k,c,m)],axis=0)
        row=dict(study=k,mask=c,method=m,people=len(t),windows=t.available.mean())
        for i,label in enumerate(labels):
            np.testing.assert_allclose(t[label].mean(),v[:,i].mean(),atol=1.e-10)
            row.update({label:t[label].mean(),label+'_min':t[label].min(),label+'_max':t[label].max(),
                label+'_mcse':v[:,i].std(ddof=1)/np.sqrt(n)})
        table.append(row)
    a=pd.DataFrame(table);a.to_csv(out/'transport.csv',index=False)
    print('factor checks',len(errors),'max difference',max(errors))
    print(a[a['mask']=='both'][['study','method','supported','efficiency','efficiency_mcse','informative']].round(4).to_string(index=False))
if __name__=='__main__':run()
