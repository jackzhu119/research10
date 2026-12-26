"""S368. Conditional randomization removes one power contraction.

Write X=M+P E and Y=M+Q F in matched item order. M,E,F are n by k
fixed matrices, centered across rows. They can result from subtracting
the pass means, and E,F may be jointly random if we condition on them.
P,Q are independent uniform row permutations, independent of everything
conditioned upon. Thus temporal dependence, heteroscedasticity by time
slot, and even duplicate time effects across passes are permitted.
Item-linked noise, sequence effects, dependence between the permutations,
item-specific stimulus versions and changing gain are not covered.

Notation S=M'M/n, Sx=E'E/n, Sy=F'F/n. d=n-1. Use
 A=tr(X'Y/n)^2, B=tr((X'Y/n)^2), U=tr(X'X Y'Y)/n^2,
 b=tr(S^2), v=tr(S(Sx+Sy)+Sx Sy).
Then
 E[U]=b+v, E[B]=b+v/d, E[A]=tr(S)^2+v/d.
Indeed for centered errors the second-product tensor at rows i,j
is (delta_ij-1/n)*n*Sx/d (and similarly Sy). In the pure noise
term, contracting two such projections produces trace d. The single
error-pair terms use the identity action on M and give tr(S*Sx)/d
or tr(S*Sy)/d for each of B and A. All terms linear in just one of
the permuted errors average to zero. Consequently for n>=3
 Bfix=(d*B-U)/(d-1),  Afix=A-B+Bfix
are unbiased for the two fixed-panel targets. Also E B under fresh
independent realignment of one observed panel against the other is
exactly U/d by taking M=0. This last identity needs NO claim about
how the data were acquired. Bfix=d/(d-1)*(B-U/d) is its rescaled
residual. A signed estimate may be negative. No ratio is unbiased
by virtue of these identities. All reported normalized scores use
the same data-dependent descriptive scale as S308.

In contrast, with arbitrary item-specific additive measurement errors,
the four-repetition obstruction S306 applies. An equal-covariance
second-moment model across centered items, with uncorrelated
first- and factored second-product tensors across views, also
suffices here. This condition is stronger than merely common marginal
variance if the timeline is aligned across passes. This construction
does not remove arbitrary serial carryover. The complete paired
stimulus estimator S307 targets a different polynomial.
"""
from itertools import combinations,permutations
import sys
import numpy as np
import pandas as pd
from measure_source import BASE,ROOT
from spectral_bridge import center,bridge
from inverse_panels import eeg
from order_external import load
from order_records import N
from stats_common import describe,holm
PAIR=list(combinations(range(4),2))
def trace(c):return c.trace(axis1=-1,axis2=-2)
def dot(a,b):return np.sum(a*b,axis=(-2,-1))
def correct(x,y):
    x=center(x);y=center(y)
    n=x.shape[-2];d=n-1
    if d<2:raise ValueError('at least three items')
    h=x.swapaxes(-1,-2)@y/n
    a=trace(h)**2;b=dot(h,h.swapaxes(-1,-2))
    U=dot(x.swapaxes(-1,-2)@x,y.swapaxes(-1,-2)@y)/n**2
    r=(d*b-U)/(d-1)
    return dict(ordinary=b,square=a,expected=U/d,corrected=r,sqfix=r+a-b)
def checks():
    # Fixed raw integer arrays. Simultaneous independent reassignments.
    gen=np.random.default_rng(368)
    for n in range(3,6):
        p=np.array(list(permutations(range(n))));r=len(p);a=np.repeat(p,r,axis=0);b=np.tile(p,(r,1))
        for k in (1,2,4):
            cond=gen.integers(-4,5,(n,k)).astype(float)
            A=gen.integers(-5,6,(n,k));B=gen.integers(-5,6,(n,k))
            for i,(M,E,F)in enumerate([(cond,A,B),(cond,A,A),(cond*0,A,A),(cond,A*0,B),(cond,A*0,A*0)]):
                s=center(M).T@center(M)/n
                target=np.sum(s*s);q=np.trace(s)**2
                v=correct(M+E[a],M+F[b]);z={key:np.mean(x)for key,x in v.items()}
                err=max(abs(z['corrected']-target),abs(z['sqfix']-q))
                assert err<1.e-8
                if i==2:assert abs(z['expected']-z['ordinary'])<1.e-9
                wrong=np.mean(correct(M+E[p],M+F[p])['corrected'])
                # Timeline -> item permutation is a. Previous timeline
                # stimulus r-1 has identity argsort(a)[r-1]; zero at first.
                def lag(a):
                    prev=M[np.argsort(a,axis=1)[np.arange(len(a))[:,None],a-1]]
                    return M+prev*(a[:,:,None]>0)
                laggap=np.mean(correct(lag(a),lag(b))['corrected'])-target
                yield dict(n=n,k=k,i=i,cases=len(a),power=target,raw=z['ordinary'],
                           actual=z['corrected'],expected=z['expected'],error=err,
                           common_bias=wrong-target,previous_bias=laggap)
def quartets(x):
    # (...,4,n,k) centered. Contract on feature dimension only.
    n=x.shape[-2]
    assert x.shape[-3]==4
    c=np.einsum('...inh,...jng->...ijhg',x,x)/n
    diag=np.diagonal(c,axis1=-4,axis2=-3).swapaxes(-1,-2).swapaxes(-2,-3)
    lev=trace(diag).mean(-1)
    out=[];dval={}
    for i,j in PAIR:
        h=c[...,i,j,:,:]
        A=trace(h)**2;B=dot(h,h.swapaxes(-1,-2));U=dot(diag[...,i,:,:],diag[...,j,:,:])
        dval[i,j]=(x[...,i,:,:]*x[...,j,:,:]).sum(-1)
        D=(dval[i,j]**2).mean(-1)
        out.append([A,B,U,bridge(A,B,D,n,U)])
    a,b,u,l=np.mean(np.array(out),axis=0)
    z=[]
    for (i,j),(g,h)in zip(PAIR[:3],PAIR[::-1]):
        t=.5*(dot(c[...,i,g,:,:],c[...,j,h,:,:])+dot(c[...,i,h,:,:],c[...,j,g,:,:]))
        z.append([trace(c[...,i,j,:,:])*trace(c[...,g,h,:,:]),t,(dval[i,j]*dval[g,h]).mean(-1)])
    a4,b4,d4=np.mean(np.array(z),axis=0)
    return dict(single=lev,raw=b,corrected=((n-1)*b-u)/(n-2),permutation=u/(n-1),
           square=a,sqfix=a-b+((n-1)*b-u)/(n-2),square4=a4,paired=l,paired4=bridge(a4,b4,d4,n,b4),
           four=b4,area=.5*(a-b),area4=.5*(a4-b4),zero=b*0,trace_overlap=u)
def score(x,swap=False):
    x=center(x)/np.sqrt(x.shape[-1]);m=len(x)//8
    if m<1:raise ValueError('quartets')
    x=x[:8*m];half=x.reshape(2,4,m,*x.shape[1:])
    test=half[int(swap)].swapaxes(0,1)
    ref=half[1-int(swap)].mean(axis=1)
    z=quartets(test);r=quartets(ref);s=z['single'].mean()
    assert s>0
    a={name:v.mean()/s**2 for name,v in z.items()if name!='single'}
    a.update(dict(ref=r['four']/s**2,single=s,n=x.shape[1],blocks=m))
    for key in ('raw','corrected','paired','four','zero'):
        a[key+'_loss']=np.mean(((z[key]-r['four'])/s**2)**2)
        a[key+'_pool']=((z[key].mean()-r['four'])/s**2)**2
    a['paired_own']=np.mean(((z['paired']-r['paired4'])/s**2)**2)
    a['gap']=a['raw']-a['four']
    a['residual']=a['corrected']-a['four']
    a['misalignment']=a['gap']-a['permutation']
    a['gain']=a['raw_loss']-a['corrected_loss']
    return a
def dataset(k):
    if k=='speed':
        assert (ROOT.parent/'scratch/drive/jobs/Speed-Features-322.reassembled').is_file()
        for r in ('5Hz','20Hz'):
            for j in range(16):yield r,j,eeg(r,j)
    elif k=='things':
        for j in range(10):yield 'things',j,eeg('things',j)
    elif k in ['on007964','on004252']:
        assert (ROOT.parent/f'scratch/drive/jobs/Views-{k}-331.reassembled').is_file()
        for j in range(1,N[k]+1):
            for name,t in load(BASE,k,j):
                s=t.s.reshape(-1,t.n);i=s.argsort(axis=1)
                assert (np.sort(s)==np.arange(t.n)).all()
                align=lambda y:np.take_along_axis(y.reshape(*s.shape,-1),i[:,:,None],axis=1)
                yield name,j,dict(pre=align(t.x),post=align(t.y))
    else:raise ValueError(k)
def rows(k):
    for name,j,z in dataset(k):
        for view,x in list(z.items())+[('change',z['post']-z['pre'])]:
            for avg in (False,True):
                v=x-x.mean(-1,keepdims=True)if avg else x
                for swap in (False,True):
                    yield dict(source=name,person=j,view=view,avg=avg,swap=swap,**score(v,swap))
def transfer(h):
    s=h[(h.view=='post')&(~h.avg)&(~h.swap)]
    t=s.pivot(index='person',columns='source',values=['permutation','gap','gain'])
    tests=[]
    for a in ['permutation','gap']:
        u=(t[a,'rotation20']-t[a,'rotation5']).dropna()
        assert len(u)==16
        tests.append(dict(test='speed_'+a,**describe(u)))
    for a in ['concept','rotation20']:
        u=t['gain',a].dropna()
        assert len(u)==(19 if a=='concept'else 16)
        tests.append(dict(test='gain_'+a,**describe(u)))
    v=pd.DataFrame(tests);v['holm_sign_p']=holm(v.sign_p)
    return v
def run(k):
    out=ROOT/'results/S368';out.mkdir(exist_ok=True)
    d=BASE/'s368out';d.mkdir(exist_ok=True)
    if k=='check':
        t=pd.DataFrame(checks());t.to_csv(out/'enumerate.csv',index=False)
        assert t.common_bias.abs().max()>1 and t.previous_bias.abs().max()>1
        print('cases',len(t),t.cases.sum(),'err',t.error.max(),t.common_bias.abs().max(),t.previous_bias.abs().max())
        from measure_geometry import quartets as old
        gen=np.random.default_rng(401)
        for x in (gen.normal(size=(4,10,3)),gen.normal(size=(4,5,11))):
            a=old(x);b=quartets(center(x))
            for j,l in [('power2','raw'),('power4','four'),('area4','area4'),('single','single'),
                        ('paired4','paired4'),('square4','square4'),('paired2','paired')]:
                np.testing.assert_allclose(a[j],b[l],atol=1.e-9)
        return
    h=pd.DataFrame(rows(k))
    group=['source','view','swap','avg']
    g=h.groupby(group)
    a=g[[x for x in h if x not in group+['person']]].mean()
    a['units']=g.person.nunique()
    a['better']=g.gain.agg(lambda v:(v>0).sum());a['positive']=g.corrected.agg(lambda v:(v>0).sum())
    a['beats_zero']=g.apply(lambda y:np.sum(y.corrected_loss<y.zero_loss),include_groups=False)
    a['corr_gap']=g.apply(lambda y:y.gap.corr(y.permutation),include_groups=False)
    a['rmse_before']=g.gap.agg(lambda y:np.sqrt(np.mean(y*y)))
    a['rmse_after']=g.residual.agg(lambda y:np.sqrt(np.mean(y*y)))
    a=a.reset_index()
    if k=='speed':
        v=pd.read_csv(ROOT/'results/S322/quartets.csv')
        w=a[~a.avg].copy();w['stage']=np.where(w.swap,'swapped','first')
        v=v.merge(w,left_on=['group','view','stage'],right_on=['source','view','stage'])
        assert len(v)==8
        for j,l in [('scaled_power2','raw'),('scaled_power4','four'),('scaled_paired2','paired'),
                ('scaled_area2','area'),('scaled_area4','area4'),('scaled_gap_power','gap'),
                ('scaled_plug_loss','raw_loss'),('scaled_correct_loss','four_loss'),
                ('scaled_full_loss','paired_own')]:
            np.testing.assert_allclose(v[j],v[l],atol=1.e-10,rtol=1.e-7)
    a.to_csv(out/f'{k}.csv',index=False)
    h.to_csv(d/f'{k}.csv',index=False)
    print(a[~a.swap&~a.avg][['source','view','gap','permutation','residual','corr_gap',
           'raw_loss','corrected_loss','zero_loss','four_loss','better','beats_zero']].to_string(index=False))
    paths=[d/(i+'.csv')for i in ['on004252','on007964']]
    if k in ['on004252','on007964']and all(f.exists()for f in paths):
        v=transfer(pd.concat([pd.read_csv(f)for f in paths]))
        v.to_csv(out/'tests.csv',index=False);print(v[['test','positive','negative','estimate','holm_sign_p']])
if __name__=='__main__':
    for k in sys.argv[1:]:run(k)
