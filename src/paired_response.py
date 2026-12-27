"""S447/S448/S454. Equal-exposure comparisons in simultaneous recordings.
Never infer which 2015b stream attended a role from the observed sign.
"""
import sys
import numpy as np
import pandas as pd
from first_order import tab
from paired_exposure import routed,OUT,GROUPS,loadfile,exposures,subset,by_pair,compare,corrected
from marker_inference import sufficient,direction,folds_by_subject,event_fit,metrics,physical_scores
from terminal_observers import density
from frozen_schedule import exact_two
from rotation_decomposition import save

def orient(x,s):
    """Recorded channel one minus two, oriented only in documented 2014b solos."""
    q=np.where(s==2,-1.,1.)
    return (x[:,0]-x[:,1])*q.reshape((len(q),)+(1,)*(x.ndim-2))

def pair_test(d):
    """Exact two-sided sign randomization. Entire pair including both sessions moves together."""
    x=np.asarray(d,dtype=float)
    n=len(x)
    if not 1<=n<=23:raise ValueError('unsupported number of paired units')
    t=abs(x.sum())
    total=1<<(n-1)
    count=0
    for i in range(0,total,8192):
        v=np.arange(i,min(i+8192,total))
        signs=1.-2*((v[:,None]>>np.arange(n))&1)
        count+=np.count_nonzero(np.abs(signs@x)>=t-1.e-12)
    return count/total

def dual_scores(score,roles):
    a=roles==1;b=roles==2
    if not np.all(a.sum(1)==2)or not np.all(b.sum(1)==2):raise ValueError('not 2+2')
    if not np.all(a.reshape(-1,2,6).sum(2)==1)or not np.all(b.reshape(-1,2,6).sum(2)==1):
        raise ValueError('family coverage')
    x=score[a].reshape(-1,2)
    y=score[b].reshape(-1,2)
    gap=x[:,:,None]-y[:,None,:]
    f=lambda z:(z>1e-10)+.5*(abs(z)<=1e-10)
    four=score[a|b].reshape(-1,4)
    truth=a[a|b].reshape(-1,4)
    return dict(auc=f(gap).mean((1,2)),margin=x.mean(1)-y.mean(1),exact=exact_two(four,truth),
                family=f(x-y).prod(1))

def solo_scores(score,roles):
    y=roles==1
    return dict(**metrics(score,y),pair=physical_scores(score,y)['pair'],
                margin=(score*y).sum(1)/2-(score*~y).sum(1)/10)

def model_mask(a,typ):
    if typ=='dual':
        return (a.kind==2)&a.good
    if typ=='solo':return (a.kind==1)&a.good&(a.session!=0)
    if typ=='together':return (a.kind==1)&a.good&(a.session==0)
    if typ=='single':return (a.kind==1)&a.good
    raise ValueError(typ)

def marker_controls(a,double):
    """All 12 scores produced before selecting roles A and B in the evaluation."""
    n=len(a.pair)
    Y=a.role==1
    g=np.eye(12)[a.clean]
    T=np.broadcast_to(np.eye(12),(n,12,12))
    D=a.D.copy()
    H=a.width
    slot=np.arange(12)%6==0
    obs=dict(first=np.broadcast_to(slot.astype(float),(n,12)),raw_delay=D.astype(float),
             raw_width=H.astype(float))
    fold=folds_by_subject(a.pair)
    for j in np.unique(fold):
        tr=fold!=j;te=~tr
        assert set(a.pair[tr]).isdisjoint(a.pair[te])
        for key,X in [('order',T),('identity',g)]:
            w=event_fit(X[tr],Y[tr])
            obs.setdefault(key,np.zeros_like(D,float))[te]=X[te]@w
        for key,X in [('width',H),('delay',D)]:
            # Separate interior and stop clocks. Missing stops contribute zero.
            z=np.zeros_like(D[te],float)
            z[:,:11]=density(X[tr,:11],Y[tr,:11],X[te,:11])
            tr1=tr&a.has_stop;te1=te&a.has_stop
            if tr1.any()and te1.any():z[a.has_stop[te],11]=density(X[tr1,11],Y[tr1,11],X[te1,11])
            obs.setdefault(key,np.zeros_like(D,float))[te]=z
    return obs

def local_heads(a,allrows,typ):
    # Secondary only. Fit to solo-designated electrodes in other pairs, or
    # to the A-vs-B contrast in all other dual-target pairs.
    f=folds_by_subject(a.pair)
    L=np.empty((len(a.pair),2,12))
    for k in np.unique(f):
        te=f==k
        tr=~np.isin(allrows.pair,a.pair[te])
        if typ in ('solo','together'):
            t=tr&model_mask(allrows,'solo')
            X=allrows.post[t,allrows.session[t]-1]
            Y=allrows.role[t]==1
        elif typ=='dual':
            t=tr&model_mask(allrows,typ)
            m=allrows.role[t]>0
            Y=(allrows.role[t]==1)[m].reshape(-1,4)
            X=(allrows.post[t,0]-allrows.post[t,1])[m].reshape(len(Y),4,-1)
        else:
            t=tr&model_mask(allrows,typ)
            X=allrows.post[t].mean(1)
            Y=allrows.role[t]==1
        assert set(allrows.pair[t]).isdisjoint(a.pair[te])
        w=direction([sufficient(X,Y)])
        L[te]=a.post[te]@w
    return L

def prepare(a,allrows,typ,W):
    primary=typ=='solo'
    double=typ=='dual'
    E=a.post@W['post'];P=a.pre@W['pre']
    s=a.session if primary else np.zeros(len(a.pair),int)
    active=np.where(s==2,1,0)
    j=np.arange(len(s))
    A=E[j,active];B=E[j,1-active]
    D=orient(E,s)
    np.testing.assert_allclose(A-B,D)
    markers=marker_controls(a,double)
    # Test two additive nuisances: held-pair learned score and a deliberately
    # extreme label oracle as algebra check only. Neither enters the EEG fit.
    oracle=99.*(a.role==1)-72.*(a.role==2)
    delta=[]
    for u in [markers['delay'],oracle]:
        value=orient(E+u[:,None,:],s)
        delta.append(np.max(abs(value-D)))
        np.testing.assert_allclose(value,D,atol=1.e-10,rtol=0.)
        np.testing.assert_array_equal(orient(np.repeat(u[:,None,:],2,axis=1),s),np.zeros_like(u))
    L=local_heads(a,allrows,typ)
    info=dict(learned_delta=delta[0],oracle_delta=delta[1],events=D.size,zero_spread=(np.ptp(D,axis=1)==0).sum(),
              exact_shared_changes=np.count_nonzero(markers['delay']-markers['delay']))
    scores=dict(contrast=D,inverted=-D,raw_sign=E[:,0]-E[:,1],
        pre=orient(P,s),first_stream=E[:,0],second_stream=E[:,1],stream_mean=E.mean(1),
        local=orient(L,s),shared_difference=markers['delay']-markers['delay'],**markers)
    if primary:scores.update(designated=A,partner=B,local_designated=L[j,active],local_partner=L[j,1-active])
    return scores,info

def summaries(d,include,typ,W):
    allrows=subset(d,include)
    a=subset(allrows,model_mask(allrows,typ))
    pred,info=prepare(a,allrows,typ,W)
    method=dual_scores if typ=='dual'else solo_scores
    if typ=='dual':
        # Secondary comparisons to the eight unflagged events only.
        base=a.role==0
        def rank(score,mask):
            x=score[mask].reshape(len(score),2)
            y=score[base].reshape(len(score),8)
            q=x[:,:,None]-y[:,None,:]
            return ((q>1e-10)+.5*(abs(q)<=1e-10)).mean((1,2))
        def compute(x):
            return dict(**method(*routed(a,x,a.role)),a_vs_other=rank(x,a.role==1),b_vs_other=rank(x,a.role==2))
    else:
        def compute(x):
            z=method(*routed(a,x,a.role))
            if a.g==GROUPS[0]:
                check=method(x,a.role)
                for key in z:np.testing.assert_allclose(check[key],z[key],rtol=0,atol=1e-10)
            return z
    stats={k:compute(v)for k,v in pred.items()}
    np.testing.assert_allclose(stats['contrast']['auc']+stats['inverted']['auc'],1)
    details=dict(pair=a.pair,source=a.source,session=a.session,ix=a.ix,role=a.role)
    return stats,details,info,a,pred

def run(g):
    d=exposures(g)
    W=loadfile(OUT/'erp.npz')
    reports=[];effects=[];checks=[];primary=[]
    for inc,keep in [('primary',d.pair!=1),('all',np.ones(len(d.pair),bool))]:
        for typ in (['solo','together']if g==GROUPS[0]else ['dual','single']):
            sta,details,info,a,pred=summaries(d,keep,typ,W)
            attrs=dict(dataset=g,sample=inc,exposure=typ)
            save(OUT/(g+'_'+inc+'_'+typ+'.npz'),**details,**pred)
            checks.append(dict(**attrs,**info))
            for setname,q in [('eligible',np.ones(len(a.pair),bool)),('matched',a.match),('clean',a.cleanfile),('chronological',a.chronological)]:
                if not q.any():continue
                if setname!='eligible'and (inc!='primary'or q.all()):continue
                meta=dict(**attrs,support=setname,groups=q.sum(),files=len(set(a.source[q])))
                for metric in sta['contrast']:
                    data={k:v[metric]for k,v in sta.items()}
                    b=by_pair(a,data,q)
                    if metric=='auc':
                        comparisons=[('contrast','shared_difference','contrast'),('pre','shared_difference','pre'),
                                ('local','shared_difference','local'),('raw_sign','shared_difference','fixed_sign')]
                        if typ=='solo':comparisons.append(('designated','partner','head_difference'))
                    else:comparisons=[]
                    z,c=compare(dict(**meta,metric=metric),b,comparisons,454)
                    reports+=z;effects+=c
                    if (metric=='auc'and inc=='primary'and setname=='eligible'and typ in ('solo','dual')):
                        first=c[0]
                        v=(b.contrast-b.shared_difference).to_numpy()
                        primary.append(dict(**first,randomization_p=pair_test(v),auc=b.contrast.mean()))
    for key,data in [('responses',reports),('effects',effects),('isolation',checks),('primary',primary)]:
        tab(454,g+'_'+key,data)
    print(g,pd.DataFrame(primary).round(6).to_string(index=False))

def report():
    from first_order import ROOT
    p=[pd.read_csv(ROOT/'results'/'S454'/(g+'_primary.csv')).iloc[0].to_dict()for g in GROUPS]
    tab(454,'primary',corrected(p))
    print(pd.DataFrame(corrected(p)).round(6).to_string(index=False))

if __name__=='__main__':
    for g in sys.argv[1:]:
        if g=='report':report()
        else:run(g)
