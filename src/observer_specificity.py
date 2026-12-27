"""S469. A matched stream-swap assessment of observer specificity.
Calibration sees only the task-designated stream from the remaining pairs.
"""
from types import SimpleNamespace
import sys
import numpy as np
import pandas as pd
from first_order import tab,BASE
from marker_inference import metrics,physical_scores,event_fit
from terminal_observers import density
from paired_exposure import OUT as FROZEN,exposures,subset,loadfile,routed,by_pair,compare,corrected
from paired_response import model_mask
from command_parity import hist
from rotation_decomposition import save

OUT=BASE/'s469out'

def log_clock(x,y,z,hidden,ref=False):
    llr=hist if ref else density
    if hidden:return llr(x,y,z)
    out=np.empty(z.shape,dtype=float)
    out[:,:11]=llr(x[:,:11],y[:,:11],z[:,:11])
    out[:,11:]=llr(x[:,11:],y[:,11:],z[:,11:])
    return out

def calibrate(erp,x,y,pairs,hidden):
    """External ERP is independent of all paired data. Cross-fit the new timing head."""
    if erp.shape!=x.shape or x.shape!=y.shape:raise ValueError('input shapes')
    if len(set(pairs))<2:raise ValueError('not enough independent training pairs')
    v=np.full(erp.shape,np.nan)
    for held in sorted(set(pairs)):
        q=pairs==held
        v[q]=log_clock(x[~q],y[~q],x[q],hidden)
    assert np.isfinite(v).all()
    return event_fit(np.stack([erp,v],axis=-1),y)

def arranged(a,w):
    if not np.isin(a.session,[1,2]).all():raise ValueError('documented solo sessions only')
    z=a.post@w
    j=np.arange(len(a.pair))
    first=a.session-1
    E=np.stack([z[j,first],z[j,1-first]],axis=1)
    L=np.stack([a.lag[j,first],a.lag[j,1-first],a.lag[:,2],a.lag[:,3]],axis=1)
    if not a.has_stop.all()or not (a.D>0).all():raise ValueError('predeclared complete clock required')
    return E,L

def scores(a,W):
    e,z=arranged(a,W)
    truth=a.role==1
    S=dict(erp=e.copy(),uniform=np.zeros_like(e))
    coeff=[];checks=[]
    for group in sorted(set(a.pair)):
        te=a.pair==group;tr=~te
        assert set(a.source[te]).isdisjoint(a.source[tr])
        assert set(a.session[te])=={1,2}
        for hidden,name in [(False,'explicit'),(True,'hidden')]:
            x=z[:,0]if hidden else a.D
            w=calibrate(e[tr,0],x[tr],truth[tr],a.pair[tr],hidden)
            coeff.append(dict(group=group,method=name,n_train=tr.sum(),n_test=te.sum(),
                       erp=w[0],timing=w[1],pairs=len(set(a.pair[tr]))))
            def compute(X):
                v=log_clock(x[tr],truth[tr],X,hidden)
                # An alternative count-based implementation for every held observation.
                alt=log_clock(x[tr],truth[tr],X,hidden,True)
                np.testing.assert_allclose(v,alt,rtol=0,atol=1e-11)
                return v
            def output(k,v):
                S.setdefault(k,np.full_like(e,np.nan))[te]=v
            H=np.stack([compute(z[te,j]) for j in range(2)],axis=1)if hidden else np.repeat(compute(x[te])[:,None],2,axis=1)
            base=w[0]*e[te]
            out=base+w[1]*H
            neutral=np.repeat(H.reshape(-1,2,2,6).mean(-1),6,axis=-1)
            output(name+'_only',H)
            output(name+'_joint',out)
            # Preserve the original family-balanced marginalization for
            # 36-way choices. ROC across the two families needs a *single*
            # all-event constant; the family-specific intercept may change ROC.
            output(name+'_neutral',base+w[1]*neutral)
            output(name+'_all_neutral',base+w[1]*H.mean(axis=2,keepdims=True))
            if hidden:
                for j,arm in [(2,'gaussian'),(3,'disjoint')]:
                    v=compute(z[te,j])[:,None,:]
                    output(arm+'_only',np.repeat(v,2,axis=1))
                    output(arm+'_joint',base+w[1]*v)
            common=w[1]*H.mean(axis=1,keepdims=True)
            same=base+common
            output(name+'_common',same)
            err=np.max(abs((same[:,0]-same[:,1])-(base[:,0]-base[:,1])))
            assert err<1.e-10
            checks.append(dict(method=name,common_max_error=err,observed_nonidentical_gaps=(H[:,0]!=H[:,1]).sum(),
                                 n=te.sum(),events=H[:,0].size))
    assert all(np.isfinite(q).all()for q in S.values())
    return S,pd.DataFrame(coeff),pd.DataFrame(checks)

def winner(q):
    a=q.reshape(-1,2,6)
    t=np.isclose(a,a.max(2,keepdims=True),atol=1.e-10,rtol=0)
    return (t[:,0,:,None]&t[:,1,None,:]).reshape(-1,36)

def evaluate(a,S):
    allscores=[];alleff=[];main=[];swaps=[];qa=[]
    truth=a.role==1
    metrics_list={}
    for name,x in S.items():
        z={}
        for label,v in [('designated',x[:,0]),('partner',x[:,1]),('difference',x[:,0]-x[:,1])]:
            u,y=routed(a,v,truth)
            y0=metrics(u,y)['auc']
            hp=physical_scores(u,y)['pair']
            z[label]=dict(auc=y0,pair=hp)
            if (name.endswith('_neutral')or name=='disjoint_joint')and label!='difference':
                orig=S['erp'][:,int(label=='partner')]
                before,_=routed(a,orig,truth)
                achange=np.count_nonzero(y0!=metrics(before,y)['auc'])
                if name.endswith('all_neutral')and achange:raise ValueError('full marginalization changed ROC')
                qa.append(dict(arm=name,stream=label,all_groups=len(hp),changed_auc=achange,
                       changed_top=np.any(winner(u)!=winner(before),axis=1).sum()))
        metrics_list[name]=z
        one,_=routed(a,x[:,0],truth);two,_=routed(a,x[:,1],truth)
        same=np.all(winner(one)==winner(two),axis=1)
        h1=z['designated']['pair'];h2=z['partner']['pair']
        swaps.append(dict(method=name,repetitions=len(h1),same_top=same.sum(),
            designated_higher=(h1>h2).sum(),partner_higher=(h1<h2).sum(),
            different_equal_hit=(~same&(h1==h2)).sum(),
            both_correct_unique=((h1==1)&(h2==1)).sum()))
    for metric in ['auc','pair']:
        for who in ['designated','partner','difference','designated_minus_partner']:
            if who=='designated_minus_partner':
                q={k:z['designated'][metric]-z['partner'][metric]for k,z in metrics_list.items()}
            else:q={k:z[who][metric]for k,z in metrics_list.items()}
            b=by_pair(a,q)
            comparisons=[(m+'_joint','erp',m)for m in ('explicit','hidden','gaussian','disjoint')]
            comparisons.extend([('hidden_joint','gaussian_joint','measured_minus_common'),
             ('explicit_common','erp','common_explicit'),('hidden_common','erp','common_hidden')])
            sc,ef=compare(dict(observer=who,metric=metric,groups=len(a.pair),sessions=len(set(a.source))),b,comparisons,469)
            allscores+=sc;alleff+=ef
            if who=='partner':main+=ef[:2]
    assert len(main)==4
    return dict(accuracy=allscores,changes=alleff,primary=corrected(main),swap=swaps,neutral=qa)

def run():
    d=exposures('bi2014b')
    a=subset(d,(d.pair!=1)&model_mask(d,'solo'))
    assert set(a.pair)==set(range(2,20))and len(a.pair)==724
    assert set(a.session)=={1,2}
    W=loadfile(FROZEN/'erp.npz')['post']
    S,cf,checks=scores(a,W)
    # Mutate all partner waveforms (including all other participants) and
    # recompute. Training and designated scores must be identical.
    b=SimpleNamespace(**vars(a))
    i=np.arange(len(a.pair));peer=2-a.session
    b.post=a.post.copy();b.lag=a.lag.copy()
    b.post[i,peer]*=-3;b.lag[i,peer]=0
    Z,cf2,_=scores(b,W)
    np.testing.assert_array_equal(cf.to_numpy(),cf2.to_numpy())
    for name,q in S.items():
        # Common averaged hidden term intentionally uses both stream estimates.
        if name!='hidden_common':np.testing.assert_array_equal(Z[name][:,0],q[:,0])
    save(OUT/'predictions.npz',pair=a.pair,session=a.session,ix=a.ix,Y=a.role,code=a.clean,**S)
    cf.to_csv(OUT/'weights.csv',index=False)
    rep=evaluate(a,S)
    for k,v in rep.items():tab(469,k,v)
    tab(469,'audit',checks.groupby('method').agg(events=('events','sum'),exposures=('n','sum'),
          max_common_error=('common_max_error','max'),nonidentical=('observed_nonidentical_gaps','sum')).reset_index())
    meta=cf.groupby('method').agg(n=('group','size'),min_erp=('erp','min'),max_erp=('erp','max'),
               min_context=('timing','min'),max_context=('timing','max')).reset_index()
    meta['partner_mutation_changes']=0
    tab(469,'calibration',meta)
    p=pd.DataFrame(rep['accuracy'])
    print(p.pivot(index='method',columns=['observer','metric'],values='estimate').round(4).to_string())
    print(pd.DataFrame(rep['primary']).round(6).to_string(index=False))

if __name__=='__main__':run()
