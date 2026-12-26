"""S438. Compare alignment contrasts only after waveform-unit QA and deduplication."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from appliance_eeg import idx,interval
from script_transfer import adjust
from composition_scores import sign_test
from rotation_decomposition import save
from calibration_checks import DEST,OUT
from marker_inference import read,folds_by_subject,metrics,direction,sufficient
from overlap_scores import carriers,margin,unit,flatten,fit,project


def combine(p,persons,fit_pool,method):
    n=0
    for i,b in enumerate(persons):
        if i and persons[i-1]==b:continue
        ix=np.where(persons==b)[0]
        assert ix[0]==n
        n+=len(ix)
        v=p[b]
        if method in ('robust','active','local'):
            assert b not in (6,8,1)
            h=v[method]
        else:
            assert method in ('consensus','blind')
            train=sorted(set(fit_pool)-{1,6,8,b})
            assert len(train)>5
            scale=np.median([p[c]['scale']for c in train])if method=='blind'else v['scale']
            h=np.median([p[c]['robust']/p[c]['scale']for c in train],axis=0)*scale
        yield v['earlier']@h,v['later']@h,np.broadcast_to(h,v['earlier'].shape[:-1]+(h.shape[-1],))


def one_fold(p,X,y,who,F,method,W):
    a=np.flatnonzero(F)
    t=np.flatnonzero(~F)
    pool=set(who[a])
    assert not pool&set(who[t])
    data=list(combine(p,who,pool,method))
    A,D,H=[np.concatenate(r)for r in zip(*data)]
    C=A+D
    scale=np.sqrt(np.mean(X*X,axis=(2,3),keepdims=True))
    def frozen(z):
        return flatten(z[t])@W
    def fitted(z):
        f=flatten(z)
        return f[t]@direction([sufficient(f[a],y[a])])
    real=frozen(unit(X))
    s={'real':real,'early':frozen(A/scale),'late':frozen(D/scale),
       'compound':frozen(C/scale)}
    np.testing.assert_allclose(s['early']+s['late'],s['compound'],atol=1e-10)
    for name,z in [('clock',H+C),('earlier_clock',H+A),('later_clock',H+D),('no_later',X-D),('no_earlier',X-A)]:
        z=unit(z)
        s[name+'_refit']=fitted(z);s[name+'_frozen']=frozen(z)
    for i in range(12):
        v=np.roll(C,i,axis=1)
        key='aligned'if i==0 else 'rot%02d'%i
        s[key+'_margin']=real-frozen(v/scale)
        z=unit(X-v)
        s[key+'_frozen']=frozen(z)
        s[key+'_refit']=fitted(z)
    keep=np.delete(X,2,axis=-1)
    keep-=keep.mean(-1,keepdims=True)
    s['drop3']=fitted(unit(keep))
    keep=np.delete(X-C,2,axis=-1)
    keep-=keep.mean(-1,keepdims=True)
    s['drop3_removed']=fitted(unit(keep))
    n=np.sqrt(np.mean(C[t]**2,axis=(-2,-1)))
    q=n/scale[t,:,:,0].reshape(len(t),12)
    return s,q


def estimate(p,m,z,ix,method):
    x=carriers(m,ix)['Y']
    who=m.person.to_numpy()[ix]
    labels=z['labels'][ix]
    fold=folds_by_subject(who)
    weights=fit(unit(x),labels,fold)
    logits={}
    diag=[]
    for f,w in enumerate(weights):
        F=fold!=f
        s,v=one_fold(p,x,labels,who,F,method,w)
        for key,h in s.items():
            if key not in logits:logits[key]=np.zeros_like(labels,dtype=float)
            logits[key][~F]=h
        diag.append(pd.DataFrame(dict(person=who[~F],ix=ix[~F],method=method,relative=v.mean(1))))
    V=pd.concat(diag)
    save(OUT/(method+'_logits.npz'),ix=ix,weights=weights,**logits)
    rows=[]
    for key,v in logits.items():
        y=labels
        rows.append(pd.DataFrame(dict(person=who,ix=ix,method=method,model=key,fold=fold,
                    **metrics(v,y),margin=margin(v,y))))
    b=pd.concat(rows,ignore_index=True)
    for group in ['margin','frozen','refit']:
        q=b[b.model.str.startswith('rot')&b.model.str.endswith(group)]
        assert len(q)==11*len(ix)
        u=q.groupby(['person','ix','method','fold'],as_index=False)[['auc','recall','margin']].mean()
        u['model']='rotated_'+group
        rows.append(u)
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(OUT/(method+'_performance.csv.gz'),index=False)
    V.to_csv(OUT/(method+'_relative.csv'),index=False)
    return d,V


def run():
    _,m,z=read('bi2012')
    P={}
    for i in range(1,26):
        with np.load(DEST/('%02d.npz'%i))as a:P[i]=dict(a)
    measures=[];checks=[];deltas=[]
    for method in ('active','local','robust','consensus','blind'):
        ix=np.flatnonzero((m.phase=='online')&~m.person.isin([1]if method=='blind'else[1,6,8]))
        d,v=estimate(P,m,z,ix,method)
        t=v.groupby('person').relative.mean().to_numpy()
        ii=idx(method,[method]*len(t),seed=438)
        info=dict(method=method,people=len(t),groups=len(ix))
        checks.append(dict(**info,minimum=t.min(),maximum=t.max(),**interval(t,ii)))
        for metric in ['auc','recall','margin']:
            a=d.groupby(['person','model'])[metric].mean().unstack()
            info2=dict(**info,metric=metric)
            if metric=='margin':np.testing.assert_allclose(a.real-a.aligned_margin,a.compound,atol=1.e-10)
            for k,x in a.items():
                if not k.startswith('rot0') and not k.startswith('rot1'):
                    measures.append(dict(**info2,model=k,**interval(x.to_numpy(),ii)))
            trials=([('aligned_'+k,'rotated_'+k)for k in ('margin','refit','frozen')]+
                    [('aligned_'+k,'real')for k in ('margin','refit','frozen')]+
                    [(k,'chance')for k in ['clock_frozen','clock_refit','later_clock_refit','earlier_clock_refit',
                                            'early','late','compound']]+[('drop3_removed','drop3')])
            for k,r in trials:
                base={'auc':.5,'recall':1/6,'margin':0.}[metric]if r=='chance'else a[r]
                u=(a[k]-base).to_numpy()
                pos,neg,p=sign_test(u)
                deltas.append(dict(**info2,model=k,ref=r,pos=pos,neg=neg,p=p,**interval(u,ii)))
        print(method,info,'RMS',t.mean(),flush=True)
    for v,a in zip(deltas,adjust([q['p']for q in deltas])):v['holm']=a
    for key,V in [('performance',measures),('effects',deltas),('ratio',checks)]:tab(438,key,V)
    print(pd.DataFrame(measures).query("metric=='auc'").pivot(index='model',columns='method',values='estimate').round(5).to_string())
    print(pd.DataFrame(deltas).query("metric=='auc'and (method=='robust'or holm<.05)")[['method','model','ref','pos','neg','estimate','ci025','ci975','holm']].round(5).to_string(index=False))


if __name__=='__main__':run()
