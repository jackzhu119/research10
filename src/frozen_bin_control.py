"""S482. Hold ERP evidence and the fitted joint head fixed, intervene on sample order."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from marker_inference import read,metrics,adjust,folds_by_subject,sufficient,direction,event_fit
from marker_views import CFG
from neighbor_spans import tests
from paired_exposure import exposures,subset,by_pair,routed,loadfile,OUT as SOURCE
from paired_response import model_mask,orient,dual_scores,solo_scores
from composition_scores import sign_test
from appliance_eeg import idx,interval
from rotation_decomposition import save
from directional_bins import views,SINGLE,BOTH,primary_set,person_means
from bin_control import graph,fixed_map,physical

OUT=BASE/'s482out'
READ=['erp','graph','graph_perm','joint','joint_perm','joint_gaussian','joint_clock','graph_gaussian']


def fit(who,Y,B,G):
    who=np.asarray(who)
    f=folds_by_subject(who)
    cache=[sufficient(B[f==j],Y[f==j])for j in range(5)]
    pred={k:np.full(Y.shape,np.nan)for k in READ}
    models=[];linear=[];outer=[]
    for h in range(5):
        tr=np.flatnonzero(f!=h)
        te=np.flatnonzero(f==h)
        if set(who[tr])&set(who[te]):raise ValueError('test person included')
        def axis(j):
            return direction([v for i,v in enumerate(cache)if i not in (j,h)])
        w=axis(h)
        projected=np.empty(Y.shape)
        projected[te]=B[te]@w
        for j in range(5):
            if j!=h:projected[f==j]=B[f==j]@axis(j)
        pred['erp'][te]=projected[te]
        a=event_fit(G['real'][tr],Y[tr])
        x=np.concatenate([projected[:,:,None],G['real']],axis=2)
        b=event_fit(x[tr],Y[tr])
        models.append(b);linear.append(a);outer.append(w)
        for tag,ex in [('real',''),('perm','_perm'),('gaussian','_gaussian'),('clock','_clock')]:
            r=G[tag][te]
            if tag!='clock':pred['graph'+ex][te]=r@a
            pred['joint'+ex][te]=projected[te]*b[0]+r@b[1:]
    if any(not np.isfinite(a).all()for a in pred.values()):raise ArithmeticError('unscored event')
    extra=dict(erp_vectors=np.stack(outer),graph_vectors=np.stack(linear),
               joint_vectors=np.stack(models),fold=f)
    return pred,extra


def verify_prior(g,name,v):
    old=pd.read_csv(ROOT/'results'/'S434'/(g+'_replay.csv'))
    prior=old[(old.phase==name)&(old.view=='real')&(old.metric=='auc')].set_index('model').estimate
    return {k:abs(v[k]-prior[h])for k,h in [('erp','single'),('graph','graph_real'),('joint','joint_graph')]}


def summary(person,mode,pred,Y):
    return pd.DataFrame(dict(unit=person,phase=mode,session=1,
          **{k:metrics(v,Y)['auc']for k,v in pred.items()}))


def single(g):
    _,m,z=read(g)
    bank=views(g,m.source,m['index'],['D','changed','gaussian','ticks','post'])
    fs=CFG[g][0]
    w=fixed_map(fs)[1][-1]
    measured=graph(bank['D'][:,0],w)
    np.testing.assert_array_equal(measured,z['links'])
    fields=dict(real=measured,perm=graph(bank['changed'][:,0],w),
                gaussian=graph(bank['gaussian'],w),
                clock=graph(np.stack([physical(t,fs)for t in bank['ticks']]),w))
    rows=[];trace=[]
    for phase,subset_id,ix in tests(g,m,z):
        if subset_id!='no_pilot':continue
        who=m.person.to_numpy()[ix]
        Y=z['labels'][ix];G={k:v[ix].astype(float)for k,v in fields.items()}
        b=bank['post'][ix,0]
        pred,info=fit(who,Y,b,G)
        rec=summary(who,phase,pred,Y)
        rows.append(rec)
        if np.array_equal(b,z['post'][ix]):native=rec
        else:
            p,_=fit(who,Y,z['post'][ix],G)
            native=summary(who,phase,p,Y)
        prev=native.groupby('unit')[READ].mean().mean()
        v=rec.groupby('unit')[READ].mean().mean()
        err=verify_prior(g,phase,prev)
        if max(err.values())>1.e-8:raise AssertionError((g,phase,err))
        def neq(a,b):return int(np.sum(np.any(a!=b,axis=1)))
        trace.append(dict(release=g,phase=phase,groups=len(Y),people=len(set(who)),
             previous_max_error=max(err.values()),native_erp=prev.erp,native_joint=prev.joint,
             canonical_delta=float(abs(prev.erp-v.erp)),canonical_delta_joint=float(abs(prev.joint-v.joint)),
             changed_vs_erp_auc=(abs(rec.joint_perm-rec.erp)>1.e-10).sum(),
             clock_diff=neq(pred['joint'],pred['joint_clock']),
             gaussian_diff=neq(pred['joint'],pred['joint_gaussian']),
             graph_after_nonconstant=int((np.ptp(pred['graph_perm'],axis=1)>0).sum()),
             joint_erp_min=float(info['joint_vectors'][:,0].min())))
        save(OUT/(g+'_'+phase+'.npz'),ordinal=ix,unit=who,Y=Y,**pred,**info)
    pd.concat(rows,ignore_index=True).to_csv(OUT/(g+'.csv.gz'),index=False)
    pd.DataFrame(trace).to_csv(OUT/(g+'_checks.csv'),index=False)
    print(g,'scored',sum(r['groups']for r in trace),flush=True)


def paired(g):
    source=exposures(g)
    b=views(g,source.source,source.ix,['post','D','changed'])
    selection='solo'if g==BOTH[0]else 'dual'
    u=model_mask(source,selection)&(source.pair!=1)
    a=subset(source,u)
    w=loadfile(SOURCE/'erp.npz')['post']
    def get_scores(post):
        s=a.session if selection=='solo'else np.zeros(len(a.pair),int)
        raw=post@w
        dif=orient(raw,s)
        method=solo_scores if selection=='solo'else dual_scores
        score=method(*routed(a,dif,a.role))['auc']
        return dif,score
    v,old=get_scores(a.post)
    # S480 verified feature equality on every sensor in the two views.
    z,canonical=get_scores(b['post'][u])
    native=by_pair(a,dict(auc=old)).auc
    matched=by_pair(a,dict(auc=canonical)).auc
    for name in ('D','changed'):
        graph_array=b[name][u]
        if graph_array.shape[1]!=2:raise ValueError('paired stream count')
    target=pd.read_csv(ROOT/'results'/'S454'/(g+'_responses.csv'))
    ref=target[(target['sample']=='primary')&(target.support=='eligible')&(target.metric=='auc')
          &(target.exposure==selection)&(target.method=='contrast')].estimate.item()
    np.testing.assert_allclose(native.mean(),ref,rtol=0,atol=1.e-10)
    I=idx(g,np.zeros(len(native)),seed=482)
    k=interval((matched-native).to_numpy(),I)
    result=dict(release=g,phase=selection,groups=len(a.pair),pairs=len(native),
        published=ref,native=native.mean(),canonical=matched.mean(),
        paired_graph_diff=int((b['D'][u,0]!=b['D'][u,1]).any((1,2)).sum()),
        paired_changed_diff=int((b['changed'][u,0]!=b['changed'][u,1]).any((1,2)).sum()),
        native_to_canonical_changes=int(np.sum(abs(old-canonical)>1.e-10)),
        native_max_score_error=float(abs(v-z).max()),**k)
    save(OUT/(g+'_paired.npz'),pair=a.pair,session=a.session,native=v,common=z,
         native_auc=old,canonical_auc=canonical)
    pd.DataFrame([result]).to_csv(OUT/(g+'_paired.csv'),index=False)
    print(g,selection,len(a.pair),len(native),flush=True)


def report():
    rows=[];checks=[];conditions=[];primary=[];effects=[]
    for g in SINGLE:
        d=pd.read_csv(OUT/(g+'.csv.gz'))
        checks.append(pd.read_csv(OUT/(g+'_checks.csv')))
        q=d[primary_set(g,d.phase)]
        for phase,a in [('pooled_within_unit',q),*d.groupby('phase')]:
            b=person_means(a,READ)
            meta=dict(release=g,phase=phase,units=len(b),rosters=len(a))
            I=idx(g,[0]*len(b),seed=482)
            storage=rows if phase=='pooled_within_unit'else conditions
            for k in READ:storage.append(dict(**meta,model=k,**interval(b[k].to_numpy(),I)))
            for l,r in [('joint','joint_perm'),('joint','erp'),('graph','graph_perm')]:
                c=(b[l]-b[r]).to_numpy()
                pos,neg,p=sign_test(c)
                rec=dict(**meta,left=l,right=r,pos=pos,neg=neg,p=p,**interval(c,I))
                effects.append(rec)
                if phase=='pooled_within_unit'and r=='joint_perm':primary.append(rec.copy())
    assert len(primary)==5
    for a,b in zip(primary,adjust([x['p'] for x in primary])):a['holm']=b
    tab(482,'primary',primary)
    tab(482,'effects',effects)
    tab(482,'scores',rows);tab(482,'conditions',conditions)
    tab(482,'checks',pd.concat(checks,ignore_index=True))
    tab(482,'paired',pd.concat([pd.read_csv(OUT/(g+'_paired.csv'))for g in BOTH],ignore_index=True))
    print(pd.DataFrame(rows).pivot(index='release',columns='model',values='estimate').round(5).to_string())
    print(pd.DataFrame(primary)[['release','units','rosters','estimate','ci025','ci975','holm']].to_string(index=False))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    for g in sys.argv[1:]:
        if g=='summary':report()
        elif g in BOTH:paired(g)
        else:single(g)
