"""S442. Change the peer set of each waveform without changing a single event.

Only the offline stratification control reads labels. Scores are evaluated against
the original rival set after inverting the mapping. No new classification labels.
"""
import numpy as np
import pandas as pd
import sys
from first_order import BASE,tab
from marker_probes import Frozen,batch_cosine,validate_batch
from marker_inference import read,metrics,adjust
from neighbor_spans import tests
from appliance_eeg import idx,interval
from composition_scores import sign_test
from rotation_decomposition import save

OUT=BASE/'s442out'
CONTEXTS=('whole','near')
REPEATS=12


def regroup(who,y,rng,mode='whole',stratified=False):
    """Map row of joint input, column -> original flat event.

    Every event appears exactly once. Every new peer of every participating
    event comes from another repetition of this person and session.
    """
    n,k=y.shape
    init=np.arange(n*k).reshape(n,k)
    mapping=init.copy();keep=np.ones(n,bool)
    for s in np.unique(who):
        v=np.flatnonzero(who==s)
        if len(v)<k:
            keep[v]=False
            continue
        for ix in np.array_split(v,len(v)//k if mode=='near'else 1):
            h=len(ix)
            if mode=='whole':ix=rng.permutation(ix)
            # Shuffle within each original group first. In the second control
            # separate status classes before the distinct cyclic shifts.
            order=rng.random((h,k))
            if stratified:order+=y[ix].astype(float)
            row=np.take_along_axis(init[ix],order.argsort(1),axis=1)
            shift=rng.choice(h,k,replace=False)
            J=np.remainder(np.arange(h)[:,None]+shift,h)
            mapping[ix]=row[J,np.arange(k)]
    np.testing.assert_array_equal(np.sort(mapping.ravel()),init.ravel())
    a=mapping//k
    assert (who[a]==who[:,None]).all()
    assert (np.diff(np.sort(a[keep],axis=1),axis=1)>0).all()
    if stratified:np.testing.assert_array_equal(y.ravel()[mapping].sum(1),y.sum(1))
    return mapping,keep


def transport(x,mapping):
    n,k,h,c=x.shape
    assert mapping.shape==(n,k)
    z=np.empty((n*k,36),np.float32)
    for i in range(0,n,64):
        j=mapping[i:i+64]
        z[j]=batch_cosine(x.reshape(n*k,h,c)[j])
    return z.reshape(n,k,-1).astype(float)


def parity(p,rng):
    n,k=p.y.shape
    J=np.arange(n*k).reshape(n,k)[rng.permutation(n)]
    mapping=np.take_along_axis(J,rng.random((n,k)).argsort(1),1)
    v=transport(p.epochs,mapping)
    H=p.apply(v,p.w)
    err=np.max(abs(v-p.cross))
    assert err<2.e-6
    for key,x in H.items():
        np.testing.assert_allclose(x,p.scores[key],atol=2.e-5,rtol=0)
        for metric,t in metrics(x,p.y).items():
            np.testing.assert_allclose(t,metrics(p.scores[key],p.y)[metric],atol=1.e-10)
    return err


def assess(g,phase,m,z,ix):
    location=OUT/(g+'-'+phase)
    location.mkdir(exist_ok=True,parents=True)
    P=Frozen(g,phase,m,z,ix)
    assert m.iloc[ix].source.nunique()==len(np.unique(P.who))
    code=[442,45 if g=='vr'else int(g[-2:]),*map(ord,phase)]
    rng=np.random.default_rng(code)
    err=parity(P,rng)
    scorelist=[];audit=[]
    who=P.who
    n,k=P.y.shape
    valid=np.array([np.sum(who==s)>=k for s in who])
    if not valid.any():return
    meta=dict(g=g,phase=phase)
    def evaluate(value,training,context,repetition):
        for model,score in value.items():
            if model not in ('cosine','joint_cosine','single'):continue
            status=dict(**meta,training=training,context=context,model=model,repeat=repetition)
            group=pd.DataFrame(dict(person=who,**metrics(score,P.y)))
            q=group[valid].groupby('person',as_index=False).mean()
            scorelist.append(q.assign(**status))
    evaluate(P.scores,'native','native',-1)
    save(location/'native.npz',ix=ix,valid=valid,weights=P.w[0],joint=P.w[1],
                 erp=P.erp,cosine=P.scores['cosine'],full=P.scores['joint_cosine'])
    for mode in CONTEXTS:
        for stratified in [False,True]:
            key=mode+('_status'if stratified else '_blind')
            for i in range(REPEATS):
                # Same pseudorandom keys across strata for paired interventions.
                r=np.random.default_rng(code+[CONTEXTS.index(mode),i])
                mapping,use=regroup(who,P.y,r,mode,stratified)
                np.testing.assert_array_equal(valid,use)
                members=P.y.ravel()[mapping]
                np.testing.assert_array_equal(P.erp.ravel()[mapping].ravel()[mapping.ravel().argsort()],P.erp.ravel())
                C=transport(P.epochs,mapping)
                # In the single-segment graph, all newly paired epochs are
                # from other groups. Graph values are not used as model inputs.
                v=P.apply(C,P.w)
                evaluate(v,'native',key,i)
                # Refit to this particular peer exposure. Slots/labels only
                # index the original outcome loss, never a peer ordering.
                h=P.fit(C)
                R=P.apply(C,h);B=P.apply(P.cross,h)
                evaluate(R,key,key,i);evaluate(B,key,'native',i)
                save(location/(key+'-%02d.npz'%i),map=mapping.astype(np.int32),weights=h[0],joint=h[1],
                       frozen=v['joint_cosine'],retrained=R['joint_cosine'],factual=B['joint_cosine'])
                audit.append(dict(**meta,context=key,repeat=i,people=len(np.unique(who)),
                       usable_people=len(np.unique(who[valid])),groups=n,recomposed=valid.sum(),events=valid.sum()*k,
                       count_preserved=(members[valid].sum(1)==2).sum(),paired_max_error=err,
                       duplicate_events=0,self_group_pairs=0,erp_discrepancies=0))
            print(g,phase,key,'verified',valid.sum(),flush=True)
    d=pd.concat(scorelist,ignore_index=True)
    d.to_csv(location/'scores.csv.gz',index=False)
    pd.DataFrame(audit).to_csv(location/'checks.csv',index=False)
    return d,pd.DataFrame(audit)


def evaluate_all(g):
    validate_batch()
    r,m,z=read(g);rows=[];controls=[]
    for phase,subset,ix in tests(g,m,z):
        if subset!='no_pilot':continue
        a=OUT/(g+'-'+phase)
        if (a/'checks.csv').is_file()and(a/'scores.csv.gz').is_file():
            d=pd.read_csv(a/'scores.csv.gz');info=pd.read_csv(a/'checks.csv')
        else:d,info=assess(g,phase,m,z,ix)
        rows.append(d);controls.append(info)
    v=pd.concat(rows,ignore_index=True)
    stats=pd.concat(controls,ignore_index=True)
    tab(442,g+'_checks',stats)
    scores=[];changes=[]
    for phase,d in v.groupby('phase'):
        for metric in ['auc','recall']:
            V=d.pivot_table(index='person',columns=['training','context','model'],values=metric)
            assert not V.isna().any().any()
            info=dict(g=g,phase=phase,people=len(V),metric=metric)
            ii=idx(g,[g]*len(V),seed=442)
            for (tr,ctx,model),x in V.items():
                scores.append(dict(**info,train=tr,context=ctx,model=model,**interval(x.to_numpy(),ii)))
            for ctx in sorted(set(d.context)-{'native'}):
                for model in ('cosine','joint_cosine'):
                    real=V['native','native',model]
                    perturbed=V['native',ctx,model]
                    refit=V[ctx,ctx,model]
                    cross=V[ctx,'native',model]
                    base=V['native','native','single']if model=='joint_cosine'else (.5 if metric=='auc'else 1/6)
                    for key,b in [('frozen_loss',real-perturbed),('refit_loss',real-refit),('test_only_gain',perturbed-base),
                             ('refit_gain',refit-base),('back_transfer',cross-base),('interaction',real-perturbed-cross+refit)]:
                        v=b.to_numpy()
                        pos,neg,p=sign_test(v)
                        changes.append(dict(**info,context=ctx,model=model,contrast=key,pos=pos,neg=neg,p=p,
                                        **interval(v,ii)))
    for q,c in zip(changes,adjust([a['p']for a in changes])):q['holm']=c
    tab(442,g+'_scores',scores);tab(442,g+'_effects',changes)
    print(pd.DataFrame(changes).query("model=='joint_cosine' and metric=='auc'and contrast in ['frozen_loss','refit_loss','refit_gain']").round(5).to_string(index=False))


if __name__=='__main__':
    for g in sys.argv[1:]:evaluate_all(g)
