"""S641. Verify design neutrality and preservation of the locked AUC inputs."""
from pathlib import Path
from hashlib import sha256
import sys,pandas as pd,numpy as np
from design_pairs import METHODS,evaluate
from keyboard_portability import current,design_only,join,BASE,ROOT,digest,tab,OLD,save
from vote_forecast import fingerprint,SAMPLES,S605
from likelihood_forecast import panels
from scipy.stats import rankdata
from rest_compare import assess,holm

OUT=BASE/'s641pair'
SCORED=BASE/'s641result'
HEADS=('size','legacy','local','size_then_legacy','size_then_local')


def take(a,s,old):
    assert np.ptp(a.sum(0))==0
    units=a.sum(1)
    # Break size ties only by the exact rank of an existing model.
    q=rankdata(s,axis=1,method='average')
    w=units*(len(a)+1)+q
    metrics=evaluate(a,np.vstack([units,s,w]))
    hit=metrics['hits'];den=metrics['mass']
    assert (den[0]>0).all()
    np.testing.assert_allclose(hit[0,1:3]/den[0],old,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(hit[1].sum(1)*2,den[1].sum(),rtol=2.e-13)
    np.testing.assert_array_equal(hit[2,0]*2,den[2])
    np.testing.assert_array_equal(hit[2,1:3],hit[2,3:5])
    if np.ptp(units)==0:
        for x in metrics.values():
            np.testing.assert_array_equal(x,np.broadcast_to(x[0],x.shape))
    return metrics


def seal(write=False):
    tags=sorted((OUT/'all').glob('*.npz'))
    assert len(tags)==326
    row=digest(tags+[OUT/'control.csv'])
    if write:tab(641,'seal',[row])
    else:assert row==pd.read_csv(ROOT/'results/S641/seal.csv').iloc[0].to_dict()


def predict():
    assert fingerprint()==pd.read_csv(ROOT/'results/S621/seal.csv').iloc[0].to_dict()
    u=pd.read_csv(OLD/'checks.csv',usecols=['key','j','digest']).set_index(['key','j'])
    logs=[]
    for meta,d,previous in panels():
        k=meta['key']
        with np.load(SAMPLES/(k+'.npz'))as z:new=z['scores']
        with np.load(OLD/'keys'/(k+'.npz'))as z:old=z['auc'][:,0]
        x=d['table']
        data=[]
        for j,a in enumerate(x):
            assert sha256(a.astype('u1').tobytes()).hexdigest()==u.loc[(k,j),'digest']
            data.append(take(a,np.stack([previous[j],new[j]]),old[j]))
        save(OUT/'all'/(k+'.npz'),**{h:np.stack([t[h]for t in data])for h in data[0]})
        logs.append(dict(panel=meta['panel'],file=k,commands=len(x),keys=x.shape[2],
            equal=int((np.ptp(x.sum(2),axis=1)==0).sum()),values=old.size))
        if len(logs)%100==0:print('verified',len(logs),flush=True)
    assert sum(q['commands']for q in logs)==5324
    for job in current():
        k=join(*job);a=design_only(job[0],k)
        # With constant size, d(i,j)==d(j,i) for every pair, so every
        # possible target discordance has weight one. No need for EEG.
        assert np.all(np.ptp(a.sum(2),axis=1)==0)
        logs.append(dict(panel=job[0],file=k,commands=len(a),keys=a.shape[2],equal=len(a),values=0))
    assert sum(q['commands']for q in logs)==7736 and len(logs)==572
    pd.DataFrame(logs).to_csv(OUT/'control.csv',index=False)
    seal(True)


def score():
    seal()
    from unlit_score import target_map
    trial=target_map()
    SCORED.mkdir(exist_ok=True)
    controls=pd.read_csv(OUT/'control.csv')
    check=controls.groupby('panel').agg(files=('file','size'),commands=('commands','sum'),
        equal=('equal','sum'),locked_values=('values','sum')).reset_index()
    tab(641,'check',check)
    log=[]
    for q in pd.read_csv(S605/'record.csv').itertuples():
        if q.panel not in ('cb','comb'):continue
        y=trial[q.panel,q.person,q.visit]
        assert q.setting==0 and len(y)==q.n==10
        with np.load(OUT/'all'/(q.key+'.npz'))as z:
            den=z['mass'];hit=z['hits'];ret=z['retained']
        for name in ('uniform','observed'):
            def project(a):
                if name=='uniform':return a.mean(-1)
                return a[np.arange(len(y)),...,y]
            d,h,r=map(project,(den,hit,ret))
            for j,m in enumerate(METHODS):
                v=dict(panel=q.panel,person=q.person,setting=q.visit,type=name,method=m,
                    commands=len(d),unsupported=int((d[:,j]==0).sum()),retained=r[:,j].sum(),weight=d[:,j].sum())
                log.append(dict(**v,**dict(zip(HEADS,h[:,j,:].sum(0)))))
    raw=pd.DataFrame(log)
    assert len(raw)==44*6
    raw.to_csv(SCORED/'byrecord.csv',index=False)
    person=raw.groupby(['panel','type','method','person']).sum(numeric_only=True).reset_index()
    assert (person.weight>0).all()and(person.commands==20).all()
    for h in HEADS:person[h]=person[h]/person.weight
    person.to_csv(SCORED/'person.csv',index=False)
    summary=[];tests=[];change=[]
    base=pd.read_csv(ROOT/'results/S640/portability.csv').query('condition=="command"').set_index('panel')
    for (p,name),g in person.groupby(['panel','type']):
        ori=g[g.method=='original'].set_index('person')
        assert len(ori)==11
        if name=='uniform':
            np.testing.assert_allclose(ori['size'].mean(),base.loc[p,'auc_optimal'],rtol=0,atol=1.e-10)
        for m,q in g.groupby('method'):
            t=q.set_index('person')
            assert t.index.equals(ori.index)
            a=dict(panel=p,type=name,method=m)
            if m=='same_size':
                np.testing.assert_allclose(t['size'],.5,rtol=0,atol=1.e-12)
                np.testing.assert_allclose(t['legacy'],t['size_then_legacy'],rtol=0,atol=1.e-12)
            if m=='balanced'and name=='uniform':
                np.testing.assert_allclose(t[list(HEADS)],.5,rtol=0,atol=1.e-12)
            summary.append(dict(**a,people=len(t),commands=t.commands.sum(),unsupported=t.unsupported.sum(),
                pairs=t.retained.sum(),weight=t.weight.sum(),pair_fraction=t.retained.sum()/ori.retained.sum(),
                weight_fraction=t.weight.sum()/ori.weight.sum(),**t[list(HEADS)].mean().to_dict()))
            if name=='observed':
                b=dict(**a,**assess(t['size']-.5,641))
                if m=='original':tests.append(b)
                else:
                    for head in ('size','legacy','local'):
                        v=assess(t[head]-ori[head],641);v.pop('p_sign')
                        change.append(dict(**a,model=head,**v))
    assert len(tests)==2
    for q,pv in zip(tests,holm([e['p_sign']for e in tests])):q['holm']=pv
    tab(641,'estimate',summary);tab(641,'change',change);tab(641,'primary',tests)
    print(pd.DataFrame(summary).query('type=="observed"')[['panel','method','weight_fraction','size','legacy','local','size_then_legacy']].round(6).to_string(index=False))
    print(pd.DataFrame(tests).round(6).to_string(index=False))


if __name__=='__main__':
    {'predict':predict,'score':score}[sys.argv[1]]()
