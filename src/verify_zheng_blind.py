"""S539. Frozen native predictions vs external physical opportunities."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from zheng_blind import verify,tasks,OUT,WAVES,CASES,SPLITS,load,folds,graph,features_for
from pair_exclusion import overlap,replay,totals
from verify_pooled_epochs import physical,match
from verify_native_bias import HEADERS,pairs
from composition_scores import sign_test
from script_transfer import adjust
from typing_packets import digest
from appliance_eeg import interval,idx


def check():
    verify()
    q=digest(list((OUT/'scores').glob('*.npz')))
    assert pd.read_csv(ROOT/'results/S539/seal.csv').iloc[0].to_dict()==q
    for v in pd.read_csv(ROOT/'results/S539/inputs.csv').to_dict('records'):
        name=v.pop('group')
        p=WAVES if name=='waves'else OUT/name
        assert digest(list(p.glob('*.npz')))==v


def calls(j,m):
    f=f'{j:03d}.npz'
    with np.load(OUT/'ordering'/f)as q:r=np.argsort(q['order'])
    with np.load(OUT/'graph'/f)as z:g=z[m+'_group'][r];t=z[m+'_time'][r]
    return g,t


def align(j,t):
    g=np.repeat(np.arange(14),100)
    times=t.ravel()
    e=physical(times,800)
    assert np.all(g[e[:,0]]==g[e[:,1]])
    for m in CASES:
        a,b=calls(j,m);u=graph(j,m)
        real=set()if m=='independent'else set(map(tuple,e))
        n=len(real&set(map(tuple,u)))
        yield dict(file=j,mode=m,events=len(g),physical=len(real),matched=len(u),true=n,extra=len(u)-n,
                missing=len(real)-n,across=(g[u[:,0]]!=g[u[:,1]]).sum(),**match(g,times,a,b))


def process(job):
    p,files=job
    x=features_for(files)
    d=load(files);t=d['tick'];y=d['y'].ravel()
    meta=dict(person=p,dyad=(p+1)//2)
    group=np.repeat(np.arange(len(t)),100)
    q=[];metric=[];access=[];repeat=[]
    # Every true physical overlap including those of 1 to 3 samples.
    links=[]
    for j,v in enumerate(t):
        i,b=np.nonzero(np.triu(overlap(v,799),1))
        links.append(np.c_[i,b]+100*j)
    a,b=np.concatenate(links).T
    with np.load(OUT/'scores'/f'{p:03d}.npz')as z:
        for m in SPLITS:
            parts=d['block'if m=='component'else 'part'].ravel()
            scores=z[m]
            if m=='event':reference=scores[:,1:3].copy()
            w=z[m+'_fit'];r=z[m+'_training']
            cost=0;linked=0;slots=0
            for j,(h,te,tr)in enumerate(folds(d,m)):
                assert int(tr.sum())==int(r[j,1])
                np.testing.assert_allclose(x[te]@w[j],scores[te,0],atol=1.e-10,rtol=1.e-10)
                cost+=tr.sum();slots+=(~te).sum()
                linked+=int(np.sum(tr[a]&te[b])+np.sum(tr[b]&te[a]))
                if m=='purged':
                    raw=~te;raw[a[te[b]]]=False;raw[b[te[a]]]=False
                    np.testing.assert_array_equal(raw,tr)
            if m!='event':assert linked==0
            access.append(dict(**meta,mode=m,slots=slots,training=cost,retention=cost/slots,
                        cross=linked,physical=len(a),max_lda_error=r[:,3].max(),mean_beta=r[:,4].mean()))
            v,h=pairs(y,parts,group,scores)
            for k,key in enumerate(HEADERS+['centroid']):
                metric.append(dict(**meta,mode=m,method=key,pooled=v[0,k],within=v[1,k],pairs=h[1]))
    total=np.zeros((129,3));correct=compared=0
    for j,file in enumerate(files):
        ix=slice(14*j,14*j+14)
        q.extend([dict(**meta,**z)for z in align(file,t[ix])])
        rng=np.random.default_rng([539,int(file),1])
        rot=np.concatenate([d['part'][None,ix],rng.integers(5,size=(128,14,100))])
        for r,tt in enumerate(t[ix]):
            roles=d['y'][14*j+r]
            u=rot[:,r];graph0=overlap(tt,796)
            safe=replay(roles,graph0,u)
            truth=reference.reshape(-1,100,2)[14*j+r]
            correct+=np.sum(safe[0]==truth);compared+=truth.size
            wins,pair=totals(roles,u,safe)
            total+=np.c_[wins,pair]
    for tag,h in [('original',total[0]),('repeats',total[1:].sum(0))]:
        rep=h[:2]/h[2]
        repeat.append(dict(**meta,setting=tag,compared=compared,equal=correct,
                          direct=rep[0],chain=rep[1],pairs=h[2]))
    return q,metric,access,repeat


def compare(metrics):
    tests=[];results=[];dyad=[]
    for mode,g in metrics.groupby('mode'):
        v=g.groupby(['dyad','method'])[['within','pooled']].mean().reset_index()
        for key,f in v.groupby('method'):
            results.append(dict(mode=mode,method=key,people=14,dyads=len(f),pairs=g.loc[g.method==key,'pairs'].sum(),
                       within=f.within.mean(),pooled=f.pooled.mean()))
        a=v.pivot(index='dyad',columns='method',values='within')
        assert len(a)==7
        b=a.recorded_joint-a.eeg
        for name,vec in [('direct',a.recorded_direct-.5),('joint_gain',b)]:
            x=vec.to_numpy()
            s,t,p=sign_test(x)
            I=idx('zheng',[0]*len(a),seed=539)
            record=dict(mode=mode,contrast=name,positive=s,negative=t,**interval(x,I))
            if mode=='event':tests.append(dict(**record,p=p))
            else:dyad.append(record)
    for t,p in zip(tests,adjust([j['p']for j in tests])):t['holm']=p
    tab(539,'scores',results);tab(539,'paired',tests);tab(539,'blocked',dyad)
    print(pd.DataFrame(tests).round(6).to_string(index=False))


def run():
    check()
    with ProcessPoolExecutor(3)as pool:items=list(pool.map(process,tasks()))
    g,s,h,r=[pd.DataFrame([v for x in group for v in x])for group in zip(*items)]
    for a,k in zip([g,s,h,r],['matches','metrics','training','reference']):a.to_csv(OUT/(k+'.csv'),index=False)
    tab(539,'graph',g.drop(columns=['person','dyad','file']).groupby('mode').sum().reset_index())
    tab(539,'retention',h.groupby('mode').agg(people=('person','size'),dyads=('dyad','nunique'),
            slots=('slots','sum'),training=('training','sum'),keep=('retention','mean'),
            physical=('physical','sum'),cross=('cross','sum'),error=('max_lda_error','max'),beta=('mean_beta','mean')).reset_index())
    q=pd.read_csv(ROOT/'results/S538/opportunity.csv').set_index('unit').loc['dyad']
    v=r.groupby('setting').agg(people=('person','size'),dyads=('dyad','nunique'),compared=('compared','sum'),
            equal=('equal','sum'),pairs=('pairs','sum'),direct=('direct','mean'),chain=('chain','mean')).reset_index()
    v['forecast_direct']=q.direct;v['forecast_chain']=q.chain
    tab(539,'prediction',v)
    bound=pd.read_csv(ROOT/'results/S538/centroid.csv')
    actual=s[s.method=='centroid'].groupby('mode').within.mean().to_dict()
    z=bound[bound.feature=='baseline'].copy()
    z['observed']=z['mode'].map(actual)
    tab(539,'centroid',z)
    compare(s)


if __name__=='__main__':run()
