"""S602. Within-user paired group identity control and external checks."""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from board_predict import OUT,signature
from board_records import TRUTH,LOW
from neighbor_votes import compare
from unlit_score import score,check
from guard_score import auc
from speller_audit import top
from rest_compare import assess,holm

HERE=BASE/'s602score'


def observed(r):
    with np.load(OUT/(r.key+'.npz'))as f:z=dict(f)
    with np.load(TRUTH/(r.key+'.npz'))as f:y=f['y']
    with np.load(LOW/(r.key+'.npz'))as f:
        z.update({k:f[k][-len(y):]for k in ['table','tick','side','far']})
        check(z,y,int(f['rate']))
    info=dict(panel=r.panel,key=r.key,setting=r.setting,run=r.run,person=r.person)
    p=score(z,y);a=z['table'];x=z['regular']
    votes=np.einsum('nrk,nr->nk',a,x)
    hit=top(votes,y)
    stats=[];secondary=[]
    for j,c in enumerate(y):
        data,d=compare(a[j],x[j],z['tick'][j],c)
        row,=[v for v in d if v['region']=='side'and v['match']=='exact']
        assert row['supported']==1
        stats.append(dict(**info,trial=j,truth=c,**row,wrong=data['wrong'],accuracy=hit[j]))
    if r.panel=='als':
        all_scores=np.stack([x,np.broadcast_to(z['prior'],x.shape),z['joint'],z['guarded']])
        for k,e in [('first',12),('full',x.shape[1])]:
            choices=np.einsum('mnr,nrk->mnk',all_scores[:,:,:e],a[:,:e])
            key=a[np.arange(len(y)),:e,y]
            u=auc(all_scores[:,:,:e],key)
            acc=np.stack([top(v,y)for v in choices])
            assert np.ptp(key.sum(1))==0
            if k=='full':np.testing.assert_allclose(acc[0],hit)
            for m,w in enumerate(['eeg','prior','joint','guard']):
                secondary.append(dict(**info,budget=k,method=w,choice=acc[m].mean(),flash=u[m].mean(),
                      n=len(y),correct=acc[m].sum()))
    return dict(**info,**p),stats,secondary


def analyze(est,ordinary):
    out=[];stats=[]
    for kind,z in [('direct',ordinary),('unlit',est)]:
        x={}
        for tag,g in z.groupby('panel'):
            u=g.groupby('person').probability.mean()
            x[tag]=u
            if kind=='direct':
                n=len(g);pairs=g.pairs.sum();exposed=pairs;covered=n;support=u.mean()
            else:
                n=g.commands.sum();pairs=g.queries.sum();exposed=g.compared.sum();covered=g.covered.sum()
                support=g.hits.sum()/exposed if exposed else np.nan
                np.testing.assert_allclose(u.mean(),.5+(g.hits.sum()-.5*exposed)/pairs,atol=1.e-13)
            out.append(dict(measure=kind,panel=tag,commands=n,covered=covered,comparisons=pairs,used=exposed,
                    supported=support,probability=u.mean(),**assess(u-.5,602)))
        assert x['matrix'].index.equals(x['geo'].index)
        for tag in ['als','noble','guger','matrix_minus_geo']:
            delta=(x['matrix']-x['geo'])if tag=='matrix_minus_geo'else x[tag]-.5
            stats.append(dict(measure=kind,panel=tag,**assess(delta,602)))
    a=pd.DataFrame(stats)
    a['p_holm']=a.groupby('measure').p_sign.transform(holm)
    s=pd.DataFrame(out)
    tab(602,'external',s);tab(602,'primary',a)
    print(s[['measure','panel','commands','used','supported','probability']].round(5).to_string(index=False))
    print(a[['measure','panel','mean','lo','hi','better','worse','p_holm']].round(5).to_string(index=False))


def als(q):
    d=[]
    for (k,m),g in q.groupby(['budget','method']):
        x=g.set_index('person').sort_index()
        ref=q[(q.budget==k)&(q.method=='eeg')].set_index('person').sort_index()
        d.append(dict(budget=k,method=m,people=len(x),commands=x.n.sum(),credit=x.correct.sum(),
                 accuracy=x.choice.mean(),flash=x.flash.mean(),**assess(x.choice-ref.choice,602)))
    tab(602,'als',d)
    print(pd.DataFrame(d)[['budget','method','accuracy','flash']].round(4).to_string(index=False))


def run():
    assert signature()==pd.read_csv(ROOT/'results/S602/seal.csv').iloc[0].to_dict()
    estimates=[];ordinary=[];clinical=[]
    for r in pd.read_csv(OUT/'log.csv').itertuples():
        v,g,c=observed(r)
        estimates.append(v);ordinary.extend(g);clinical.extend(c)
    est=pd.DataFrame(estimates);m=pd.DataFrame(ordinary);q=pd.DataFrame(clinical)
    HERE.mkdir(exist_ok=True)
    for name,a in [('unlit',est),('standard',m),('native',q)]:a.to_csv(HERE/(name+'.csv'),index=False)
    assert len(m)==920 and m[m.panel=='als'].person.nunique()==8
    for what in ['truth','pairs','eligible_neighbors','available']:
        def sort(k):
            return m[m.panel==k].sort_values(['person','trial'])[what].to_numpy()
        np.testing.assert_array_equal(sort('matrix'),sort('geo'))
    g=m.groupby('panel').agg(people=('person','nunique'),commands=('trial','size'),correct=('accuracy','sum'),
        accuracy=('accuracy','mean'),max_error=('cancellation_error','max'))
    tab(602,'accuracy',g.reset_index())
    analyze(est,m);als(q)


if __name__=='__main__':run()
