"""Independent single-query replay and score decomposition on ds006593."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from decision_transfer import (HELD,MODES,SCOPES,OUT,FIT,ROOT,CB,tab,name,seal,signature,
                              graph,load,overlap,stamp,audit)
from priority_external import metric
from script_transfer import adjust
from composition_scores import sign_test


def replay(g,y,outer,folds):
    # Validate each query against its eligible training rows by direct indexing.
    q=np.atleast_2d(folds)
    same=outer[:,None]==outer[None,:]
    assert not g[~same].any()
    hit=np.zeros_like(q,dtype=bool)
    for j in np.flatnonzero(y):
        i=np.flatnonzero(g[j])
        hit[:,i]|=q[:,i]!=q[:,j,None]
    return hit


def count(y,score,fold,hit):
    i,j=np.where(y[:,None]&~y[None,:])
    x=score[i];z=score[j]
    a=hit[:,i];b=hit[:,j]
    v=fold[:,i]==fold[:,j]
    direct=(a<b)+.5*(a==b)
    base=(x>z)+.5*(x==z)
    after=np.where(a==b,base[None,:],(a<b).astype(float))
    gain=np.maximum(after-base,0)
    harm=np.maximum(base-after,0)
    w=(i//10)==(j//10)
    to=np.stack([v.sum(1),(base*v).sum(1),(direct*v).sum(1),(after*v).sum(1),
                 (gain*v).sum(1),(harm*v).sum(1)],axis=-1)
    own=np.stack([v[:,w].sum(1),(base[w]*v[:,w]).sum(1),(direct[:,w]*v[:,w]).sum(1),
                 (after[:,w]*v[:,w]).sum(1),(gain[:,w]*v[:,w]).sum(1),(harm[:,w]*v[:,w]).sum(1)],axis=-1)
    return np.stack([to,own,to-own],axis=1)


def reference(person,mode,g,y,x,f,h,outer):
    results=sum(count(y[a],x[a],f[:,a],h[:,a])for k in range(5)for a in [outer==k])
    trials=[]
    for s,u in enumerate(SCOPES):
        pc=results[:,s,:].sum(0)
        n=pc[0]
        bracket=pc[1:]/n
        row=dict(person=person,arm=mode,scope=u,splits=len(results),pairs=int(n),
                 **dict(zip(['base','contact','joint','gain','harm'],bracket)))
        row['change']=row['joint']-row['base']
        assert abs(row['change']-row['gain']+row['harm'])<1.e-12
        trials.append(row)
    return trials


def one(p):
    key=name(CB,p,1,'cal')
    t=load('onset',key)['t'];y=load('role',key)['y']
    with np.load(FIT/'model'/key)as z:outer=z['folds'];x=z['eeg'].ravel()
    n=len(t)
    truth=overlap(t,236);full=overlap(t,239)
    rows=[]
    with np.load(OUT/'graphs'/key)as w,np.load(OUT/'predictions'/key)as d:
        f=w['fold'][None,:]
        prop=w['recorded_safe'][None,:]
        base_info=audit(f[0],np.column_stack(np.where(np.triu(full,1))))
        repaired=audit(prop[0],np.column_stack(np.where(np.triu(full,1))))
        assert repaired['crossing']==0
        info=dict(person=p,entries=n,candidates=int(w['recorded_raw']),true_links=int(truth.sum()//2),
             full_links=int(full.sum()//2),slots=base_info['planned'],kept=base_info['kept'],
             exposed=base_info['exposed'],repaired=repaired['kept'],safe_crossing=repaired['crossing'])
        for k in MODES:
            e=w[k+'_edges']
            g=graph(e,n)
            assert len(e)==g.sum()//2
            info[k+'_links']=len(e)
            if k in ['recorded','shared']:
                i,j,dt=e.T
                np.testing.assert_array_equal(t[j]-t[i],dt)
                info[k+'_missed']=int((truth&~g).sum()//2)
                assert not (g&~truth).any()
                c=w[k+'_component'].reshape(-1,10)
                correct=(np.ptp(c,axis=1)==0)
                time=w[k+'_t'].reshape(-1,10)
                real=t.reshape(-1,10)
                info[k+'_exact']=int((correct&(time==real-real[:,:1]).all(1)).sum())
            hit=replay(g,y,outer,f)
            np.testing.assert_array_equal(hit[0],d[k])
            rows.extend(reference(p,k,g,y,x,f,hit,outer))
        g=graph(w['recorded_edges'],n)
        hit=replay(g,y,outer,prop)
        np.testing.assert_array_equal(hit[0],d['safe'])
        assert not hit.any()
        rows.extend(reference(p,'component',g,y,x,prop,hit,outer))
        rnd=np.random.default_rng([569,p,3]).integers(5,size=(128,n))
        hit=replay(g,y,outer,rnd)
        rows.extend(reference(p,'repeated',g,y,x,rnd,hit,outer))
        assert not hit[:,y].any()
        # All candidates held out together use the same 80-inquiry OAS fit.
        a=metric(x.reshape(100,10),y.reshape(100,10))
        info['clean_auc'],info['clean_top']=a
        info['clean_present']=int(y.sum())
    return rows,info


def run():
    seal(CB,True)
    assert signature()==pd.read_csv(ROOT/'results/S569/seal.csv').to_dict('records')
    assert stamp()==pd.read_csv(ROOT/'results/S567/seal.csv').to_dict('records')
    with ProcessPoolExecutor(3)as pool:data=list(pool.map(one,HELD))
    d=pd.DataFrame([r for q,_ in data for r in q])
    x=pd.DataFrame([q for _,q in data])
    d.to_csv(OUT/'replay.csv',index=False);x.to_csv(OUT/'integrity.csv',index=False)
    exp=pd.read_csv(OUT/'expected.csv')
    measures=['contact','base','joint','change','gain','harm']
    predicted=[]
    for (p,k,h),z in exp.groupby(['person','graph','scope']):
        predicted.append(dict(person=p,arm='expected_'+k,scope=h,pairs=z.pairs.sum(),splits=0,
                       **{m:np.average(z[m],weights=z.pairs)for m in measures}))
    allrows=pd.concat([d,pd.DataFrame(predicted)],ignore_index=True)
    result=allrows.groupby(['arm','scope']).agg(dict(person='nunique',splits='max',pairs='sum',
                                                   **{k:'mean'for k in measures})).reset_index()
    checks=x.drop(columns=['person','clean_auc','clean_top']).sum().astype(int).to_dict()
    checks.update(people=len(x),clean_auc=x.clean_auc.mean(),clean_top=x.clean_top.mean())
    tab(569,'safety',[checks]);tab(569,'replay',result)
    v=d.query("arm=='recorded'").pivot(index='person',columns='scope',values='change')
    boot=np.random.default_rng(569).integers(0,len(x),size=(10000,len(x)))
    tests=[]
    for k,t in [('all',v['all']),('all-minus-within',v['all']-v['within'])]:
        t=t.to_numpy()
        pos,neg,p=sign_test(t)
        l,u=np.quantile(t[boot].mean(1),[.025,.975])
        tests.append(dict(contrast=k,people=len(x),delta=t.mean(),lo=l,hi=u,pos=pos,neg=neg,p=p))
    test=pd.DataFrame(tests);test['holm']=adjust(test.p)
    tab(569,'tests',test)
    print(result[result.arm.isin(['recorded','expected_blind','repeated'])].round(6).to_string(index=False))
    print(checks);print(test.to_string(index=False))


if __name__=='__main__':run()
