"""S647. Joint task success, double errors and orientation over all observed pairs."""
import json,sys
import numpy as np,pandas as pd
from pair_utility import compare
from first_order import ROOT,BASE,tab
from bipolar_seal import MASKS,VIEWS,CHECK,digest
from adjacency_source import transitions
from rest_compare import assess,holm
from shu_predict import aggregate,key,read
from shu_chronology import order,seal,saved
from shu_readout import outcome
from visits_crossed import lee

DEST=BASE/'s647utility'
CORE=['PhysioNet1_MI','Lee1_test','Dreyer1_MI','WBCIC_2C']
LEGACY=dict(zip(CORE[:3],['phy-*.npz','lee-*-1-test.npz','dreyer-*.npz']))
MASK=np.flatnonzero([len(m)==6 for m in MASKS])
assert len(MASK)==7


def earlier():
    log=pd.read_csv(ROOT/'results/S628/seal.csv').set_index('dataset')
    for study,pattern in LEGACY.items():
        scores=sorted((BASE/'s628blind/base').glob(pattern))
        assert aggregate(scores)==log.loc[study,['files','size','sha256']].to_dict()
        for i,p in enumerate(scores):
            k=p.stem
            meta=json.loads((CHECK/(k+'.json')).read_text())
            assert digest(VIEWS/'inputs'/p.name)==meta['inputs']
            assert digest(VIEWS/'labels'/p.name)==meta['truth']
            with np.load(VIEWS/'labels'/p.name)as z:y=z['y'].astype(int)
            can=transitions(k,y)[0]
            with np.load(p)as z:
                old=z['zero'][2,MASK];current=z['ready'][2,MASK]
                np.testing.assert_allclose(current,old-z['shift'][2,MASK][:,None],rtol=0,atol=1.e-9)
            yield study,'zero',i,0,y,can,old,current
    a=dict(lee())
    for i in range(53):
        z=a[i,1]
        raw,v=z['six']
        yield 'Lee2_test','previous',i,1,z['y'],z['use']['all'],raw-a[i,0]['six'][1][:,None],raw-v[:,None]


def held():
    seal()
    for i in range(2,52):
        for day in (1,2,3):
            k=key(2,i,day)
            y,u,_=outcome(k)
            s=read(k)
            raw=s['masked_task']
            yield 'WBCIC_2C','zero',i,day,y,u['all'],raw,raw-s['masked_first'][:,None]
        with np.load(saved(2,i))as z:
            for slot,(a,b,date)in enumerate(order(2,i)['forward']):
                if not date:continue
                k=key(2,i,b+1)
                y,u,_=outcome(k)
                s=read(k)
                raw=s['masked_task']
                before=z[f'{slot}_masked']
                np.testing.assert_allclose(before,raw-read(key(2,i,a+1))['masked_first'][:,None],
                                           atol=1.e-11,rtol=0)
                yield 'WBCIC_2C','previous',i,slot,y,u['all'],before,raw-s['masked_first'][:,None]


def evaluate(stream):
    for study,ref,i,t,y,q,old,now in stream:
        assert old.shape==now.shape==(7,len(y))and np.isfinite([old,now]).all()
        assert np.ptp(now-old,axis=1).max()<1.e-9
        r=compare(y,q,old>0,now>0)
        assert set(r['parts'])=={'opposite','same','all'}
        for part,v in r['parts'].items():
            b=v['flow']
            if part=='opposite':
                assert b['wrong_to_both']==b['both_to_wrong']==0
                assert abs(v['change']['output_switch']-v['change']['pattern'])<1.e-13
            rec=dict(dataset=study,reference=ref,i=i,visit=t,part=part,pairs=v['pairs'])
            for a in ('baseline','current','change','flow'):
                rec.update({a+'_'+k:u for k,u in v[a].items()})
            yield rec


def confirm(r):
    ds=r['dataset'];part=r['part'];ref=r['reference']
    if ds in LEGACY:
        t=pd.read_csv(ROOT/'results/S629/effects.csv')
        q=t[(t.dataset==ds)&(t.part==part)&(t.reference=='zero')&(t['head']=='mdm6')].iloc[0]
        assert r['pairs']==q.pairs
        a,b=q.matched,q.comparator
    elif ds=='Lee2_test':
        if part!='opposite':return
        q=pd.read_csv(ROOT/'results/S630/primary.csv').set_index('head').loc['mdm6']
        a,b=q.now,q.old
    elif ref=='zero':
        t=pd.read_csv(ROOT/'results/S633/effects.csv')
        q=t[(t.panel==2)&(t.reference=='zero')&(t.anchor=='first')&(t.clock=='task')&
            (t['head']=='masked')&(t.scenario=='all_days')&(t.metric==part)].iloc[0]
        a,b=q.current,q.control
    else:
        t=pd.read_csv(ROOT/'results/S646/calibration.csv')
        q=t[(t.panel==2)&(t.reference=='previous')&(t['head']=='masked')&
            (t.scope=='across_dates')&(t.measure==part)].iloc[0]
        a,b=q.current,q.control
    assert r['n']==q['n']
    np.testing.assert_allclose([r['current'],r['baseline']],[a,b],atol=1.e-10,rtol=0)


def run():
    DEST.mkdir(exist_ok=True)
    u=pd.DataFrame(evaluate(earlier()))
    v=pd.DataFrame(evaluate(held()))
    d=pd.concat([u,v],ignore_index=True)
    d.to_csv(DEST/'account.csv',index=False)
    allrows=[];primary=[];flow=[]
    for (ds,ref,part),x in d.groupby(['dataset','reference','part']):
        z=x.groupby('i').mean(numeric_only=True)
        base=dict(dataset=ds,reference=ref,part=part,records=len(x),pairs=int(x.pairs.sum()))
        for k in [s[7:]for s in z if s.startswith('change_')]:
            r=dict(**base,metric=k,baseline=z['baseline_'+k].mean(),current=z['current_'+k].mean(),
                   **assess(z['change_'+k].to_numpy(),647))
            assert abs(r['current']-r['baseline']-r['mean'])<1.e-12
            if k=='both':confirm(r)
            if ref=='zero'and part=='opposite'and k in ['wrong','signed','pattern']:
                primary.append(r)
            else:r.pop('p_sign')
            allrows.append(r)
        v={k[5:]:z[k].mean()for k in z if k.startswith('flow_')}
        assert abs(sum(v.values())-1)<1.e-12
        flow.append(dict(**base,n=len(z),**v))
    assert len(primary)==12 and len(flow)==18
    for r,pv in zip(primary,holm([r['p_sign']for r in primary])):r['holm']=pv
    tab(647,'primary',primary);tab(647,'effects',allrows);tab(647,'flows',flow)
    m=pd.DataFrame(allrows)
    a=m[(m.part=='opposite')&m.metric.isin(['both','wrong','signed','pattern','timing_residual'])]
    print(a.pivot(index=['dataset','reference'],columns='metric',values='mean').round(6))
    print(pd.DataFrame(primary)[['dataset','metric','n','lo','hi','mean','holm']].round(6).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='check':
        print(pd.DataFrame(evaluate(earlier())).groupby('dataset').i.nunique())
    elif sys.argv[1]=='score':run()
    else:raise ValueError('check or score')
