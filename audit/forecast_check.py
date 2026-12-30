"""S652. Link fixed forecasts to unadjusted recall gaps after forecast seal."""
import json
import numpy as np,pandas as pd
from forecast_lock import load,SETS,exposure,ROOT,BASE,tab,save,VIEWS,CHECK,sha
from shu_readout import outcome
from shu_predict import read,seal
from shu_chronology import seal as time_seal
from direct_six import IND,OLD,HERE,PRIOR,locked
from rest_compare import holm,assess
from visit_match import weights,estimate

PATH=BASE/'s652compare'


def link(panel,s):
    n,m=SETS[panel]
    records=[[None]*m for i in range(n)]
    for i in range(n):
        names,eligible=exposure(panel,i+2)
        assert np.array_equal(eligible,s['valid'][i])
        for v,k in enumerate(names):
            if panel=='OpenBMI':
                path=VIEWS/'labels'/(k+'.npz')
                assert sha(path)==json.loads((CHECK/(k+'.json')).read_text())['truth']
                with np.load(path)as z:y=z['y'].astype(int)
                with np.load(OLD/path.name)as z:
                    raw=z['zero'][2,IND]
                    quiet=z['shift'][2,IND]
                with np.load(PRIOR/path.name)as z:
                    np.testing.assert_allclose(z['zero'],raw,atol=1.e-9,rtol=0)
                    np.testing.assert_array_equal(z['zero']>0,raw>0)
                    six=z['six']
            else:
                y=outcome(k)[0]
                old=read(k)
                raw=old['masked_task'];quiet=old['masked_first']
                with np.load(HERE/(k+'.npz'))as z:six=z['six']
            np.testing.assert_allclose(s['offset'][i,v],quiet,atol=1.e-10,rtol=0)
            np.testing.assert_array_equal(s['sign'][i,v],np.sign(quiet))
            np.testing.assert_allclose(raw,six+s['offset'][i,v,:,None],atol=1.e-8,rtol=0)
            np.testing.assert_array_equal(raw>0,six+s['offset'][i,v,:,None]>0)
            assert raw.shape==(7,len(y))and set(y)=={0,1}
            records[i][v]=(y,raw>0)
    return records


def gap(y,p):
    # Positive means that left recall is lower. Use integer comparisons.
    if set(y)!={0,1}:return None
    hit=p==y
    l,r=[hit[:,y==j].sum(1,dtype=np.int64)for j in (0,1)]
    n,m=[int((y==j).sum())for j in (0,1)]
    return np.stack([n*r-m*l,np.full(len(l),m*n,dtype=np.int64)])


def target(records,count):
    v=[[gap(y[:count],p[:,:count])for y,p in refs]for refs in records]
    bad=sum(z is None for a in v for z in a)
    if bad:return bad,None,None
    xy=np.stack(v);a=xy[:,:,0];b=xy[:,:,1]
    delta=a[:,-1]*b[:,0]-a[:,0]*b[:,-1]
    assert a.dtype==b.dtype==np.int64
    assert np.all(b>0)and b.max()<1000000
    np.testing.assert_allclose(delta/(b[:,-1]*b[:,0]),(a/b)[:,-1]-(a/b)[:,0],atol=1.e-14)
    return 0,np.sign(a),np.sign(delta)[:,None]


def credit(g,p):
    return (1.+g*p)/2.


def averages(v,mask):
    # Collapse masks first, then visits within user.
    assert v.shape[0]==len(mask)and v.shape[-2:]==(mask.shape[1],7)
    w=mask/mask.sum(1)[:,None]
    return np.einsum('i...t,it->i...',v.mean(-1),w)


def results(panel,block,s,g,d,full,draws,perm):
    primary=[];levels=[];sides=[];logs={}
    n,m=SETS[panel]
    for metric in ['current','drift']:
        if metric=='current':
            y=g[:,1:];mask=s['valid']
            pred=s['sign'][:,1:]
            before=s['sign'][:,:-1]
            history=full[:,:-1]
        else:
            y=d;mask=np.ones((n,1),bool)
            pred=s['drift'][:,None]
        a=averages(credit(y[:,None],pred[None,:]),mask)
        own=averages(credit(y,pred),mask)
        assert a.shape==(n,n)and np.array_equal(a.diagonal(),own)
        match=estimate(a,draws,perm)
        base=dict(panel=panel,window=block,task=metric,people=n,updates=int(mask.sum()))
        logs[metric]=a
        sign=averages(y,mask).mean()
        tie=averages(y==0,mask).mean()
        assert np.isin(pred,[-1,0,1]).all()
        blind=averages(pred==0,mask).mean()
        ci=np.quantile(draws@own/n,[.025,.975])
        left,right=[averages(y==l,mask).mean()for l in (1,-1)]
        assert abs(left+right+tie-1.)<1.e-12
        yes,no=[averages((y==l)*credit(y,pred),mask).mean()/rate if rate>0 else None
            for l,rate in [(1,left),(-1,right)]]
        bal=None if min(left,right)==0 else (yes+no)/2.
        const=(1.+abs(sign))/2.
        if metric=='current':
            old=averages(credit(y,before),mask)
            prev=averages(credit(y,history),mask)
            deltas=assess(own-old,652)
            primary.append(dict(**base,comparison='previous_rest',forecast=own.mean(),comparison_rate=old.mean(),
                           difference=deltas['mean'],low=deltas['lo'],high=deltas['hi'],
                           better=deltas['better'],worse=deltas['worse'],tie_people=deltas['tied'],
                           p=deltas['p_sign'],test='paired_sign'))
            logs['previous_rest']=old;logs['previous_labels']=prev
        primary.append(dict(**base,comparison='other_rest',forecast=match['own'],comparison_rate=match['peer'],
                       difference=match['effect'],low=match['lo'],high=match['hi'],
                       p=match['p'],test='whole_person_permutation'))
        levels.append(dict(**base,hit=own.mean(),low=ci[0],high=ci[1],cross=match['peer'],
             historical_rest=old.mean()if metric=='current'else None,
             historical_labels=prev.mean()if metric=='current'else None,
             best_constant=const,balanced=bal))
        sides.append(dict(**base,positive_fraction=left,negative_fraction=right,outcome_tied=tie,
             forecast_tied=blind,positive_hit=yes,negative_hit=no,balanced=bal))
        np.testing.assert_allclose(own.mean(),(0 if yes is None else left*yes)+(0 if no is None else right*no)+.5*tie,atol=1.e-12)
    save(PATH/(panel+'-'+block+'.npz'),**logs)
    return primary,levels,sides


def main():
    locked();time_seal();seal()
    main=[];other=[];sides=[];levels=[];coverage=[]
    for panel,(n,m)in SETS.items():
        f=load(panel);a=link(panel,f)
        draws,perm=weights(n,652)
        for window,count in [('all',None),('early',20)]:
            bad,g,d=target(a,count)
            coverage.append(dict(panel=panel,window=window,records=n*m,missing_hand=bad,
                          people=n,updates=int(f['valid'].sum())))
            if count is None:
                assert bad==0
                full=g
            if bad:continue
            p,l,t=results(panel,window,f,g,d,full,draws,perm)
            if window=='all':main+=p
            else:
                for v in p:v.pop('p');v.pop('test')
                other+=p
            levels+=l;sides+=t
    assert len(main)==6
    for a,p in zip(main,holm([t['p']for t in main])):a['holm']=p
    tab(652,'primary',main)
    tab(652,'levels',levels)
    tab(652,'sides',sides)
    if other:tab(652,'early',other)
    tab(652,'coverage',coverage)
    print(pd.DataFrame(main)[['panel','task','comparison','forecast','comparison_rate','difference','low','high','holm']].round(6).to_string(index=False))
    print(pd.DataFrame(levels)[['panel','window','task','hit','best_constant','balanced','historical_labels']].round(5).to_string(index=False))


if __name__=='__main__':main()
