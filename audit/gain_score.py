"""S728 paired command credit. Conditional inference given a fixed reference set."""
import numpy as np,pandas as pd
from gain_lock import (ROOT,BASE,HISTORY,ALL,RULES,DENSE,JOBS,filename,verify,digest,
                     panel,tab,path,save)
from command_gain import credit,contrast
from impact_value import stats,finish
OUT=BASE/'s728held'


def main():
    verify()
    assert digest([path(j,DENSE)for j in JOBS])==pd.read_csv(ROOT/'results/S723/seal.csv').to_dict('records')[0]
    effects=[];primary=[];cases=[]
    inputs=pd.read_csv(ROOT/'results/S648/raw.csv')
    for g in ALL:
        sample=panel(g,True)
        u,h,t,y,f=sample[:5]
        if g!='BS':
            signal=sample[5]
            assert signal.min()>=0 and signal.max()<=1
            if g in HISTORY:
                ref=inputs[(inputs.panel==g)&(inputs.model=='eeg')].raw_event.item()
                np.testing.assert_allclose(signal.mean(),ref,rtol=0,atol=1e-10)
        for arm in (0,1):
            with np.load(filename(g,arm))as q:
                test=q['index'];a=q['forecast'];win=int(q['rule']);cov=q['covered']
                for k,v in zip(['person','phase','position'],[u,h,t]):
                    np.testing.assert_array_equal(q[k],v[test])
                np.testing.assert_array_equal(q['rule_names'],RULES)
            np.testing.assert_array_equal(test,np.flatnonzero(np.isin(u,np.unique(u)[1-arm::2])))
            assert not set(u[test])&set(np.delete(u,test))
            y0=y[test]
            c=credit(a,y0)
            np.testing.assert_allclose(c[:,1],f[test,y0]/f[test].sum(1))
            z=u[test]
            person=lambda v:np.mean([np.mean(v[z==p],axis=0)for p in np.unique(z)],axis=0)
            scores=person(c)
            r=dict(panel=g,reverse=arm,rule=RULES[win],n=len(np.unique(z)),commands=len(test),K=a.shape[2],
                   **dict(zip(RULES,scores)),reference=scores[win],covered=person(cov),
                   headroom=1-scores[win],no_remaining=int((c[:,win]==1).sum()))
            if g!='BS':
                v=signal[test]
                pair=contrast(z,v,c[:,win])
                e,b,m,d,add,drop=pair.T
                np.testing.assert_allclose(d,add-drop,atol=1.e-13)
                assert np.max(add-m)<1e-12
                r.update(eeg=e.mean(),gain=d.mean(),positive_part=add.mean(),negative_part=drop.mean())
                if arm==0:
                    primary.append(dict(panel=g,commands=len(test),rule=RULES[win],
                           eeg=e.mean(),reference=b.mean(),**stats(d,728)))
                save(OUT/(g+'-'+str(arm)+'.npz'),signal=v,baselines=c,policy=win,values=pair)
            cases.append(r)
    tab(728,'levels',cases)
    assert len(primary)==14 and len(cases)==30
    finish(728,primary)
    tab(728,'outcome_seal',[digest(list(OUT.glob('*.npz')))])
    d=pd.read_csv(ROOT/'results/S728/primary.csv')
    print(d[['panel','commands','n','rule','eeg','reference','mean','holm']].round(5).to_string(index=False))
    print('Primary commands',sum(r['commands']for r in primary))


if __name__=='__main__':main()
