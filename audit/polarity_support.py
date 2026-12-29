"""S615 held signal readout. A person may have many runs on one date."""
import pandas as pd
import numpy as np
from rest_compare import assess,holm
from task_polarity import OUT,tab
from label_mirror import ROOT as META,sources
from tess_features import prepared


def evaluate():
    a=pd.concat([pd.read_csv(OUT/f'energy{d}.csv') for d in [3,4]],ignore_index=True)
    assert a.person.nunique()==7
    old=prepared(1)
    assert not(set(a.person)&set(old.person))
    tables=sources()
    reads={}
    for d in [1,3,4]:
        q=pd.read_csv(META/f'matched{d}.csv')
        assert q.match.all()
        for code in q.code:
            with np.load(META/'labels'/(code+'.npz'))as f:key=tuple(f['ticks'])
            assert key in tables and key not in reads
            reads[key]=code
    assert len(reads)==len(tables)==113
    summary=[];panels=[]
    for (kind,phase,band),b in a.groupby(['kind','phase','band']):
        if not ((kind=='offline' and phase=='late')or(kind=='online' and phase=='cue')):continue
        # Give each person equal weight. Dates are nested. Check trial pooling too.
        for mode in ['equal_dates','equal_trials']:
            for metric in ['difference','before','during']:
                v=b.groupby(['person','day','trigger'])[metric].mean().unstack()
                if mode=='equal_dates':c=v.groupby('person').mean()
                else:c=b.groupby(['person','trigger'])[metric].mean().unstack()
                assert len(c)==7 and np.isfinite(c).all().all() and np.isfinite(v).all().all()
                z=(c[770]-c[769]).values
                summary.append(dict(kind=kind,phase=phase,band=band,mode=mode,metric=metric,days=len(v),
                        runs=b.code.nunique(),observations=len(b),before_result=int((b.after_stop==0).sum()),**assess(z,615)))
    s=pd.DataFrame(summary)
    tab(615,'support',s)
    keep=s[(s['mode']=='equal_dates')&(s.band=='mu')&(s.metric=='difference')].copy()
    assert len(keep)==2
    keep['holm']=holm(keep.p_sign.values)
    tab(615,'support_primary',keep)
    print(keep.to_string(index=False))


if __name__=='__main__':evaluate()
