"""Check the single pilot using only reported event spacings before scoring truth."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from overlap_candidates import META
from gap_prior import gap_score,insertion,evaluate_score


def pilot():
    a,=(META/'nm001642').rglob('*task-rsvp*_events.tsv')
    d=pd.read_csv(a,sep='\t')
    assert len(d)==600
    np.testing.assert_allclose(d.onset*512,d['sample'],atol=1e-10,rtol=0)
    t=d['sample'].to_numpy().reshape(40,15)
    z=np.array([gap_score(v)for v in t])
    r=[insertion(v,6)for v in t]
    y=(d.trial_type=='target').to_numpy().reshape(40,15)
    np.testing.assert_array_equal(y,(d.value==1).to_numpy().reshape(40,15))
    scores=pd.DataFrame([evaluate_score(q,b)for q,b in zip(z,y)])
    rows=dict(part='pilot',people=1,streams=len(y),events=y.size,unique=scores.unique.sum(),
          hits=scores.top.sum(),mean_auc=scores.auc.mean(),completed=sum(v is not None for v in r),
          min_gap=np.diff(t).min(),max_gap=np.diff(t).max(),min_break=np.min(t[1:,0]-t[:-1,-1]))
    tab(528,'pilot',[rows])
    return rows


if __name__=='__main__':print(pilot())
