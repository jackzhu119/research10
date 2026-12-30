"""S670. Design forecasts from eligible command counts and frozen run-held
reference rank errors. No random event assignment is inspected here.
"""
from stratified_risk import exact
from scipy.stats import rankdata
from first_order import BASE,ROOT,tab
from yagan_value import arrays
from yagan_signal import verify,digest,save
import numpy as np,pandas as pd

PRE=BASE/'s670design'
IDS=list(range(2,19))


def loss(y,v):
    y=np.asarray(y);v=np.asarray(v)
    n=y.sum(-1);m=y.shape[-1]-n
    good=(rankdata(v,axis=-1,method='average')*y).sum(-1)-n*(n+1)/2
    return (n*m-good).sum()


def design(i):
    r=arrays(i,'assessment')
    y=r['y'][r['index']].astype(int)
    h=arrays(i,'hidden')
    x=h['raw'][r['index']]
    assert y.shape[1]==195 and (y.reshape(-1,13).sum(1)==2).all()
    q=exact(13,2,15,len(y),5)
    full=loss(y.ravel(),x.ravel())
    within=loss(y.reshape(-1,13),x.reshape(-1,13))
    den=q['positives']*q['negatives']
    out=dict(**q,fixed=1-full/den,baseline_cross_deficit=(full-within)/den,
               fixed_increment=q['cross_loss_fraction']*(full-within)/den)
    save(PRE/f'p{i:02d}.npz',**out)
    return out


def seal():
    for k in ['hidden','assessment']:verify(k)
    t=pd.DataFrame([design(i)for i in IDS])
    f=list(PRE.glob('*.npz'))
    assert len(f)==17
    tab(670,'advance',[dict(people=len(t),commands=t.commands.sum(),events=t.positives.sum()+t.negatives.sum(),
        comparisons=t.held_pairs.sum(),**{k:t[k].mean()for k in
        ['session_auc','command_auc','fraction_forced','cross_loss_fraction','fixed','baseline_cross_deficit','fixed_increment']},
          **digest(f))])


if __name__=='__main__':seal()
