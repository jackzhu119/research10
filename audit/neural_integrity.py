"""S475. Independent checks on held choices and evaluation-only labels."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from neural_augmentation import TAGS,DEVS,OUT,exposures,nested,calibrate,pairwise,top
from portable_bundle import decisions

def check(tag):
    a=exposures(tag)
    with np.load(OUT/(tag+'_nested.npz'))as z:
        E=z['evidence']
        np.testing.assert_array_equal(z['person'],a.people)
    with np.load(OUT/(tag+'_stack.npz'))as z:raw=dict(z)
    assert np.array_equal(a.y,raw.pop('y'))
    np.testing.assert_array_equal(a.fold,raw.pop('fold'))
    np.testing.assert_array_equal(a.people,raw.pop('person'))
    out=[]
    for k in range(5):
        te=a.fold==k
        # Reassign every held target, including its expanded event mask.
        alt=SimpleNamespace(**vars(a))
        alt.y=a.y.copy()
        alt.y[te]=(a.y[te]+1)%a.k
        alt.Y=alt.membership[np.arange(len(a.y)),:,alt.y]
        assert np.all(np.any(a.Y[te]!=alt.Y[te],axis=1))
        np.testing.assert_array_equal(a.Y[~te],alt.Y[~te])
        T,S=nested(alt,k)
        B=pairwise(E[k])if tag in DEVS else E[k]-E[k].mean(1,keepdims=True)
        P,_=calibrate(T,S,B,alt.y,te)
        assert set(P)==set(raw)
        for key,v in P.items():np.testing.assert_array_equal(v,raw[key][te])
        def changed(left,right):return (top(P[left])!=top(P[right])).any(1).sum()
        # Neither a calibration change nor a loss change requires a new winner.
        change=np.abs(P['joint_hidden']-P['same_clock'])
        out.append(dict(tag=tag,fold=k,held_people=len(set(a.people[te])),decisions=te.sum(),
                    changed_labels=int((a.y!=alt.y).sum()),scores_compared=sum(v.size for v in P.values()),
                    perturbed_score_differences=0,clock_changed_top=changed('joint_hidden','same_clock'),
                    clock_max_logit_difference=change.max(),disjoint_changed_top=changed('disjoint','eeg'),
                    neutral_explicit_changed_top=changed('joint_explicit_neutral','eeg'),
                    neutral_hidden_changed_top=changed('joint_hidden_neutral','eeg')))
    return out
if __name__=='__main__':
    d=pd.DataFrame([q for tag in TAGS for q in check(tag)])
    tab(475,'held_integrity',d)
    assert len(d)==20 and d.decisions.sum()==2696 and d.changed_labels.sum()==2696
    print(d.groupby('tag').sum().drop(columns=['fold','clock_max_logit_difference']).to_string())
    print(d.groupby('tag').clock_max_logit_difference.max().to_dict())
    (ROOT/'results/S475/decisions.csv').write_bytes(decisions())
