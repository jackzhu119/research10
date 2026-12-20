"""S102. Causal minimum-distance inference for a fixed candidate clock table.
Observation errors mean substitutions in the time labels, with already observed
predictor streams held fixed. They do not include changing the input packets.
"""
import numpy as np

PATHS=('CC','CR','RC','RR')

def infer(times,labels,populated):
    """Path choices before seeing the corresponding observations."""
    a=np.asarray(times)
    r=np.asarray(labels)
    use=np.asarray(populated)
    if a.ndim!=2 or a.shape[1]<2 or r.shape!=a.shape[:1] or use.shape!=r.shape or use.dtype!=bool:
        raise ValueError('Need a tick table, a label vector and a boolean support vector')
    bad=(a!=r[:,None])&use[:,None]
    loss=np.vstack([np.zeros(a.shape[1],int),bad.cumsum(axis=0)])
    # loss[i] looks only at the first i observations, choice[-1] is retrospective.
    choice=loss.argmin(axis=1)
    tied=loss==loss.min(axis=1,keepdims=True)
    delta=(a[:,None,:]!=a[:,:,None])&use[:,None,None]
    distances=np.concatenate([np.zeros((1,a.shape[1],a.shape[1]),int),delta.cumsum(axis=0)])
    nearest=distances[np.arange(len(choice)),choice].copy()
    nearest[np.arange(len(choice)),choice]=len(r)+1
    d=nearest.min(axis=1)
    e=loss.min(axis=1)
    certified=d>2*e
    assert not np.any(certified&(tied.sum(axis=1)!=1))
    return choice,tied,d,e,certified
