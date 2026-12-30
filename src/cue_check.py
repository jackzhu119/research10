"""Before-task check from 20 s of binary decisions, without access to EEG or scores.

Input is an already fitted model replayed on consecutive non-overlapping
1 s or 2 s quiet windows over the full 20 s. True choices are used only for evaluating this check. The result
refers to an underrepresented output of the decoder, not a person's ability.
"""
import numpy as np


def nomination(predicted,seconds_per_window=2):
    """Return 0/1 for the output class to check first. None indicates a tie."""
    p=np.asarray(predicted)
    if type(seconds_per_window)!=int or seconds_per_window not in (1,2):
        raise ValueError('Use 1 s or 2 s predictions over twenty seconds')
    if p.shape!=(20//seconds_per_window,)or p.dtype.kind not in 'biu'or not np.isin(p,[0,1]).all():
        raise ValueError('Need binary outputs over the full 20 s in time order')
    count=int(p.sum())
    return None if 2*count==len(p) else int(2*count<len(p))


def direction(predicted,seconds_per_window=2):
    b=nomination(predicted,seconds_per_window)
    return 0 if b is None else 1-2*b


def audit(y,prediction,direction):
    """Expected credit on ties. Positive sign nominates the left-hand cue."""
    y=np.asarray(y);p=np.asarray(prediction)
    if y.ndim!=1 or p.shape!=y.shape or y.dtype.kind not in 'biu'or p.dtype.kind not in 'biu':
        raise ValueError('Two equal length binary label and output vectors needed')
    if not np.isin(p,[0,1]).all()or set(y)!={0,1}or direction not in (-1,0,1):
        raise ValueError('Both cue classes required, direction in -1,0,1')
    at=[np.flatnonzero(y==k)for k in [0,1]]
    first=np.array([a[0]for a in at],int)
    wrong=p!=y
    error=np.array([wrong[a].mean()for a in at])
    first_error=wrong[first].astype(float)
    w=(1+direction*np.array([1.,-1.]))/2
    v,y1=len(at[0]),len(at[1])
    l,r=(p[at[0]]==0).sum(),(p[at[1]]==1).sum()
    gap=(r*v-l*y1)/(v*y1)
    a=2*p.mean()-1
    correction=(2*y.mean()-1)*(r/y1+l/v-1)
    # For equal counts this is entirely a property of the output stream.
    if abs(a-correction-gap)>1.e-12 or abs(error[0]-error[1]-gap)>1.e-12:
        raise ArithmeticError('Gap calculation failed')
    hit=.5+.5*direction*np.sign(gap)
    return dict(hit=hit,error=w@error,random=error.mean(),left=error[0],right=error[1],
         first_error=w@first_error,first_random=first_error.mean(),first_left=first_error[0],
         first_right=first_error[1],first_index=w@(first+1),random_index=first.mean()+1,
         first_after_start=w@(first>0),gap=gap,output_imbalance=a,correction=correction,
         balanced=int(v==y1),tie=int(direction==0),tie_outcome=int(gap==0),direction=direction)
