"""S653. Exact binary recall-gap bounds without trial-to-answer links.

Supply only retained left/right request totals and a paired 2x2 table
of predictions. Rows are predictions before calibration, columns after,
in the order LEFT, RIGHT. No fitting or relabeling. Both models must be
evaluated on the same trials and all trials must have one valid decision.
The request quota is aggregate ground truth. Do not substitute planned
quotas if the retained records may differ. Bounds are logical extrema,
not confidence intervals or clinical recommendations.
"""
import argparse,json
from operator import index
from pathlib import Path


def whole(a):
    if isinstance(a,bool)or getattr(getattr(a,'dtype',None),'kind',None)=='b':
        raise ValueError('Counts must be integers')
    try:w=index(a)
    except TypeError as e:raise ValueError('Counts must be integers')from e
    if w<0:raise ValueError('Nonnegative counts required')
    return w


def interval(low,high,scale):
    if low>high or scale<=0:raise ArithmeticError('Invalid interval')
    tag='positive'if low>0 else 'negative'if high<0 else 'zero'if low==high==0 else 'undetermined'
    return dict(low=low/scale,high=high/scale,sign=tag)


def bounds(left,right,counts):
    """Exact extrema over all joint assignments with the specified quota.

    For x true rights among initial right outputs, split those x between
    retained and lost right outputs. Independently split the other R-x
    true rights between the two initial left-output cells. Possible
    AFTER true positives are the sum of two inclusive integer intervals.
    Conditional on x both margins are affine in the after true positives.
    For the absolute value also inspect integers straddling its root.
    All extrema use exact integer arithmetic until final normalization.
    """
    L,R=whole(left),whole(right)
    if min(L,R)<1:raise ValueError('Need observed requests for both hands')
    try:
        (a,b),(c,d)=counts
    except (TypeError,ValueError)as e:raise ValueError('Expected 2 x 2 paired decisions')from e
    a,b,c,d=map(whole,(a,b,c,d))
    if a+b+c+d!=L+R:raise ValueError('Request totals and paired decisions disagree')
    before=c+d;after=b+d
    def gap(tp,q):return (L-R)*tp-R*(L-q)
    def score(tp,q):return (L+R)*tp+R*(L-q)
    vary=L-R
    zero=R*(L-after)//vary if vary else 0
    scale=L*R
    low=[3*scale]*4;high=[-3*scale]*4
    for x in range(max(0,R-a-b),min(R,before)+1):
        lo=max(0,x-c)+max(0,R-x-a)
        hi=min(x,d)+min(R-x,b)
        if lo>hi:raise ArithmeticError('Inconsistent feasible set')
        first=gap(x,before)
        base=score(x,before)
        for y in {lo,hi,min(hi,max(lo,zero)),min(hi,max(lo,zero+1))}:
            second=gap(y,after)
            t=(first,second,abs(first)-abs(second),score(y,after)-base)
            for j,p in enumerate(t):
                low[j]=min(low[j],p);high[j]=max(high[j],p)
    out={}
    for j,k in enumerate(['before_gap','after_gap','absolute_gap_reduction','ba_change']):
        out[k]=interval(low[j],high[j],scale*(1+(j==3)))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path,help='JSON object with left, right and counts only')
    a=p.parse_args()
    data=json.loads(a.file.read_text(encoding='utf-8'))
    if not isinstance(data,dict)or set(data)!={'left','right','counts'}:
        raise ValueError('Expected only left, right, counts')
    print(json.dumps(bounds(**data),indent=2,allow_nan=False))


if __name__=='__main__':main()
