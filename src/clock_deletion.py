"""Source-deletion stress test and interval-valued quantization.

For increasing x and y, minimize max_i |y_i-a-b*x_i|. The optimal
nonzero residual has three alternating extrema. To see this, center
the interval of residuals at zero by varying a. If the sets of indices
attaining maximum and minimum have disjoint convex hulls on the x axis,
tilt the line slightly and recenter to reduce the residual. Otherwise
one set brackets a member of the other. At such a triple (i,j,k) the
middle deviation from the secant equals twice the maximum absolute
residual. Every triple gives a lower bound by the triangle inequality
and positivity of the interpolation weights, proving equality on the
worst triple. A nonpositive tilt cannot strictly improve the horizontal
fit for strictly increasing y. Exact equality cases are included.

If x_i and y_i are centers of independent intervals of half-width dx,dy
and x intervals are separated, a shared affine map of positive slope b
is feasible iff |y_i-a-b*x_i| <= dy+b*dx for each i. For fixed b these
are ordinary intercept intervals. Their pairwise intersections give
the slope constraints implemented below. No probabilistic independence
or inferred extra tolerance is used.
"""
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys
import numpy as np,pandas as pd
from clock_inverse import ClockIndex,interval,votes
from cmt_witness import schedule,replay,pairs
from cmt_schedule import ROOT
def radius(x,y):
    x=list(map(int,x));y=list(map(int,y))
    if len(x)!=len(y) or len(y)<2 or any(a>=b for a,b in zip(x,x[1:])):raise ValueError
    if any(a>=b for a,b in zip(y,y[1:])):raise ValueError
    best=(0,1)
    for i,j,k in combinations(range(len(x)),3):
        d=x[k]-x[i];c=abs((y[j]-y[i])*d-(x[j]-x[i])*(y[k]-y[i]))
        if c*best[1]>d*best[0]:best=(c,d)
    return Fraction(best[0],2*best[1])
def quantized(x,y,width_x=1,width_y=1):
    """Full widths in own tick units, integer arithmetic (rescale first)."""
    if not all(isinstance(a,(int,np.integer))and a>=0 for a in (width_x,width_y)):raise ValueError
    x=list(map(int,x));y=list(map(int,y));wx=int(width_x);wy=int(width_y)
    if len(x)!=len(y) or len(y)<2:raise ValueError
    lo=Fraction(0);hi=None
    for i,j in combinations(range(len(x)),2):
        a=x[j]-x[i];b=y[j]-y[i]
        if a<=wx:raise ValueError('overlapping reference intervals')
        lo=max(lo,Fraction(b-wy,a+wx))
        z=Fraction(b+wy,a-wx)
        hi=z if hi is None else min(hi,z)
        if lo>hi or hi<=0:return None
    return lo,hi

def stretches(assigned,linked):
    v=assigned.sort_values('row').reset_index(drop=True)
    v['cohort']=np.where(v.key.isin(np.flatnonzero(linked)),'prior','additional')
    cuts=(v.row.diff()!=2)|(v.key.diff()!=1)|(v.segment!=v.segment.shift())|(v.trial==1)
    for _,g in v.groupby(cuts.cumsum()):yield g

def profile(x,obs,spans):
    starts=np.array([k for k in range(len(x)-2) if k%42<=39])
    index=ClockIndex(np.stack([x[k:k+3].ravel()for k in starts]))
    reports=[];seqs=[];ends=[]
    for span,g in enumerate(spans):
        n=len(g)
        if n<3:continue
        start=g.key.iloc[0];first=g.row.iloc[0]
        source=x[start:start+n].ravel()
        query=obs[first:first+2*n,0]
        if interval(source,query) is None:raise ValueError('source fails complete span')
        cohort=g.cohort.iloc[0]
        decisions={'block':[],'person':[],'original':[]}
        full=[]
        for i in range(n-2):
            t=query[2*i:2*i+6];s=start+i;idx=first+2*i
            choices,_=index.query(t)
            rows=starts[choices]
            e=radius(x[s:s+3].ravel(),t)
            assert e<=Fraction(1,2) and s in rows
            wrong=[];ext=0
            for v in rows:
                if v==s:continue
                w=x[v:v+3].ravel();f=radius(w,t)
                if f>Fraction(1,2):raise ValueError
                k=3
                while k<min(n-i,42-v%42,len(x)-v):
                    if interval(x[v:v+k+1].ravel(),query[2*i:2*i+2*(k+1)])is None:break
                    k+=1
                wrong.append(dict(span=span,cohort=cohort,location=s,alternative=v,available=n-i,max_wrong=k,
                     same_block=v//42==s//42,same_person=v//378==s//378,own=float(e),alien=float(f)))
                ext=max(ext,k)
            ends.extend(wrong)
            if i==0:full=[s]+[a['alternative']for a in wrong if a['max_wrong']==n]
            keys={'original':rows,'block':rows[rows//42!=s//42],'person':rows[rows//378!=s//378]}
            for key,val in keys.items():
                decisions[key].append((idx+2*np.arange(3),[v+np.arange(3)for v in val]))
            reports.append(dict(span=span,cohort=cohort,start=s,row=idx,
               source_radius=float(e),longest_wrong=ext,remaining=n-i,**{k:len(v)for k,v in keys.items()}))
        for key,data in decisions.items():
            linked,counts,dup=votes(2*n,[(q-first,z)for q,z in data])
            keep=linked[::2]
            deleted=[i for i in full if (key=='original' or (key=='block' and i//42!=start//42) or (key=='person' and i//378!=start//378))]
            seqs.append(dict(cohort=cohort,span=span,model=key,trials=n,
                 accepted=(keep!=-1).sum(),correct=(keep==start+np.arange(n)).sum(),
                 conflicting=(counts>1).sum(),reverse=dup,
                 full=len(deleted),full_wrong=len(deleted)==1 and deleted[0]!=start))
    return pd.DataFrame(reports),pd.DataFrame(seqs),pd.DataFrame(ends)
def main(base):
    folder=base/'s259';folder.mkdir(exist_ok=True)
    out=ROOT/'results/S259';out.mkdir(exist_ok=True)
    x=schedule(base);meta,obs,cuts=replay(base/'s257')
    q=pd.read_csv(base/'s257/checked3.csv')
    mask=pd.read_csv(base/'s254/paired.csv').linked.values
    spans=list(stretches(q[q.previous_confirmed],mask))+list(stretches(q[~q.previous_confirmed],mask))
    # New-only fragments shorter than three pairs are boundary censored.
    b,m,z=profile(x,obs,spans)
    for key,v in [('profile',b),('votes',m),('other',z)]:v.to_csv(folder/(key+'.csv'),index=False)
    rows=[]
    for kind,h in b.groupby('cohort'):
        for key in ['original','block','person']:
            g=m[(m.model==key)&(m.cohort==kind)]
            a=h[key]
            rows.append(dict(cohort=kind,model=key,queries=len(a),absent=(a==0).sum(),unique=(a==1).sum(),ambiguous=(a>1).sum(),
             trials=g.trials.sum(),accepted=g.accepted.sum(),correct=g.correct.sum(),wrong=g.accepted.sum()-g.correct.sum(),
             spans=len(g),full=(g.full==1).sum(),full_wrong=g.full_wrong.sum(),max_radius=h.source_radius.max()))
    a=pd.DataFrame(rows);print(a.round(7).to_string(index=False))
    a.to_csv(out/'stress.csv',index=False)
    v=z.groupby(['cohort','max_wrong','same_block','same_person']).agg(n=('alien','size'),
        median_source=('own','median'),median_wrong=('alien','median'),min_wrong=('alien','min')).reset_index()
    print(v.to_string(index=False));v.to_csv(out/'wrong.csv',index=False)
    support=b.assign(boundary=b.longest_wrong.eq(b.remaining)).groupby(['cohort','longest_wrong']).agg(
                     starts=('start','size'),censored=('boundary','sum'))
    support.to_csv(out/'prefix.csv')
if __name__=='__main__':main(Path(sys.argv[1]))
