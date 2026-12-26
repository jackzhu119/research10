"""S281. Exact pushforwards of the finite shuffle and the boundary repair.

Let P be a proposal distribution independent of the previous symbol b.
Swap slots 1 and 2 iff a proposed order begins with b. A final order s
cannot start with b. At any other s, the preimage consists of s itself,
and also flip(s) exactly when s[1] == b (zero-based Python indexing).
Consequently P(s) equals every conditional output mass with b outside
the first two. For K>=3 and full support for b this gives a left inverse.
The redundant equations and sum-of-two restrictions are testable.
At K=2 every output is forced and the proposal is unidentified.
A common law across b is essential. This does not identify the software.
"""
import csv
import re
import sys
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import permutations
from math import factorial, log2
from pathlib import Path
import numpy as np
from appliance import (ROOT, all_frames, load_records, parse, summary, bids,
                       write_tables, streams)
from stats_common import describe,holm


def exchange(s,i,j):
    a=list(s)
    a[i],a[j]=a[j],a[i]
    return tuple(a)


@lru_cache(None)
def tickets(k,direction):
    """Integer enumeration. U = Fisher-Yates, F/R exchange with any index."""
    assert 2<=k<=7 and direction in ('F','U','R')
    p=Counter({tuple(range(1,k+1)):1})
    for i in (reversed(range(k)) if direction=='R' else range(k)):
        new=Counter()
        for s,n in p.items():
            for j in range(i if direction=='U' else 0,k):
                new[exchange(s,i,j)]+=n
        p=new
    assert len(p)==factorial(k)
    assert sum(p.values())==(factorial(k) if direction=='U' else k**k)
    return p


@lru_cache(None)
def proposal(k,d):
    a=tickets(k,d)
    total=sum(a.values())
    return {s:n/total for s,n in a.items()}


def push(p,b,method='swap'):
    if method=='reject':
        z=sum(x for s,x in p.items() if s[0]!=b)
        return {s:x/z if s[0]!=b else 0 for s,x in p.items()}
    assert method=='swap'
    return {s:0 if s[0]==b else x+(p[exchange(s,0,1)] if s[1]==b else 0) for s,x in p.items()}


def recover(rows,weights):
    # For independent histories from a single law and positive weights,
    # this left inverse is exact. Empirical ratios are not exactly unbiased
    # under random stratum sizes. A normalized estimate is also reported.
    k=len(rows)
    if k<3 or set(weights)!=set(range(1,k+1)) or min(weights.values())<=0:
        raise ValueError('requires coverage of all previous symbols and K >= 3')
    out={}
    for s in rows[1]:
        avail=[b for b in weights if b not in s[:2]]
        out[s]=sum(weights[b]*rows[b][s] for b in avail)/sum(weights[b]for b in avail)
    return out


@lru_cache(None)
def models(k,b):
    m={d+'_'+r:push(proposal(k,d),b,r)for d in 'FUR' for r in ['swap','reject']}
    assert all(abs(sum(q.values())-1)<1e-11 for q in m.values())
    return m


def empirical(w):
    pairs=Counter((a[-1],s) for f in w for a,s in zip(f.passes,f.passes[1:]))
    k=w[0].k
    weights={b:sum(n for (a,s),n in pairs.items() if a==b)for b in range(1,k+1)}
    rows={b:{s:pairs[b,s]/n for s in proposal(k,'F')}for b,n in weights.items()}
    return rows,weights


def calibration(g,w):
    # Nonparametric overidentification diagnostics. Conditional response TV
    # and Brier are descriptive, in-sample, not tests against a saturated fit.
    rows,n=empirical(w)
    z=sum(n.values())
    p=recover(rows,n)
    mass=sum(p.values())
    if not mass:return [],[]
    fit={s:x/mass for s,x in p.items()}
    cal=[];inverse=[]
    for method in [*models(w[0].k,1),'estimated_swap']:
        total=brier=boundary=0.
        for b,r in rows.items():
            q=push(fit,b) if method=='estimated_swap' else models(w[0].k,b)[method]
            total+=n[b]*sum(abs(r[s]-v) for s,v in q.items())/2
            brier+=n[b]*(1+sum(v*v-2*v*r[s] for s,v in q.items()))
            boundary+=n[b]*sum(v for s,v in q.items()if s[1]==b)
        cal.append(dict(g=g,model=method,n=z,conditional_tv=total/z,brier=brier/z,
                        expected_second=boundary/z,actual_second=sum(
                        n[b]*sum(v for s,v in r.items() if s[1]==b)for b,r in rows.items())/z))
    for d in 'FUR':
        x=proposal(w[0].k,d)
        direct=sum(n[b]*abs(v-p[s]) for b,r in rows.items() for s,v in r.items() if b not in s[:2])
        added=sum(n[b]*abs(v-p[s]-p[exchange(s,0,1)]) for b,r in rows.items() for s,v in r.items()if b==s[1])
        inverse.append(dict(g=g,model=d,raw_mass=mass,tv=sum(abs(x[s]-v)for s,v in fit.items())/2,
                      outside_l1=direct/z,second_l1=added/z))
    return cal,inverse


def first(x):
    k=len(x)
    f=proposal(k,'F')
    marg=sum(v for s,v in f.items() if s[0]==x[0])
    rear=tuple(c-int(c>x[0]) for c in x[1:])
    a=sum(f[exchange(x,0,j)] for j in range(k))
    u=factorial(k-1)
    return dict(joint=log2(f[x]*k*u),cue=log2(marg*k),
       conditional=log2(f[x]/marg*u),insert=log2(a*u),
       residual=log2(proposal(k-1,'F')[rear]*u))


def persons(w):
    by=defaultdict(list)
    for row in w:by[row.person].append(row)
    for person,frames in sorted(by.items()):
        values=defaultdict(list)
        for f in frames:
            assert f.eligible
            for a,s in zip(f.passes,f.passes[1:]):
                if a[-1]==s[0]:continue
                for name,q in models(f.k,a[-1]).items():
                    values[name].append(log2(q[s]))
            if f.cue==f.digits[0]:
                for k,v in first(f.passes[0]).items():values[k].append(v)
        scores={k:float(np.mean(x))for k,x in values.items()}
        if 'F_swap' in scores:
            for name,ref in [('F_over_U','U_swap'),('F_over_R','R_swap'),('swap_over_reject','F_reject')]:
                scores[name]=scores['F_swap']-scores[ref]
        yield person,scores


def assess(g,subset,w):
    diffs=dict(persons(w))
    keys=list(dict.fromkeys(k for row in diffs.values()for k in row))
    trans=sum(len(f.passes)-1 for f in w)
    n0=sum(a[-1]==s[0]for f in w for a,s in zip(f.passes,f.passes[1:]))
    result=dict(g=g,subset=subset,people=len(diffs),frames=len(w),boundaries=trans,
                impossible=n0,first=sum(f.cue==f.digits[0]for f in w),
                people_with_first=sum('joint' in r for r in diffs.values()))
    for k in keys:
        result[k]=np.mean([v[k]for v in diffs.values()if k in v])
    return result,{p:v['F_over_U'] for p,v in diffs.items() if 'F_over_U'in v}


def ac_check(d):
    train=defaultdict(set)
    for v in d['combined']:
        for f in parse(v)[0]:
            assert f.eligible
            train[f.person].add(f.digits)
    assert all(len(a)==1 for a in train.values())
    def canonical(x):
        return tuple(x.index(v)for v in x)
    obs=[]
    for v in d['units']:
        name=v['source'][0]
        if name[4]!='Q' or name.endswith('D'):continue
        p=int(name[2:4]);x=tuple(q[2] for q in v['clock'] if 1<=q[2]<=4)
        valid=len(x)==40 and all(len(set(x[i:i+4]))==4 for i in range(0,40,4))
        obs.append((p,x,valid))
    out=[]
    for scope,w in [('all',obs),('both',[t for t in obs if t[0] in train])]:
        raw=Counter(p for p,x,ok in w if ok and x in train.get(p,()))
        count=Counter(p for p,_,_ in w)
        out.append(dict(scope=scope,people=len(count),files=len(w),valid=sum(ok for p,x,ok in w),
            first_person_order_fixed=sum(len({x for j,x,ok in w if ok and p==j})==1 for p in count),
            distinct_named=len(set(x for p,x,ok in w if ok)),same_as_training=sum(raw.values()),
            all_same_as_training=sum(n==raw[p]for p,n in count.items()),
            up_to_renaming=sum(ok and any(canonical(x)==canonical(t) for t in train.get(p,())) for p,x,ok in w),
            available_cues=sum(f.cue is not None for v in d['units'] if v['source'][0][4]=='Q' and not v['source'][0].endswith('D') and
                               int(v['source'][0][2:4]) in count for f in parse(v)[0])))
    return out


def analyse(data):
    frames=all_frames(data)
    discovery={x.digits for a in frames.values() for x in a if x.phase=='C' and x.eligible}
    waves={v['hashes'][0] for group in data.values() for v in group['combined']}
    results=[];tests=[];excluded=[];cals=[];sensitivity=[];inverse=[]
    for g in ('DL','EL','TV','BS','AC'):
        group=data[g]
        wave_keys={v['source'][0] for v in group['units']if v['hashes'][0]in waves}
        for phase in 'CLQ':
            w=[x for x in frames[g] if x.phase==phase and x.eligible]
            if not w:continue
            if phase!='Q':
                results.append(assess(g,'combined' if phase=='C' else 'individual_training',w)[0])
                continue
            seen=[x for x in w if x.digits in discovery or x.stream in wave_keys]
            pilot=[x for x in w if g in ('DL','EL') and x.person==1 and x.trial==1]
            valid=[x for x in w if x not in seen and x not in pilot]
            excluded.append(dict(g=g,eligible=len(w),pilot=len(pilot),identical_word=sum(x.digits in discovery for x in w),
                               identical_array=len(wave_keys),retained=len(valid)))
            a,diff=assess(g,'held' if g!='BS' else 'transfer',valid)
            results.append(a)
            if g=='BS':continue
            tests.append(dict(g=g,contrast='F_minus_U_swap',**describe(list(diff.values()),seed=281)))
            cal,inv=calibration(g,valid)
            cals.extend(cal);inverse.extend(inv)
            if g in ('DL','EL'):
                sensitivity.append(dict(g=g,unit='omit_pilot_person',**describe([v for p,v in diff.items() if p!=1],281)))
            if g=='TV':
                hashes={int(re.search(r'Dat_sub(\d+)',path)[1]):h for path,_,h in group['ancillary']}
                merged=defaultdict(list)
                for p,v in diff.items():merged[hashes[p]].append(v)
                sensitivity.append(dict(g=g,unit='mean_identical_cal',**describe([np.mean(v)for v in merged.values()],281)))
                sensitivity.append(dict(g=g,unit='omit_identical_cal',**describe([v[0]for v in merged.values()if len(v)==1],281)))
    assert len(tests)==3
    for k in ('p','sign_p'):
        for r,q in zip(tests,holm([a[k] for a in tests])):r['holm_'+k]=q
    return dict(scores=results,tests=tests,exclusions=excluded,calibration=cals,
                inverse=inverse,sensitivity=sensitivity,ac_order=ac_check(data['AC']))


if __name__=='__main__':
    p=Path(sys.argv[1])
    data=load_records(p/'s281')
    out={**summary(data),**analyse(data),'bids':bids(data,p/'s277meta')}
    write_tables(ROOT/'results/S281',out)
