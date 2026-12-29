"""Audit calibration eligibility using comparable acquisition clocks only.
Half-open recording support [start, end) includes the full calibration file.
Use an isolated domain for clocks that cannot be compared. Use signed absolute
time within domains. A nominal session identifier has no causal meaning.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class Interval:
    key:str
    domain:str
    person:str
    date:str
    session:str
    start:float
    end:float
    uncertainty:float=0.

    def __post_init__(self):
        for name in ('key','domain','person','date','session'):
            if not isinstance(getattr(self,name),str)or not getattr(self,name).strip():
                raise ValueError('Identifiers must be nonempty text')
        for v in (self.start,self.end,self.uncertainty):
            if not isinstance(v,Real)or isinstance(v,bool)or not isfinite(v):
                raise ValueError('A finite acquisition clock is required')
        if self.start>=self.end or self.uncertainty<0:
            raise ValueError('Expected positive duration and nonnegative uncertainty')


@dataclass(frozen=True)
class Link:
    query:str
    nominal:str
    nominal_status:str
    same_day:str
    history:str
    same_status:str
    history_status:str


def _latest(candidates):
    if not candidates:return '','missing'
    v=max(candidates,key=lambda a:a.end)
    if any(a.key!=v.key and a.end+a.uncertainty>=v.end-v.uncertainty for a in candidates):
        return '','ambiguous_latest'
    return v.key,'eligible'


def align(quiet,tasks):
    """Return an outcome-blind join. Only certified earlier records are eligible.
    Equal end and start clocks are allowed as supports are half-open.
    An ambiguous latest record is never chosen by row order. If a possible
    match straddles task onset it is inadmissible as a calibration.
    """
    candidates={};seen=set()
    for a in quiet:
        if not isinstance(a,Interval)or a.key in seen:raise ValueError('Invalid or duplicate key')
        seen.add(a.key)
        candidates.setdefault((a.domain,a.person),[]).append(a)
    links=[]
    for t in tasks:
        if not isinstance(t,Interval)or t.key in seen:raise ValueError('Invalid or duplicate key')
        seen.add(t.key)
        available=candidates.get((t.domain,t.person),())
        past=[q for q in available if q.end+q.uncertainty<=t.start-t.uncertainty]
        prior,status=_latest(past)
        same,status0=_latest([q for q in past if q.date==t.date])
        nominal=[q for q in available if q.date==t.date and q.session==t.session]
        name=''
        if len(nominal)==0:flag='missing'
        elif len(nominal)>1:flag='ambiguous_id'
        else:
            q=nominal[0]
            name=q.key
            if q in past:flag='past'
            elif q.start-q.uncertainty>=t.end+t.uncertainty:flag='future'
            else:flag='overlap_or_uncertain'
        links.append(Link(t.key,name,flag,same,prior,status0,status))
    return links
