"""Recover the population at risk for an abstaining binary controller."""
from dataclasses import dataclass,asdict
from numbers import Integral


@dataclass(frozen=True)
class Counts:
    hits:int
    wrong:int
    timeout:int

    def __post_init__(self):
        for value in (self.hits,self.wrong,self.timeout):
            if isinstance(value,bool)or not isinstance(value,Integral)or value<0:
                raise ValueError('Counts must be nonnegative integers')
        if not self.n:raise ValueError('Empty interval')

    @property
    def n(self):return int(self.hits)+int(self.wrong)+int(self.timeout)

    @property
    def issued(self):return int(self.hits)+int(self.wrong)

    def rates(self):
        return dict(**asdict(self),opportunities=self.n,issued=self.issued,
            precision=self.hits/self.issued if self.issued else None,success=self.hits/self.n,
            coverage=self.issued/self.n,errors=self.wrong/self.n,abstention=self.timeout/self.n)


def collapsed(hits,trials):
    """Sharp bounds with only the success indicator. Conditional on any command."""
    if any(isinstance(q,bool)or not isinstance(q,Integral)for q in (hits,trials)):
        raise ValueError('Expected integer counts')
    state=Counts(hits,trials-hits,0)
    return dict(success=state.hits/state.n,command_precision_min=state.hits/state.n,
        command_precision_max=float(state.hits>0),undefined_possible=state.hits==0,wrong_min=0,
        wrong_max=trials-hits,timeout_min=0,timeout_max=trials-hits)


def compare(a,b):
    """Exact comparison of two intervals. No rounding, no arbitrary tie breaking."""
    if not isinstance(a,Counts)or not isinstance(b,Counts):raise TypeError('Expected Counts')
    if not(a.issued and b.issued):return 'undefined'
    e=int(a.hits)*b.issued-int(b.hits)*a.issued
    h=int(a.hits)*b.n-int(b.hits)*a.n
    if not e:return 'both_tie'if not h else 'precision_tie'
    if not h:return 'success_tie'
    return 'same'if e*h>0 else 'reversal'


def binary_result(request,hit,issued):
    """Minimal binary telemetry. Codes 1, 2 are actions and 0 is no emission.
    Both flags must be observed. An incomplete record must not be coded as 0.
    """
    if any(not isinstance(q,Integral)for q in (request,hit,issued)):
        raise ValueError('Expected integer codes')
    if request not in (1,2)or isinstance(request,bool)or hit not in (0,1)or issued not in (0,1)or hit>issued:
        raise ValueError('Incompatible flags or action alphabet')
    return (request if hit else 3-request)if issued else 0
