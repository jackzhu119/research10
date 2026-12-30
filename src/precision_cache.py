"""One retained layout, one episode. Higher precision is loaded only on demand.
The external provider must hold the same original fit and round it directly
for every representation. Counts exclude tags, transport and temporary RAM.
"""
from dataclasses import dataclass
import numpy as np
from portable_masks import MaskBank,as_names
from directional_margin import checked_score
from rounding_margin import bank_score

DTYPES=(np.dtype('float16'),np.dtype('float32'),np.dtype('float64'))


@dataclass(frozen=True)
class Response:
    score:float
    bits:int
    bytes_read:int

    @property
    def positive(self):return self.score>0


class PrecisionCache:
    """No request happens before the first trial. A failed load raises."""
    def __init__(self,sites,kept,kind,provider,method='directional'):
        self.sites=as_names(sites);self.kept=as_names(kept);self.kind=kind
        if (not callable(provider)or kind not in ('tangent','csp')or
                method not in ('directional','norm')or self.sites==self.kept or
                tuple(n for n in self.sites if n in self.kept)!=self.kept):
            raise ValueError('Invalid layout, head, provider or method')
        self._fetch=provider
        self._check=checked_score if method=='directional'else bank_score
        self._bank=None
        self.requests=[]

    def _load(self,j):
        dtype=DTYPES[j]
        # The provider returns exactly one typed vector for this layout.
        params=self._fetch(self.kind,self.sites,self.kept,dtype)
        if not isinstance(params,np.ndarray)or params.dtype!=dtype:
            raise ValueError('The requested precision is unavailable')
        self._bank=MaskBank(self.kind,self.sites,(self.kept,),params)
        self.requests.append((dtype.itemsize*8,params.nbytes))
        return params.nbytes

    def step(self,scatter,sites):
        if self.kept!=as_names(sites):raise ValueError('Changed layout or electrode order')
        v=np.asarray(scatter)
        d=len(self.kept)-1
        if v.shape!=(d,d):raise ValueError('Supply one contrast scatter at a time')
        cost=0
        if self._bank is None:cost+=self._load(0)
        while True:
            bits=self._bank.packed.dtype.itemsize*8
            if bits==64:
                return Response(float(self._bank.score(v[None],self.kept)[0]),64,cost)
            score,_,ok=self._check(self._bank,v[None],self.kept)
            if ok[0]:return Response(float(score[0]),bits,cost)
            cost+=self._load(1 if bits==16 else 2)


def rounded_provider(source):
    """Reference source simulator. This object belongs on the storage side."""
    if source.packed.dtype!=DTYPES[2]:raise ValueError('Need an original full bank')
    def fetch(kind,sites,kept,dtype):
        if kind!=source.kind or sites!=source.sites:raise ValueError('Unmatched source')
        with np.errstate(over='raise'):
            return source.coefficients(kept).astype(dtype,copy=True)
    return fetch
