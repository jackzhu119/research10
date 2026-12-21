"""S108. Missing opening marker hypotheses. No reached targets in the inverse."""
from copy import deepcopy
from pathlib import Path
from dataclasses import dataclass
import json,zipfile,hashlib
import numpy as np
from native_signal import Axes,simulate,project,amplitudes
from forenzo_verify import ROOT,raw_signals
from forenzo_source import RecoverableRangeFile

def recover(r,raw_folder):
    from forenzo_verify import digest
    path=raw_folder/Path(r.source).name
    if not path.exists():
        meta=next(x for x in json.loads((ROOT/'catalog/forenzo_v1.json').read_text())['files']
                     if x['name']==f'Subject{r.person:02d}.zip')
        with RecoverableRangeFile(meta) as src,zipfile.ZipFile(src) as z:
            info=z.getinfo(r.source)
            src.fill_member(info);raw=z.read(info)
    else:raw=path.read_bytes()
    assert len(raw)==r.bytes and hashlib.sha256(raw).hexdigest()==r.sha256 and zipfile.crc32(raw)==r.crc
    wave,_,ref=raw_signals(raw,r)
    m=int(ref['start'][0]-4040-4000)
    if not (0<m<=6040 and m%40==0):raise ValueError('Extra prefix duration incompatible with support')
    end=np.arange(4080,4041+m,40)
    amp=amplitudes(wave,end,'mean' if r.axis!='LR' else 'linear')
    x=project(amp,r.native_task)
    if r.axis=='LR':x=x[:,:1]
    if r.axis=='UD':x=x[:,1:]
    assert len(x)==m//40
    return x

def fingerprint(h):
    return tuple(tuple(tuple(raw) for raw in m.samples) for m in h.memory)

def origins(b,r,a):
    route='H' if a.dim==1 else 'HV'
    starts={'fresh':Axes(b.initial(),route)}
    for k in range(1,r):
        prev=Axes(b.initial(),route)
        for i in np.flatnonzero((a.run>=k)&(a.run<r)):prev.consume(a.command[i],a.x[i])
        starts[f'samples_{k}']=prev
        starts[f'affine_{k}']=Axes(prev.affine(),route)
    return starts

@dataclass
class Hypothesis:
    initial:str
    label:int
    hidden_side:int
    hidden_tick:int
    plausible:bool
    prefix:np.ndarray
    memory:Axes
    def compatible(self,t):
        return self.plausible and np.array_equal(self.prefix[:len(t),1],t)
    def remaining(self,visible):
        return predict(deepcopy(self.memory),visible)

def predict(h,visible):
    out=[]
    for x,y in visible:
        out.append(simulate(x,h.affine()))
        h.consume(y,x)
    return np.array(out)

def candidates(unknown,starts,visible):
    """A known-length raw prefix plus already completed visible trials. No sides or later packets."""
    dim=unknown.shape[1]
    out=[]
    for init,h in starts.items():
        side,tick=simulate(unknown,h.affine())
        for k in range(2*dim+1):
            q=deepcopy(h)
            if k:q.consume(k,unknown)
            forecast=predict(q,visible)
            out.append(Hypothesis(init,k,side if k else -1,tick if k else -1,not k or tick==len(unknown),
                                  forecast,q))
    return out

def schedule(commands,dim):
    p=set(range(1,2*dim+1))-set(commands[:2*dim-1])
    return p.pop() if len(p)==1 else None
