"""S89. Resolve finite histories by printed boundary conditions. No file order or outcome labels."""
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
from history_transfer import parameters,signature,contact
from startup_moments import Buffer

@dataclass
class Stream:
    m:int
    feedback:float
    initial:np.ndarray
    command:np.ndarray
    packets:list
    truncated:bool=False
    def __post_init__(self):
        if self.m<2 or not self.feedback>0 or len(self.initial)!=2 or len(self.command)!=len(self.packets):
            raise ValueError('Malformed stream')
        if not np.all(np.isin(self.command,[1,2])):raise ValueError('Unknown previous cue')
        if any(np.ndim(x)!=1 or len(x)<1 or len(x)>47 for x in self.packets):raise ValueError('Malformed packet')
@dataclass
class Hypothesis:
    path:tuple
    mode:str
    state:tuple
def memory(m,state):
    b=Buffer(m)
    if state:
        if len(state)!=2:raise ValueError('Need both previous histories')
        for i,a in enumerate(state):b.by[i].extend(a)
    return b

def advance(s,h):
    buf=memory(s.m,h.state)
    for k,x in zip(s.command,s.packets,strict=True):buf.update(k,x)
    return parameters(buf),tuple(tuple(z) for z in buf.by)
def graph(data):
    """Enumerate all simple state paths, without scoring any later motion or run labels."""
    result={i:[] for i in data}
    need=defaultdict(list)
    todo=[]
    for name,s in data.items():
        if tuple(s.initial)==(0.,0.):todo.append(Hypothesis((name,),'cold',()))
        else:need[tuple(s.initial)].append(name)
    while todo:
        h=todo.pop();key=h.path[-1];s=data[key]
        result[key].append(h)
        if s.truncated:continue
        terminal,buf=advance(s,h)
        for child in need[signature(terminal)]:
            if child in h.path:continue
            route=h.path+(child,)
            todo.append(Hypothesis(route,'fresh',()))
            if data[child].m==s.m:todo.append(Hypothesis(route,'carry',buf))
    return result

def times(s,h,suppress=False):
    """The current command is applied only after recording has closed."""
    history=memory(s.m,h.state);count=np.zeros(2,int)
    side=[];tick=[];pars=[];exposed=[]
    for i,x in enumerate(s.packets):
        par=s.initial if i==0 or suppress else parameters(history)
        y,t=contact(x,par,s.feedback)
        tick.append(t);side.append(y);pars.append(par)
        exposed.append(bool(count.min()<s.m))
        k=s.command[i]
        history.update(k,x)
        count[k-1]+=len(x)
    return np.array(tick),np.array(side),np.array(pars),np.array(exposed)

def allowed(ticks,observed,truncated):
    valid=ticks==observed
    if truncated:valid[-1]=(ticks[-1]<0 or ticks[-1]>=observed[-1])
    return valid

def decide(modes,valid):
    """One row per feasible initial history. Take account only of observed prefixes."""
    if len(modes)!=len(valid):raise ValueError('Unaligned observations')
    if not modes:return 0,'missing','missing'
    ok=np.logical_and.accumulate(np.asarray(valid,bool),axis=1)
    answers=[]
    for col in ok.T:
        left=set(np.asarray(modes)[col])
        answers.append('neither' if not left else next(iter(left)) if len(left)==1 else 'ambiguous')
    for i,v in enumerate(answers):
        if v not in ('neither','ambiguous'):return i+1,v,answers[-1]
    return 0,answers[-1],answers[-1]
