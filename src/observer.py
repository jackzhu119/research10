"""Stopped-stream observer for a two-axis BCI. Requires NumPy and the frozen weights.

Conventions: 1, 2, 3, 4 = right, left, up, down. A completed item is
(request, amplitude) with 1..151 rows at 40 ms. Amplitude columns are C3, C4
or C3, C4, P3, P4, PZ, POZ in order. See protocols/S36.json for scope.
"""
import csv
from pathlib import Path
import numpy as np
from controller import MAPS, Replay
from terminal_order import MODELS, trajectories, measurements, calibrate

def signed(u):
    return 0 if not u else (1 if u%2 else -1)

def off_axis(y,u):
    return signed(u) if (u<=2)!=(y<=2) else 0

def validate(y,a,channels,strict=False):
    if y not in (1,2,3,4) or a.ndim!=2 or a.shape[1]!=channels:
        raise ValueError('Invalid request or component dimension')
    if not (len(a)==18 if strict else 1<=len(a)<=151):
        raise ValueError('Expected 18 pre-update estimates or 1 to 151 completed steps')
    if not np.isfinite(a).all() or (a<0).any():
        raise ValueError('Input must be nonnegative finite amplitudes, not power or voltages')

class ModelBank:
    def __init__(self,path=None):
        if path is None:path=Path(__file__).resolve().parents[1]/'results/S35/coefficients.csv'
        groups={}
        with open(path,encoding='utf-8') as f:
            for r in csv.DictReader(f):
                groups.setdefault((r['axis'],r['model']),[]).append(r)
        self.coef={}
        for key,g in groups.items():
            names=[r['feature'] for r in g]
            data=np.array([[float(r[k]) for k in ('mean','scale','negative','other','positive')] for r in g])
            assert names[0]=='intercept' and len(set(names))==len(g)
            # Absorb the training-only centering and scaling into the coefficients.
            coef=data[:,2:]/data[:,1,None]
            coef[0]-=data[:,0]@coef
            self.coef[key]=(names[1:],coef)

    def probabilities(self,axis,model,row):
        fields,coef=self.coef[axis,model]
        z=np.array([1.]+[row[k] for k in fields])@coef
        p=np.exp(z-z.max())
        return p/p.sum()

def component_matrix(mapping,channels):
    if channels not in (2,6) or (channels==2 and mapping!='MI'):
        raise ValueError('Only MI is defined for C3, C4 alone')
    return np.array(MAPS[mapping],float)[:,:channels].T

def rank(warm,cal):
    """Select only on run 2, without task assignment metadata or outcomes."""
    if not warm or not cal or set(y for y,a in warm)!={1,2,3,4}:raise ValueError('Incomplete reference')
    channels=warm[0][1].shape[1]
    maps=tuple(MAPS) if channels==6 else ('MI',)
    mat=np.concatenate([component_matrix(name,channels) for name in maps],axis=1)
    x=[];cmd=[]
    for y,a in [*warm,*cal]:
        validate(y,a,channels)
        x.append((a@mat).reshape(len(a),len(maps),2));cmd.append(y)
    rec=measurements(trajectories(x,np.array(cmd),len(warm)))
    order=[(m,r) for m in maps for r in MODELS]
    _,losses=calibrate(rec,slice(None),np.arange(len(order)))
    return dict(zip(order,losses['terminal']))

class Candidate:
    """No achieved outcome is accepted during calibration, forecast or completion."""
    def __init__(self,mapping,reference,warm):
        self.channels=warm[0][1].shape[1]
        self.mat=component_matrix(mapping,self.channels)
        self.reference=reference
        self.memory=Replay(2)
        for y,a in warm:
            validate(y,a,self.channels)
            self.memory.observe(y,a@self.mat)
        self.counts=np.zeros((2,4))
        self.initial=None
        self.prev=None
        self._refresh()

    def _refresh(self):
        r=self.memory.references()[self.reference]
        self.mu=r[0].copy()
        self.sd=np.sqrt(r[1]-r[0]**2)
        if not np.all(self.sd>0):raise ValueError('Degenerate controller reference')

    def freeze_initial(self):
        if np.any(self.counts[:,-1]==0):raise ValueError('Both axes needed for initialization')
        self.initial=self.counts.copy()

    def complete(self,y,a):
        validate(y,a,self.channels)
        x=a@self.mat
        d=(x.mean(0)-self.mu)/self.sd
        u=0 if len(a)==151 else 1+np.argmax([d[0],-d[0],d[1],-d[1]])
        self._commit(y,u,x)
        return int(u)

    def _commit(self,y,u,x):
        w=off_axis(y,u)
        self.counts[int(y<=2)]+=[w==1,w==-1,u==0,1]
        self.prev=(y,u,len(x))
        self.memory.observe(y,x)
        self._refresh()

    def features(self,y,pre,slot):
        validate(y,pre,self.channels,True)
        py,pu,pn=self.prev
        if slot==1 or (py<=2)!=(y<=2):return None
        idle=int(y<=2)
        w=off_axis(py,pu)
        result=dict(ss=int(py%2 and y%2),sn=int(py%2 and not y%2),ns=int(not py%2 and y%2),
            run3=1,slot=slot,prev_plus=int(w==1),prev_minus=int(w==-1),prev_timeout=int(pu==0),
            parallel=signed(pu)*signed(y) if not w else 0,duration=pn/151.)
        for code,arr in [('init',self.initial),('past',self.counts)]:
            for k,v in zip(('plus','minus','timeout'),arr[idle,:3]/arr[idle,3]):
                result[code+'_'+k]=v
        z=np.arcsinh((pre.mean(0)@self.mat-self.mu)/self.sd)
        a,b=z[idle],z[1-idle]*signed(y)
        result.update(clean_idle=a,clean_abs_idle=abs(a),clean_active=b,clean_abs_active=abs(b))
        return result

class Observer:
    """One warm-up run, one calibration run, then forecast before every completion."""
    def __init__(self,warm,cal,bank=None,*,fixed=None):
        if fixed is None:
            self.losses=rank(warm,cal)
            best=min(self.losses.values())
            self.selected=[k for k,v in self.losses.items() if v==best]
        else:
            self.losses={}
            self.selected=[fixed]
        self.models=[Candidate(*key,warm) for key in self.selected]
        self.bank=ModelBank() if bank is None else bank
        self.calibration=[self._complete(y,a) for y,a in cal]
        for c in self.models:c.freeze_initial()
        self.slot=1

    def _complete(self,y,a):
        outcomes=[c.complete(y,a) for c in self.models]
        return np.bincount(outcomes,minlength=5)/len(outcomes)

    def complete(self,y,a):
        probs=self._complete(y,a)
        self.slot+=1
        return probs

    def forecast(self,y,pre,models=('Compact',)):
        """Return {model: [negative, other, positive]}, or None when out of scope."""
        rows=[c.features(y,pre,self.slot) for c in self.models]
        if rows[0] is None:return None
        axis='y' if y<=2 else 'x'
        return {name:np.mean([self.bank.probabilities(axis,name,r) for r in rows],axis=0)
                for name in models}
