"""Minimal standalone five-way predictor. Dependencies: NumPy and the S46 JSON file.

A completed trial has 1..151 rows of six nonnegative sensor amplitudes.
The call to predict requires exactly the 18 chronological estimates whose
160-ms windows end at -800, -760, ..., -120 ms relative to the update clock.
finish accepts only feedback samples and updates the state for the next trial.
"""
from pathlib import Path
import json
import numpy as np

NAMES=('timeout','hit','opposite','negative','positive')
CHANNELS=('C3','C4','P3','P4','PZ','POZ')
EDGE_ORDER=((0,1,2,4,3),(0,2,1,4,3),(0,3,4,2,1),(0,4,3,2,1))

def validate(y,a,pre=False):
    if isinstance(y,(bool,np.bool_)) or not isinstance(y,(int,np.integer)) or y not in range(1,5):
        raise ValueError('Expected integer request 1..4')
    a=np.asarray(a,dtype=float)
    if a.ndim!=2 or a.shape[1]!=6 or not np.isfinite(a).all() or np.any(a<0):
        raise ValueError('Expected six nonnegative finite amplitude columns')
    if not (len(a)==18 if pre else 1<=len(a)<=151):
        raise ValueError('Wrong number of estimates for this phase')
    return a

def load(path=None):
    if path is None:path=Path(__file__).resolve().parents[1]/'results/S46/models.json'
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data['schema']!=1 or data['channels']!=list(CHANNELS) or data['classes']!=list(NAMES):
        raise ValueError('Unexpected model schema')
    return data

class Mode:
    def __init__(self,law):
        self.W=np.asarray(law['weight'],float).T
        self.rules=tuple(law['references'])
        if self.W.shape!=(6,2) or len(self.rules)!=2 or set(self.rules)-{'H','V'}:
            raise ValueError('Expected a pair of six-channel projections with axis references')
        self.hist=[np.empty((0,2)) for _ in range(4)]
        self.table=np.zeros((4,5))
        self.prev=(0,-1,0)
        self.radii=[]
    def update(self,y,steps):
        self.hist[y-1]=np.concatenate([self.hist[y-1],steps])[-750:]
    def moments(self):
        if any(len(x)==0 for x in self.hist):
            raise ValueError('Every command must be present in warm-up')
        pairs=np.array([[0,1] if r=='H' else [2,3] for r in self.rules])
        mu=[];sd=[]
        for j,idx in enumerate(pairs):
            a,b=(self.hist[i][:,j] for i in idx)
            m=.5*(a.mean()+b.mean())
            var=.5*((a*a).mean()+(b*b).mean())-m*m
            if var<=0 or not np.isfinite(var):raise ValueError('Degenerate reference')
            mu.append(m);sd.append(np.sqrt(var))
        return np.array(mu),np.array(sd)
    def complete(self,y,a,cal=False):
        raw=a@self.W
        mu,s=self.moments()
        z=((raw-mu)/s).sum(0)
        edge=0 if len(a)==151 else int(np.argmax([z[0],-z[0],z[1],-z[1]]))+1
        if cal and edge:self.radii.append(max(abs(z)))
        self.table[y-1,edge]+=1
        self.prev=y,edge,len(a)
        self.update(y,raw)
        return edge
    def dispersion(self):
        r=np.array(self.radii)
        if len(r)<2:return 0.
        i,j=np.triu_indices(len(r),1)
        den=r[i]+r[j]
        t=np.divide(r[i]-r[j],den,out=np.zeros(len(i)),where=den>0)
        return np.mean(t*t)
    def variables(self,y,pre,slot):
        prev,d,k=(0,-1,0) if slot==1 else self.prev
        v={f'ask{i}':float(y==i) for i in (1,2,3)}
        v.update({f'last{i}':float(prev==i) for i in (1,2,3,4)})
        v.update(slot=slot,duration=k/151.,same_axis=int(prev>0 and (prev<=2)==(y<=2)))
        order=np.array(EDGE_ORDER[y-1])
        a=self.table[y-1,order]
        pool=a+self.table[order[2]-1,order]
        if not pool.sum():raise ValueError('Calibration must cover both axes')
        ratios=pool/pool.sum()
        for prefix,values in [('same',a/a.sum() if a.sum() else ratios),('axis',ratios),('previous',order==d)]:
            for c,z in zip(NAMES,values):v[prefix+'_'+c]=float(z)
        m,s=self.moments()
        x=np.arcsinh(((pre@self.W).mean(0)-m)/s)
        active=int(y>2)
        p=x[active]*(1 if y%2 else -1)
        q=x[1-active]
        v.update(para=p,abs_para=abs(p),perp=q,abs_perp=abs(q))
        return v

class ForecastStream:
    """Create a fresh instance for each three-run block. Accepts no recorded outcomes."""
    def __init__(self,bundle,family,warm,calibration):
        self.head=bundle['head']
        candidates=[Mode(b) for b in bundle['families'][family]]
        for y,a in warm:
            a=validate(y,a)
            for c in candidates:c.update(y,a@c.W)
        for y,a in calibration:
            a=validate(y,a)
            for c in candidates:c.complete(y,a,cal=True)
        if not candidates or any(c.table[:2].sum()==0 or c.table[2:].sum()==0 for c in candidates):
            raise ValueError('Supply calibration events on both axes')
        self.losses=np.array([c.dispersion() for c in candidates])
        self.selected=np.where(self.losses==self.losses.min())[0]
        self.active=[candidates[j] for j in self.selected]
        self.slot=1
        self.pending=None

    def predict(self,y,pre):
        if self.pending is not None:raise RuntimeError('Call finish before the next forecast')
        if self.slot>25:raise RuntimeError('New block requires a fresh reference')
        x=validate(y,pre,True)
        h=self.head
        predictions=[]
        for c in self.active:
            features=c.variables(y,x,self.slot)
            z=(np.array([features[k] for k in h['features']])-h['mean'])/h['scale']
            logits=np.r_[1.,z]@h['coefficients']
            mass=np.exp(logits-logits.max())
            predictions.append(mass/mass.sum())
        self.pending=int(y)
        return dict(zip(NAMES,np.mean(predictions,axis=0).tolist()))

    def finish(self,feedback):
        if self.pending is None:raise RuntimeError('Predict before completing a trial')
        a=validate(self.pending,feedback)
        inferred=[c.complete(self.pending,a) for c in self.active]
        self.pending=None
        self.slot+=1
        return (np.bincount(inferred,minlength=5)/len(inferred)).tolist()
