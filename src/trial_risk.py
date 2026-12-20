"""S37. NumPy-only, all-request outcome probabilities from stopped EEG streams."""
import csv
from pathlib import Path
import numpy as np
from observer import Candidate,rank,validate,signed

CLASSES=('timeout','hit','opposite','negative','positive')
# Native code indexed by current command and requested outcome category.
ORDER=np.array([[0,1,2,4,3],[0,2,1,4,3],[0,3,4,2,1],[0,4,3,2,1]],int)
CATEGORY=np.argsort(ORDER,axis=1)
PROMPT=['ask1','ask2','ask3','slot','last1','last2','last3','last4','same_axis']
TIMING=PROMPT+['duration','previous_timeout','axis_timeout','same_timeout']
HISTORY=TIMING+[prefix+'_'+name for prefix in ('previous','axis','same') for name in CLASSES[1:]]
PERP=['perp','abs_perp']
PARA=['para','abs_para']
FEATURES={'Prompt':PROMPT,'Timing':TIMING,'History':HISTORY,'TimingEEG':TIMING+PERP+PARA,
          'Parallel':HISTORY+PARA,'Perpendicular':HISTORY+PERP,'Full':HISTORY+PERP+PARA}

class TableCandidate(Candidate):
    def __init__(self,mapping,reference,warm):
        super().__init__(mapping,reference,warm)
        self.table=np.zeros((4,5))
    def _commit(self,y,u,x):
        self.table[y-1,u]+=1
        super()._commit(y,u,x)
    def full_features(self,y,pre,slot):
        validate(y,pre,self.channels,True)
        fields={f'ask{i}':int(i==y) for i in range(1,4)}
        fields['slot']=slot
        py,pu,pn=self.prev if slot>1 else (0,-1,0)
        fields.update({f'last{i}':int(i==py) for i in range(1,5)})
        fields.update(same_axis=int(py!=0 and (py<=2)==(y<=2)),duration=pn/151.)
        order=ORDER[y-1]
        same=self.table[y-1]
        avg=same+self.table[order[2]-1]
        if not avg.sum():raise ValueError('Both requested axes required in calibration')
        # If there was no matching command, use the pooled same-axis frequencies.
        for k,a in [('previous',(order==pu).astype(float)),('axis',avg[order]/avg.sum()),
                    ('same',same[order]/same.sum() if same.sum() else avg[order]/avg.sum())]:
            fields.update({k+'_'+v:f for v,f in zip(CLASSES,a)})
        z=np.arcsinh((pre.mean(0)@self.mat-self.mu)/self.sd)
        idle=int(y<=2);a=z[idle];b=z[1-idle]*signed(y)
        fields.update(perp=a,abs_perp=abs(a),para=b,abs_para=abs(b))
        return fields

class FiveWay:
    """Calibration accepts only sequences of (command, amplitude[steps, channels])."""
    def __init__(self,warm,cal,coefficients=None):
        self.losses=rank(warm,cal)
        best=min(self.losses.values())
        self.selected=[k for k,v in self.losses.items() if v==best]
        self.states=[TableCandidate(*k,warm) for k in self.selected]
        for y,a in cal:
            for state in self.states:state.complete(y,a)
        self.slot=1
        self.coef=coefficients
    def inputs(self,y,pre):
        return [state.full_features(y,pre,self.slot) for state in self.states]
    def complete(self,y,a):
        outcomes=[state.complete(y,a) for state in self.states]
        self.slot+=1
        return outcomes
    def predict(self,y,pre):
        if self.coef is None:self.coef=load_coefficients()
        a=self.inputs(y,pre)
        p=np.mean([probabilities(r,self.coef) for r in a],axis=0)
        return dict(zip(CLASSES,p.tolist()))

def load_coefficients(path=None):
    if path is None:path=Path(__file__).resolve().parents[1]/'results/S37/coefficients.csv'
    with open(path,encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if r['model']=='Full']
    if [r['feature'] for r in rows]!=['intercept']+FEATURES['Full']:
        raise ValueError('Incorrect feature order')
    a=np.array([[float(r[c]) for c in ['mean','scale',*CLASSES]] for r in rows])
    return a[:,0],a[:,1],a[:,2:]

def probabilities(row,coef):
    mean,scale,beta=coef
    x=np.array([1.,*[row[f] for f in FEATURES['Full']]])
    v=((x-mean)/scale)@beta
    p=np.exp(v-v.max())
    return p/p.sum()
