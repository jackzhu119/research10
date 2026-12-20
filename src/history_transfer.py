"""S88. Separate transfer of a gain and offset from transfer of the observations."""
import numpy as np
from startup_moments import Buffer,location_scale
from shin_signal import supported
from contact import Contact

def from_trials(m,command,pack):
    history=Buffer(m)
    for k,x in zip(command,pack,strict=True):history.update(k,x)
    return history

def parameters(history):
    mu,sd=location_scale(history.mean()[1])
    if not np.isfinite(sd):raise ValueError('Undefined history')
    return np.array([mu*50.,1./(sd*50.)])

def signature(par):
    return tuple(float(f'{z:.6g}') for z in par)

def predecessors(ends,starts):
    """Hashes or arbitrary labels index rows. No use of subject order or protocol."""
    return {i:[k for k,e in ends.items() if k!=i and signature(e)==tuple(s)] for i,s in starts.items()}

def transform(x,par):
    mu,gain=par
    return (x*50.-mu)*gain

def increments(x,position,par,unit):
    a,v=supported(x,position)
    err=np.abs(v-unit*transform(a,par))
    return len(v),err.sum(),int(np.count_nonzero(err>=1.)),err.max(initial=0.)

def contact(x,par,feedback):
    model=Contact(1,.128,feedback,47)
    for v in transform(x,par):
        result=model.push([v])
        if result is not None:return result,model.tick
    return -1,-1

def identify(fresh,retained):
    if fresh and retained:return 'ambiguous'
    if not fresh and not retained:return 'neither'
    return 'fresh' if fresh else 'carry'

def transition(before,previous,record,pack,m,feedback,initial):
    """Offer two histories at t=0. Fix one by trial 2 only. No current command in a velocity."""
    fresh=Buffer(m)
    history=from_trials(m,before.command,previous)
    unit=2047.5*.128/feedback
    resolution=None;out=[]
    for i,(k,x,pos,edge) in enumerate(zip(record.command,pack,record.positions,record.edge,strict=True)):
        if i==0:
            pars=dict(header=initial,predecessor=parameters(history),cold=(0.,0.))
            stage='first'
        else:
            pars=dict(fresh=parameters(fresh),carry=parameters(history),fixed=initial)
            stage='calibration' if i==1 else 'replaced' if min(fresh.size())==m else 'exposed'
            if stage=='replaced':np.testing.assert_array_equal(pars['fresh'],pars['carry'])
        comp={}
        for label,par in pars.items():
            n,e,a,peak=increments(x,pos,par,unit)
            comp[label]=a==0
            side,tick=contact(x,par,feedback)
            out.append(dict(stage=stage,trial=i+1,method=label,updates=len(x),interior=n,error=e,violations=a,
                       peak=peak,eligible=int(edge>=0),exact=int(edge>=0 and side==edge and tick==len(x)),
                       chosen=resolution==label))
        if i==1:resolution=identify(comp['fresh'],comp['carry'])
        history.update(k,x);fresh.update(k,x)
    return resolution,out
