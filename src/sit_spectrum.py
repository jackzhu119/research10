"""S202. Fixed anatomical contrasts on 250 Hz SitStand recordings."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal.windows import hann
from sitstand import load,NAMES,describe,holm
from fixed_sitstand import accuracy

BANDS={'theta':(4,8),'alpha':(8,13),'beta':(13,30),'high':(35,45)}
STAGES={'fix1':('observe',-500),'fix2':('observe',-250),'figure':('observe',0),
         'prepare':('sample',-250),'onset':('sample',0),'second':('sample',250),'third':('sample',500)}

def derive(x):
    """Return channels per local recording and paired electrodes per matched row."""
    def row(s):return x[:,[NAMES.index(n) for n in s.split()]]
    groups={'car':x-x.mean(1,keepdims=True)}
    for name,near in [('Cz','FC1 FC2 CP1 CP2'),('C3','FC5 FC1 CP5 CP1'),('C4','FC2 FC6 CP2 CP6')]:
        groups['local_'+name]=row(name)-row(near).mean(1,keepdims=True)
    for r in 'FCP':
        groups['row_'+r]=row(r+'3 '+r+'4')-row(r+'z')
    return groups

def spectrum(x):
    if x.ndim!=3 or x.shape[1:]!=(len(NAMES),250) or not np.isfinite(x).all():raise ValueError
    x=np.asarray(x,float)
    base=(x-x.mean(2,keepdims=True))*hann(250,sym=False)
    raw=np.fft.rfft(base,axis=2)
    groups=derive(raw)
    out={}
    for name,(i,j) in BANDS.items():
        for g,q in groups.items():
            power=(np.abs(q[:,:,i:j])**2).sum(2)
            if g=='car':
                for ch,col in zip(NAMES,power.T):out[(name,ch)]=col
            else:out[(name,g)]=power.mean(1)
    p=pd.DataFrame(out)
    if (p<=0).any().any():raise ValueError('Flat band')
    return np.log(p)

def measure(raw,e):
    e=e[e.action>0].reset_index(drop=True)
    frames={}
    for key,(ref,lag) in STAGES.items():
        j=e[ref].to_numpy()[:,None]+lag+np.arange(250)
        assert (j[:,0]>=e.start).all() and (j[:,-1]<np.where(e.output>0,e.output,e.rest)).all()
        frames[key]=spectrum(raw[:,j].transpose(1,0,2))
    frames['action']=(frames['second']+frames['third'])/2
    state=pd.concat(frames,axis=1)
    state.index=pd.MultiIndex.from_frame(e[['person','phase','posture','motor','run','slot']])
    state.columns.names=['stage','band','sensor']
    return state

def compare(x):
    return x.xs(1,level='motor')-x.xs(0,level='motor')

def results(data,dest):
    key=['person','phase','posture']
    levels=key+['motor']
    ref=(data['fix1']+data['fix2'])/2
    z=pd.concat({name:data[name]-ref for name in list(STAGES)+['action']},axis=1)
    z.columns.names=data.columns.names
    raw=compare(data.groupby(level=levels).mean())
    t=compare(z.groupby(level=levels).mean())
    agg=['phase','posture']
    def long(v):
        return v.groupby(level=agg).mean().T.stack(agg,future_stack=True)
    pd.DataFrame({'change':long(t),'raw':long(raw)}).to_csv(dest/'contrasts.csv')
    main=z['action']['beta'];fn=(main.row_F+main.row_P)/2-main.local_Cz
    vote=pd.Series(accuracy(data.index.get_level_values('motor').to_numpy(),fn.to_numpy()),index=data.index)
    ba=vote.groupby(level=levels).mean().groupby(level=key).mean()
    a=t['action']['beta']
    p=pd.DataFrame(dict(central=a.local_Cz,region=a.row_C-(a.row_F+a.row_P)/2,
               spectral=a.local_Cz-t['action']['high'].local_Cz,vote=ba-.5))
    p.groupby(level=agg).mean().to_csv(dest/'summary.csv')
    byslot=vote.groupby(level=agg+['person','slot']).mean().groupby(level=agg+['slot']).mean()
    byslot.rename('accuracy').to_csv(dest/'positions.csv')
    rows=[]
    for h,b in p.xs('online',level='phase').groupby(level='posture'):
        for c in b:rows.append(dict(posture=h,measure=c,**describe(b[c])))
    r=pd.DataFrame(rows)
    for c in ['p','sign_p']:r['holm_'+c]=holm(r[c])
    r.to_csv(dest/'effects.csv',index=False)
    print(p.groupby(level=agg).mean().round(4).to_string())
    print(r[['posture','measure','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))

def main(root,design,log,dest):
    for f in [log,dest]:f.mkdir(exist_ok=True,parents=True)
    rows=[]
    for j in range(1,33):
        x,e,n=load(root,design,j)
        rows.append(measure(x,e))
    s=pd.concat(rows)
    assert len(s)==7679
    np.savez_compressed(log/'spectra.npz',values=s.to_numpy(),rows=np.array(s.index.tolist(),str),columns=np.array(s.columns.tolist(),str))
    results(s,dest)
if __name__=='__main__':main(*map(Path,sys.argv[1:5]))
