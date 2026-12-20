"""S99. Cue-only alignment and a known replacement time for omitted prehistory."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from repr_blocks import kim
from physical_replay import replay
from stats_common import describe,holm

def alignment(command):
    y=np.asarray(command[:25])
    if len(y)!=25 or not np.all(np.isin(y,[1,2])):raise ValueError('Need the first 25 binary prompts')
    first=np.all(y[:-1:2]!=y[1::2]);second=np.all(y[1::2]!=y[2::2])
    return 'both' if first and second else 'first' if first else 'second' if second else 'neither'

def exposure(command,n,m=750):
    y=np.asarray(command);v=np.asarray(n)
    if not np.isin(y,[1,2]).all() or v.shape!=y.shape or np.any(v<1):raise ValueError('Bad active clocks')
    prior=np.stack([np.r_[0,np.cumsum(v*(y==k))[:-1]] for k in (1,2)],1)
    return np.minimum(m,prior)

def one(b):
    assert b.dataset=='Kim' and len(b.command)==75
    phase=alignment(b.command)
    known=exposure(b.command,b.n)
    complete=known.min(1)==750
    assert np.all(np.diff(complete.astype(int))>=0)
    motion=replay(b)
    np.testing.assert_equal(motion.count[:,0],known)
    side,tick=motion.prediction.T
    exact=(side==b.actual)&(tick==b.n)
    return pd.DataFrame(dict(person=b.person,visit=b.visit,part=b.group,axis=b.axis,practice=b.visit==1 and b.group==1,
                run=b.run,trial=np.arange(len(b.n))+1,cue=b.command,attained=b.actual,updates=b.n,alignment=phase,
                prehistory=~complete,first_known=known[:,0],second_known=known[:,1],correct=b.actual==b.command,
                resolved=b.actual>0,error=~exact,predicted=side,tick=tick))
def trials(base):
    return pd.concat([one(b) for p in range(1,38) for b in kim(base,p)],ignore_index=True)
ID=['person','visit','part','axis','practice','alignment']
def summaries(t):
    blocks=t.groupby(ID).agg(exposed=('prehistory','sum'),errors=('error','sum')).reset_index()
    blocks['beyond']=np.maximum(0,blocks.exposed-25)
    blocks['after_25']=blocks.exposed>25
    blocks['unresolved']=blocks.exposed==75
    assert len(blocks)==280 and len(t)==21000
    design=blocks.groupby(['visit','part','axis','alignment']).agg(blocks=('person','size'),
          errors=('errors','sum'),earliest=('exposed','min'),median=('exposed','median'),
          latest=('exposed','max'),exposed=('exposed','sum'),after_first_run=('after_25','sum'),
          beyond_25=('beyond','sum'),never_replaced=('unresolved','sum')).reset_index()
    count=t.groupby(['visit','part','axis','prehistory','run']).agg(events=('error','size'),people=('person','nunique'),
          errors=('error','sum'),known_hits=('correct','sum'),valid=('resolved','sum')).reset_index()
    align=t.groupby(['practice','axis','alignment','prehistory']).agg(events=('error','size'),
          people=('person','nunique'),errors=('error','sum'),hits=('correct','sum'),resolved=('resolved','sum')).reset_index()
    effect=[]
    for (axis,prior),g in t.groupby(['axis','prehistory']):
        z=g.groupby(['person','visit','part']).error.mean().unstack(['visit','part']).dropna()
        gain=100*((z[1,1]-z[1,2])-(z[2,1]-z[2,2]))
        effect.append(dict(axis=axis,prehistory=prior,**describe(gain)))
    a=pd.DataFrame(effect)
    assert len(a)==4
    a['holm']=holm(a.p.fillna(1.))
    return dict(design=design,events=count,alignment=align,changes=a)
def run(base,dest):
    t=trials(base)
    out=summaries(t)
    dest.mkdir(exist_ok=True,parents=True)
    for k,g in out.items():g.to_csv(dest/(k+'.csv'),index=False)
    print(out['design'].groupby(['visit','part','alignment'])[['blocks','errors','exposed','after_first_run','beyond_25']].sum())
    z=out['events'].groupby(['visit','part','prehistory'])[['events','errors']].sum()
    print(z.assign(error_pct=(100*z.errors/z.events).round(2)))
    print(out['changes'][['axis','prehistory','n','estimate','lo','hi','p','holm']].round(6).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:3]))
