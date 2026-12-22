"""S227-S229. Fixed summaries and cohorts defined independent of neural outcomes."""
from pathlib import Path
import numpy as np
import pandas as pd
from iackd_clock import KEY,ROOT
from iackd_validate import files
from iackd_native import ROI,EYE,BANDS,PHASE
from stats_common import describe,holm

SUBSETS=['clock','dual','raw','raw_frame']
def features(base):
    rows=[]
    t=pd.read_csv(base/'s224/events.csv')
    for k,g in t.groupby(KEY):
        p,_=files(base,k)
        with np.load(p)as z:
            np.testing.assert_array_equal(z['tick'],g.tick)
            u={key:z[key] for key in ['eye','early','beta','earlier','before','after']}
            signals=z['ocular']
            for i,c in enumerate(EYE):
                for j,w in [(1,'prepare'),(2,'early'),(3,'past')]:u[c+'_'+w]=signals[:,j,i]-signals[:,0,i]
            v=z['energy']
            b=v[...,1]-v[...,0]
            for i,w in enumerate(PHASE):
                for j,m in enumerate(BANDS):
                    for a,f in enumerate(ROI):
                        if (f in ['central','front','parietal','direct'] and m=='beta') or (f=='central' and m=='mu'):
                            u[m+'_'+f+'_'+w]=b[:,i,j,a]
            rows.append(pd.concat([g.reset_index(drop=True),pd.DataFrame(u)],axis=1))
    return pd.concat(rows,ignore_index=True)

def cohorts(base,x):
    v=pd.read_csv(base/'s226/validated.csv')
    raw=pd.read_csv(base/'s231/mapping.csv')
    for name in SUBSETS:
        if name in ('raw','raw_frame'):
            u=raw[raw.event.notna()].copy()
            if name=='raw_frame':u=u[u.one_frame.eq(True)]
            u=u.drop(columns='lm_trial').rename(columns={'rs':'ds','rc':'dc','trial':'lm_trial'})
        else:
            u=v[v.linked].copy()
            if name=='dual':u=u[u.dual]
        cols=KEY+['event','tick','lm_trial','ds','dc','r_hit','touch','start']
        y=x.merge(u[cols],on=KEY+['event','tick'],how='inner',validate='one_to_one')
        y['lm_trial']=y.lm_trial.astype(int)
        if y.duplicated(KEY+['lm_trial']).any():raise ArithmeticError
        yield name,y.assign(action=y.ds*y.dc,side=np.where(y.hand=='right',1,-1))

def selected(g):
    return [('all',g),('repeated',g[g.person>1]),('variable',g[g.person==1])]

def tests(q,main,k='primary'):
    """q has exactly one row per participant, no trial-wise uncertainty."""
    vals=[]
    for name,v in main.items():
        a=v.dropna()
        if len(a)<2:continue
        vals.append(dict(test=name,primary=True,**describe(a.to_numpy())))
    s=pd.DataFrame(vals)
    for key in ['p','sign_p']:
        # Preserve a complete family for structurally constant effects.
        s['holm_'+key]=holm(s[key].fillna(1))
    return s

def estimates(by,fields,counts):
    rows=[]
    for name,t in by:
        name=name if isinstance(name,tuple) else (name,)
        for grp,d in selected(t):
            if d.empty:continue
            if d.person.duplicated().any():raise ValueError('Repeated participant')
            rows.append(dict(keys='.'.join(map(str,name)),schedule=grp,people=len(d),**{k:d[k].sum()for k in counts},
                    **{k:d[k].mean()for k in fields}))
    return pd.DataFrame(rows)
