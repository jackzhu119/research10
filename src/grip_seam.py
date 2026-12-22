"""S248. Same-spectrum shifted reference in instructed actions and quiet rest."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from thapa_history import corrected
from thapa_native import ROOT,indices
from grip_extract import CHANNELS,PHASES,GROUPS,BANDS,KINDS
from grip_native import quota
PH=PHASES+['rest']

def load(base):
    x=pd.read_csv(base/'s247/merged.csv')
    feat=[];z=[]
    for pid,g in x.groupby('person',sort=False):
        d=base/'s248'/('g%02d.npz'%pid)
        with np.load(d)as a:
            for key,v in dict(y=g.y,trial=g.epoch,status=g.complete,block=g.block,phases=PH,channels=CHANNELS,
                              bands=BANDS,keys=KINDS).items():np.testing.assert_equal(a[key],np.asarray(v))
            feat.append(a['sensor']);z.append(a['seam'])
    f=np.concatenate(feat);s=np.concatenate(z)
    assert len(x)==1558 and x.person.nunique()==14 and len(x)==len(f)==len(s)
    for j,name in enumerate(PHASES):
        yes=x.complete.eq(1).values if name.startswith(('touch','lift'))else np.ones(len(x),bool)
        np.testing.assert_equal(np.isfinite(f[:,j]).all((1,2)),yes)
        np.testing.assert_equal(np.isfinite(s[:,j]).all((1,2,3)),yes)
    q=np.full((len(x),3),np.nan)
    for key,g in x.groupby(['person','block']):
        np.testing.assert_equal(np.arange(1,len(g)+1),g.position.to_numpy())
        q[g.index]=quota(g.y.to_numpy(int))
    np.testing.assert_allclose(np.log(3*q[np.arange(len(x)),x.y.values]),x.nats)
    return x,f,s,q

def fractions(x,z):
    for pid,g in x.groupby('person'):
        for j,name in enumerate(PH+['led_matched']):
            h=g[g.complete==1]if name in ['led_matched','touch_pre','touch_post','lift_pre']else g
            t=j if j<len(PH)else PH.index('led_pre')
            data=z[h.index,t]
            for group,labels in GROUPS.items():
                if group=='muscle' and name=='rest':continue
                v=data[:,indices(CHANNELS,labels)]
                for i,(_,hi)in enumerate(BANDS):
                    a=v[:,:,i];den=a[...,:1]
                    assert np.isfinite(a).all()
                    q=np.divide(a,den,out=np.full_like(a,np.nan),where=den>0)
                    w=np.nanmean(np.nanmean(q,axis=1),axis=0)
                    yield dict(person=pid,window=name,group=group,upper=hi,n=len(a),zero=(den==0).sum(),
                         diff=w[1]-w[2],**dict(zip(KINDS,w)))
def contrasts(v):
    p=v.pivot(index='person',columns=['group','window'],values='diff')
    effects={g+' '+m:p[g,m]for g in ['central','eye','muscle']for m in ['led_pre','touch_pre','rest']
                if not (g=='muscle' and m=='rest')}
    effects.update({g+' touch_minus_led':p[g,'touch_pre']-p[g,'led_matched']for g in ['central','eye','muscle']})
    effects['central_minus_local touch']=p['central','touch_pre']-p['local','touch_pre']
    assert len(effects)==12
    return corrected(effects)
def main(base):
    pri=base/'s248';out=ROOT/'results/S248';out.mkdir(exist_ok=True)
    x,_,s,q=load(base)
    a=pd.DataFrame(fractions(x,s));a.to_csv(pri/'people.csv',index=False)
    b=a.groupby(['upper','window','group']);w=b[['E','I','R','D','phase_mean','diff']].mean()
    w['people']=b.n.size();w['trials']=b.n.sum();w['zero']=b.zero.sum()
    w.to_csv(out/'summary.csv')
    z=contrasts(a[a.upper==100]);z.to_csv(out/'tests.csv',index=False)
    contrasts(a[a.upper==32]).to_csv(out/'beta.csv',index=False)
    qual=pd.concat([pd.read_csv(k)for k in pri.glob('g??.qual')])
    qc=pd.concat([pd.read_csv(k)for k in pri.glob('g??.qc')])
    qual.drop(columns='person').groupby('window').sum().to_csv(out/'quality.csv')
    pd.DataFrame([qc[['nonfinite','flat','repeat']].sum()]).to_csv(out/'epochs.csv',index=False)
    print(w.loc[100].E.unstack().round(4).to_string())
    print(z[['test','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
