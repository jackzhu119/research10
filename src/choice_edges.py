"""S246. Equal-spectrum reference directions cost one real dimension each.

Write D x[n] = x[n] - x[n-1 mod N]. Then D r = 1-N*delta_0 for
r[n]=n-(N-1)/2. Hence the nonzero Fourier coefficients of r are
-N/(1-exp(-2 pi i k/N)). Use the actual sampled ramp so no continuum or
Nyquist approximation is required. A pure ramp can account for all the
band energy with just one direction. The same shifted ramp has identical
band energy but can align differently with the fixed direction. A generic
point process, muscle or neural transient can also have such projections.

For orthogonal real band projector B and u=Br/||Br||, the orthogonal
energies are (u'x)^2/N and (||Bx||^2-(u'x)^2)/N. Subtracting a line
joining endpoints gives a different, generally oblique decomposition. Its
residual has energy E_perp + (u'x-||Br||*slope)^2/N, possibly *larger*
than ||Bx||^2/N. This is why we test both controls. Random-phase mean
under independent uniform phase of the two real coordinates per frequency
can also be evaluated exactly, preserving every measured periodogram.
"""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.signal import periodogram
from native_power_eval import columns
from native_power import ORDER,POWER
from thapa_history import corrected,streamed
from thapa_audit import trials
from thapa_native import ROOT,indices,CENTRAL
from native_clock import NAMES,PHASE
from mark_clock import verified_open,batch_meta
from sensor_increment import GRP,folds,prepare,history
from thapa_classify import lda
from choice_bets import ranks
from choice_logit import fit,logp,tie_score

PHASES=['pre','lead1','before']
BANDS=[(14,32),(14,100)]
KINDS=['T','E','I','R','D','phase_mean']
ADDITIONS=['E','I','R','D','T','P','PE','PT','PR']
@lru_cache(maxsize=None)
def geometry(n,lo,hi):
    if n%2 not in (0,1) or n<4 or lo<=0 or hi>n or hi<=lo:raise ValueError
    r=np.arange(n)-(n-1)/2
    f=np.fft.rfftfreq(n,1/(2*n))
    ix=np.flatnonzero((f>=lo)&(f<hi))
    if len(ix)==0:raise ValueError
    s=np.zeros(len(f),complex);s[ix]=np.fft.rfft(r)[ix]
    raw=np.fft.irfft(s,n)
    norm=np.linalg.norm(raw)
    edge=raw/norm
    ref=np.roll(edge,n//2)
    np.testing.assert_allclose(abs(np.fft.rfft(edge)),abs(np.fft.rfft(ref)),atol=1e-12)
    return ix,edge,ref,norm,abs(s[ix]/norm)**2

def partition(x,lo,hi):
    n=x.shape[-1]
    ix,edge,ref,norm,u2=geometry(n,lo,hi)
    x=x.astype(float)-x.mean(-1,keepdims=True,dtype=float)
    # Primary range does not include an unpaired DC or Nyquist mode.
    s=np.fft.rfft(x,axis=-1)[...,ix]
    per=2*abs(s/n)**2
    total=per.sum(-1)
    e=x@edge;m=x@ref
    ec=e**2/n;mc=m**2/n
    r=total-ec
    if np.min(np.minimum(r,total-mc)/np.maximum(total,1e-12)) < -1e-10:raise ArithmeticError
    r=np.maximum(0,r)
    slope=(x[...,-1]-x[...,0])/(n-1)
    d=r+(e-norm*slope)**2/n
    random=per@(u2/n)
    return np.stack([total,ec,mc,r,d,random],axis=-1)

def features(base,u):
    out=np.full((len(PHASES),len(BANDS),len(u),21,len(KINDS)),np.nan)
    ch=indices(NAMES,CENTRAL+GRP['Q']+GRP['A'])
    t=trials(base)
    for row in batch_meta(base).itertuples():
        a=verified_open(base,row,'native')
        v=t[(t.person==row.person)&(t.day==row.day)];g=u[(u.person==row.person)&(u.day==row.day)]
        np.testing.assert_equal(g.native.values,v.index[v.valid].values)
        for i,k in enumerate(PHASES):
            x=a['signal'][v.valid.to_numpy(),PHASE.index(k)][:,ch].astype(float)
            for j,(lo,hi)in enumerate(BANDS):out[i,j,g.index]=partition(x,lo,hi)
    assert np.isfinite(out).all()
    with np.load(base/'s245/energy.npz')as q:
        np.testing.assert_equal(q['index'],u.native.values)
        raw=q['raw']
        for j,k in enumerate(PHASES):
            a=raw[:,ORDER.index(k),:21,5:9]
            for i,b in enumerate([a[...,0],a.sum(-1)]):
                np.testing.assert_allclose(b,out[j,i,...,0],atol=1e-10,rtol=1e-11)
    return out

def proportion(u,val):
    rows=[]
    for i,name in enumerate(PHASES):
        for j,(_,hi)in enumerate(BANDS):
            for pid,h in u[u.day>1].groupby('person'):
                for grp,ch in [('central',slice(0,14)),('eye',slice(14,18)),('acc',slice(18,21))]:
                    a=val[i,j,h.index,ch,:]
                    prop=np.divide(a,a[...,:1],out=np.zeros_like(a),where=a[...,:1]>0)
                    z=prop.mean(axis=(0,1))
                    rows.append(dict(window=name,upper=hi,person=pid,group=grp,n=len(h),**dict(zip(KINDS,z))))
    return pd.DataFrame(rows)

def study(job):
    i,j=job;name=PHASES[i];hi=BANDS[j][1];k=ORDER.index(name)
    x=val[i,j];m=next_m[k]
    y=u.y.to_numpy(int)
    results=[]
    parts=list(folds(u))
    a={}
    for l,tag in enumerate(KINDS[:5]):
        z=np.log1p(x[:,:,l])
        for what,data in [(tag,z[:,:14]),('p'+tag,z[:,14:])]:
            if what in ['pD','pT']:continue
            v=np.full((len(u),4),np.nan)
            for tr,te in parts:v[te]=lda(data[tr],y[tr],data[te])
            a[what]=ranks(v)[...,None]
    if j==0:np.testing.assert_equal(a['T'][:,:,0],ranks(power[0,:,k,POWER.index('beta')]))
    p=np.concatenate([m,a['pE'],a['pI'],a['pR']],axis=-1)
    pieces={'M':m,'P':p}
    for tag in ['E','I','R','D','T']:pieces[tag]=np.concatenate([m,a[tag]],axis=-1)
    for tag in ['E','R','T']:pieces['P'+tag]=np.concatenate([p,a[tag]],axis=-1)
    pt=list(prepare(u,None))
    for tag,d in pieces.items():
        for pid,tr,te in pt:
            w,gap=fit(d[tr],y[tr])
            q=logp(d[te],w)
            results.append(dict(window=name,upper=hi,person=pid,method=tag,n=len(te),
                   gap=gap,nats=q[np.arange(len(q)),y[te]].mean(),accuracy=tie_score(q,y[te]).mean()))
    return pd.DataFrame(results)

def main(base):
    global val,u,next_m,power
    out=ROOT/'results/S246';out.mkdir(exist_ok=True)
    pri=base/'s246';pri.mkdir(exist_ok=True)
    u=streamed(trials(base))[0].reset_index(names='native')
    h=history(u)
    val=features(base,u)
    a=proportion(u,val);a.to_csv(pri/'fractions.csv',index=False)
    np.savez_compressed(pri/'components.npz',index=u.native,windows=PHASES,bands=BANDS,keys=KINDS,components=val)
    f=a.groupby(['window','upper','group'])[KINDS].mean()
    f.to_csv(out/'fractions.csv')
    with np.load(base/'s245/classifiers.npz')as t:
        np.testing.assert_equal(t['index'],u.native.values)
        qa=t['sensors'];extra=t['extra'];power=t['power']
    next_m={}
    for name in PHASES:
        k=ORDER.index(name);gen=columns(h,qa[:,:,k],extra[:,:,k],power[0,:,k])
        next(gen);next_m[k]=next(gen)
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork'))as pool:
        parts=list(pool.map(study,[(i,j)for i in range(len(PHASES))for j in range(2)]))
    h=pd.concat(parts,ignore_index=True);h.to_csv(pri/'people.csv',index=False)
    s=h.groupby(['window','upper','method']).agg(people=('n','size'),n=('n','sum'),accuracy=('accuracy','mean'),
                                 nats=('nats','mean'),max_gap=('gap','max'))
    s.to_csv(out/'summary.csv')
    tests=[]
    for name,x in h.groupby('window'):
        p=x.pivot(index='person',columns=['upper','method'],values='nats')
        tests.append(corrected({str(hi)+' '+left+'-'+right:p[hi,left]-p[hi,right] for _,hi in BANDS
                       for left,right in [('E','M'),('I','M'),('R','M'),('D','M'),('E','I'),('T','R')]}).assign(window=name))
    z=pd.concat(tests);v=z[z.window=='pre']
    v.to_csv(out/'tests.csv',index=False)
    z[z.window!='pre'].to_csv(out/'secondary.csv',index=False)
    print(f.loc['pre'].round(4).to_string())
    print(s.loc['pre'].nats.unstack().round(6).to_string())
    print(v[['test','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
