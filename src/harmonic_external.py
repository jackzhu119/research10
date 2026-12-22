"""S263. Fixed PhysioNet replay with selective harmonic protection."""
import sys,zipfile,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from harmonic_recovery import suite,injection,square
from recovery_external import SITES,views,nonoverlap,inventory,InMemory,edf,corrected,ROOT

def scores(x,fs):
    g,p,M=suite(fs);n=g.n
    v=x[...,g.l:g.l+n]
    y=x@g.B.T/np.sqrt(n)
    u={key:v@m.T/np.sqrt(n)for key,m in M.items()}
    z=u['raw'];den=square(z)+square(y)
    if np.any(den<=0):raise ArithmeticError('review zero windows')
    r2=square(np.diff(x,axis=-1))+(x[...,0]-x[...,-1])**2
    power={}
    for f in ['line50','line60']:
        signal=square(v@p[f].H)/n
        power[f+'_energy']=signal.mean(0)
        power[f+'_to_band']=signal.mean(0)/square(z).mean(0)
        power[f+'_median']=np.median(signal/square(z),axis=0)
    rows=[]
    orig=square(u['bridge']-y)
    for key,u0 in u.items():
        err=square(u0-y);loss=err/den
        change=u['bridge']-u0
        main=square(change)
        inter=2*np.sum(change*(u0-y),axis=-1)
        np.testing.assert_allclose(orig-err,main+inter,rtol=1.e-8,atol=1.e-8)
        items=dict(channel=SITES,n=len(v),method=key,risk=loss.mean(0),absolute=err.mean(0),
             band_energy=square(z).mean(0),benefit=((orig-err)/den).mean(0),
             response=(main/den).mean(0),mixed=(inter/den).mean(0),
             win=(orig>err).mean(0),rms_p95=np.sqrt(np.quantile(err,.95,axis=0)),
             rms_max=np.sqrt(err.max(0)),**power)
        if key in p:
            r=p[key].radius2(v,r2)
            if np.any(err>r+1.e-7):raise ArithmeticError('exceeds bound')
            items.update(radius2=r.mean(0))
        rows.append(pd.DataFrame(items))
    return pd.concat(rows,ignore_index=True)

def person(args):
    arc,pid,manifest=args
    rows=[]
    with zipfile.ZipFile(arc)as z:
        for j in range(1,15):
            name=f'S{pid:03}R{j:02}.edf'
            buf=z.read(f'files/S{pid:03}/'+name)
            if hashlib.sha256(buf).hexdigest()!=manifest[name]:raise IOError(name)
            x,names,cues,info=edf(InMemory(buf));fs=cues.fs
            group='rest'if j<3 else ('execution'if j%2 else 'imagery')
            d=scores(nonoverlap(views(x,names),5*fs//2),fs)
            rows.append(d.assign(phase=group,run=j,person=pid,fs=fs))
    return pd.concat(rows,ignore_index=True)

def finish(a,d):
    out=ROOT/'results/S263';out.mkdir(exist_ok=True)
    cols=['phase','channel','person','method']
    h=a.groupby(cols)
    k=['risk','benefit','response','mixed','win','absolute','rms_p95','band_energy',
       'line50_energy','line60_energy','radius2']
    power=['line50_to_band','line60_to_band','line50_median','line60_median']
    b=h[k].mean().join(h[power].median())
    b['max_rms']=h.rms_max.max();b['windows']=h.n.sum()
    b.reset_index().to_csv(d/'people.csv',index=False)
    r=b.groupby(['phase','channel','method'])
    v=r[k].mean().join(r[power].median())
    v['files_peak_rms_max']=r.max_rms.max()
    v['person_risk_max']=r.risk.max();v['person_risk_median']=r.risk.median()
    v['person_risk_p95']=r.risk.quantile(.95);v['windows']=r.windows.sum();v['people']=r.risk.size()
    v.to_csv(out/'scores.csv')
    ch={};cov=[]
    w=b.xs('CAR',level='channel')
    for phase,s in w.groupby('phase'):
        t=s.risk.unstack('method')
        assert len(t)==109
        for other in ['bridge','line50','difference','ols60']:
            ch[phase+' '+other+' line60']=t[other]-t.line60
        for method in ['line60','line50']:
            q=s.xs(method,level='method')
            for feature in power:
                rho=spearmanr(q[feature],q.benefit).statistic
                cov.append(dict(phase=phase,correction=method,feature=feature,spearman=rho))
    c=corrected(ch)
    assert len(c)==12
    c.to_csv(out/'tests.csv',index=False)
    pd.DataFrame(cov).to_csv(out/'diagnostic.csv',index=False)
    g=pd.DataFrame([a for fs in (128,160,1000)for f in (50,60,60.25)for a in injection(fs,f)])
    g.to_csv(out/'sinusoid.csv',index=False)
    print(v.xs('CAR',level='channel').risk.unstack('method').round(6).to_string())
    print(c[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(7).to_string(index=False))
    print(v.xs('CAR',level='channel').xs('line60',level='method').round(7).to_string())
    print(pd.DataFrame(cov).pivot(index=['phase','correction'],columns='feature',values='spearman').round(5))
def main(base,jobs,arc):
    d=base/'s263';d.mkdir(exist_ok=True)
    f=inventory(jobs)
    with ProcessPoolExecutor(4)as pool:
        a=pd.concat(pool.map(person,[(arc,i,f)for i in range(1,110)]),ignore_index=True)
    cols=['person','run','phase','channel','fs','n','method']
    old=pd.read_csv(base/'s262/physio.csv')
    common=['raw','bridge','difference','ramp']
    def matched(t):return t[t.method.isin(common)].set_index(cols).sort_index().risk
    assert len(matched(a))==1526*3*4
    pd.testing.assert_series_equal(matched(old),matched(a),atol=2.e-11,rtol=1.e-11)
    a.to_csv(d/'files.csv',index=False)
    finish(a,d)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
