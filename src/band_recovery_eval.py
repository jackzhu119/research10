"""S261. Frozen, signal-independent short-coordinate operators."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from cmt_seam import components,axes,ROOT,COLUMNS,PHASES
from band_recovery import solve,real,decompose,quadratic,square
from thapa_history import corrected

def evaluate(parts,upper):
    low,s,high=components(parts,upper)
    g=solve(500,2500,1000,14,upper)
    x=real(low+s+high);y=real(s)
    np.testing.assert_allclose(g.Q,np.eye(len(g.Q))-np.outer(real(axes(upper)[0]),real(axes(upper)[0])),atol=2e-12)
    v={k:(x@a.T,y@a.T)for k,a in g.operators().items()}
    return dict(decompose(x,y,v))
def collect(base,df):
    result=[]
    for pid,h in df[df.linked].groupby('person'):
        with np.load(base/f's258/c{pid:02}.npz')as c:
            np.testing.assert_array_equal(c['phases'],PHASES);np.testing.assert_array_equal(c['channels'],COLUMNS)
            np.testing.assert_array_equal(c['keys'],h.index)
            p=c['parts'];bad=c['rails']
        for upper in [32,100]:
            z=evaluate(p,upper)
            for j,phase in enumerate(PHASES):
                for k,ch in enumerate(COLUMNS):
                    for name,keep in [('all',np.ones(len(h),bool)),('no_rail',~bad[:,j,k])]:
                        if not keep.any():continue
                        info=dict(person=pid,primary=h.primary.iloc[0],upper=upper,phase=phase,channel=ch,scope=name,n=keep.sum())
                        for method,a in z.items():
                            r={key:np.nanmean(w[keep,j,k]) for key,w in a.items()}
                            r['zeros']=np.isnan(a['risk'][keep,j,k]).sum()
                            result.append(dict(**info,method=method,**r))
    return pd.DataFrame(result)
def main(base):
    out=ROOT/'results/S261';out.mkdir(exist_ok=True)
    d=base/'s261';d.mkdir(exist_ok=True)
    a=collect(base,pd.read_csv(base/'s254/paired.csv'))
    a.to_csv(d/'individual.csv',index=False)
    v=a[a.primary]
    gr=['upper','phase','channel','scope','method']
    w=v.groupby(gr).agg(people=('person','size'),trials=('n','sum'),zeros=('zeros','sum'),
         **{k:(k,'mean')for k in ['risk','unwanted','pure_loss','interference','distortion']})
    w.to_csv(out/'summary.csv')
    t=pd.read_csv(ROOT/'results/S258/summary.csv')
    r=t[t.cohort=='primary'].set_index(gr[:-1])
    for method,key in [('raw','raw'),('ramp','remove')]:
        u=w.xs(method,level='method')
        np.testing.assert_allclose(u.risk,r[key].reindex(u.index),atol=1.e-11)
    p=v[v.channel.eq('CAR')&v.scope.eq('all')];ch={}
    for (upper,phase),h in p.groupby(['upper','phase']):
        m=h.pivot(index='person',columns='method',values='risk')
        for key in ['ramp','white']:ch[f'{upper} {phase} {key}']=m[key]-m.difference
    z=corrected(ch);z.to_csv(out/'tests.csv',index=False)
    print(z[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(7).to_string(index=False))
    print(p.groupby(['upper','method'])[['risk','distortion','unwanted','pure_loss','interference']].mean().round(6).to_string())
    notes=[]
    for hi in [32,100]:
        g=solve(500,2500,1000,14,hi)
        for k,m in g.operators().items():
            q=g.G-m@g.G-g.G@m.T+m@g.V@m.T
            notes.append(dict(upper=hi,method=k,rows=len(m),total_roughness_radius=np.sqrt(np.linalg.eigvalsh(q)[-1]/500),
              spectral_norm=np.linalg.norm(m,2),trace_risk=np.trace(q)/500,band_total=np.trace(g.G)/500,
              white_gap=np.linalg.norm(g.M-g.U),gap_radius=np.sqrt(np.linalg.eigvalsh(g.gap_shape)[-1]/500)))
    pd.DataFrame(notes).to_csv(out/'geometry.csv',index=False)
if __name__=='__main__':main(Path(sys.argv[1]))
