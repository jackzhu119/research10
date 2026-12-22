"""Short-window estimates against a fixed, longer-context reference.
All Fourier coordinates use the real isometry Re(<x,y>); a single real
direction removes one degree of freedom, not a complete complex bin.
"""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from cmt_context import PHASES,COLUMNS,IX,Q,transform,ROOT
from thapa_history import corrected
def dot(a,b):
    return np.sum(a.real*b.real+a.imag*b.imag,axis=-1)
def norm(x):
    return dot(x,x)
def axes(upper):
    k=(2*IX<upper)
    r=np.arange(Q)-(Q-1)/2
    g=transform(r)[k];amp=np.sqrt(norm(g))
    u=g/amp;i=transform(np.roll(r,Q//2))[k]/amp
    np.testing.assert_allclose(abs(i),abs(u),atol=1e-13)
    return u,i,amp
def components(parts,upper):
    k=(2*IX<upper)
    a=parts[...,k].astype(complex)
    low=a[...,0,:];band=a[...,1,:]
    if upper==32:hi=a[...,2:,:].sum(-2)
    elif upper==100:band=band+a[...,2,:];hi=a[...,3,:]
    else:raise ValueError
    return low,band,hi
def metrics(parts,hann,stats,upper):
    low,band,hi=components(parts,upper)
    u,i,amp=axes(upper)
    x=low+band+hi
    dx=low+hi
    a,b,h,total=[dot(y,u)for y in (low,band,hi,x)]
    e=total[...,None]*u;mid=dot(x,i)[...,None]*i
    hann=hann[...,IX*2<upper].astype(complex)
    t=np.hanning(Q)
    v=dict(raw=norm(dx),remove=norm(dx-e),shift=norm(dx-mid),
       endpoint=norm(dx-stats[...,0,None]*amp*u),ols=norm(dx-stats[...,1,None]*amp*u),
       coherent=norm(hann/t.mean()-band),rms=norm(hann/np.sqrt(np.mean(t*t))-band),
       low_edge=a*a,high_edge=h*h,interference=2*a*h,lost=b*b,low_total=norm(low),high_total=norm(hi),
       observed=norm(x),target=norm(band),edge=norm(e),middle=norm(mid))
    v['gain']=v['raw']-v['remove']
    v['over_shift']=v['shift']-v['remove']
    den=v['observed']+v['target']
    good=den>0
    residual=np.abs(v['gain']-a*a-h*h-2*a*h+b*b)
    if np.any(residual>1.e-10*den+1.e-20):raise ValueError('conservation')
    rat=lambda val,scale:np.divide(val,scale,out=np.full_like(val,np.nan),where=scale>0)
    scaled={name:rat(value,den)for name,value in v.items()}
    scaled.update(share=rat(v['edge'],v['observed']),shift_share=rat(v['middle'],v['observed']),
         loss=rat(b*b,v['target']),strict_win=rat((v['gain']>0.).astype(float)*den,den))
    return scaled,good
def collect(base,d):
    results=[];quality=[]
    for pid,h in d[d.linked].groupby('person'):
        with np.load(base/f's258/c{pid:02}.npz')as c:
            np.testing.assert_array_equal(c['phases'],PHASES);np.testing.assert_array_equal(c['channels'],COLUMNS)
            np.testing.assert_array_equal(c['keys'],h.index)
            parts=c['parts'];hann=c['hann'];stats=c['stats'].astype(float);rails=c['rails']
            quality.append(dict(person=pid,trials=len(h),max_error=c['error'].item()))
        for upper in [32,100]:
            m,ok=metrics(parts,hann,stats,upper)
            for j,ph in enumerate(PHASES):
                for k,ch in enumerate(COLUMNS):
                    for variant,keep in [('all',np.ones(len(h),bool)),('no_rail',~rails[:,j,k])]:
                        if not keep.any():continue
                        res={name:np.nanmean(value[keep,j,k])for name,value in m.items()}
                        info=dict(person=pid,primary=h.primary.iloc[0],upper=upper,phase=ph,channel=ch,scope=variant,
                                n=keep.sum(),zeros=(~ok[keep,j,k]).sum(),rails=rails[keep,j,k].sum())
                        results.append(dict(**info,**res))
    return pd.DataFrame(results),pd.DataFrame(quality)
def main(base):
    out=ROOT/'results/S258';out.mkdir(exist_ok=True)
    folder=base/'s258analysis';folder.mkdir(exist_ok=True)
    r,q=collect(base,pd.read_csv(base/'s254/paired.csv'))
    r.to_csv(folder/'individual.csv',index=False);q.to_csv(folder/'errors.csv',index=False)
    pd.DataFrame([dict(people=len(q),trials=q.trials.sum(),maximum_absolute_error=q.max_error.max())]).to_csv(out/'conservation.csv',index=False)
    tests={}
    for (hi,ph),h in r[r.primary&r.channel.eq('CAR')&r.scope.eq('all')].groupby(['upper','phase']):
        u=h.set_index('person')
        for k in ['gain','over_shift']:tests[str(hi)+' '+ph+' '+k]=u[k]
    assert len(tests)==16
    t=corrected(tests);t.to_csv(out/'tests.csv',index=False)
    print(t[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
    rows=[]
    for k,h in [('primary',r[r.primary]),('all34',r)]:
        groups=h.groupby(['upper','phase','channel','scope'])
        a=groups[list(h.columns[h.columns.get_loc('raw'):])].mean()
        for name in ['n','zeros','rails']:a[name]=groups[name].sum()
        a['people']=groups.person.nunique()
        rows.append(a.assign(cohort=k).reset_index())
    v=pd.concat(rows,ignore_index=True)
    v.to_csv(out/'summary.csv',index=False)
    print(v[v.channel.eq('CAR')&v.scope.eq('all')&v.cohort.eq('primary')][['upper','phase','share','shift_share','loss',
          'raw','remove','endpoint','ols','coherent','rms','strict_win']].round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
