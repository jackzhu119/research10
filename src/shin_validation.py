"""S80. Independent physical test of zero and variance in live BCI2000 data."""
from pathlib import Path
import hashlib,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from shin_source import source,contents,parse,ROOT
from shin_signal import packets,montage,supported
from startup_moments import METHODS,Buffer,location_scale
from continuous_clock import signflip
from stats_common import describe,holm

def setup(d):
    p=d.params
    expected={'WindowLength':'0.5s','WindowFunction':'0','Detrend':'1','BinWidth':'5Hz','OutputType':'1',
      'ModelOrder':'16','FirstBinCenter':'0.5Hz','EvaluationsPerBin':'20','AlignChannels':'1','LPTimeConstant':'0',
      'MaxFeedbackDuration':'6s','UpdateTrigger':'(Feedback==0)'}
    for k,value in expected.items():
        if p[k][0]!=value:raise ValueError((k,p[k][0]))
    assert p['Classifier'][-8:]==['9','10.5Hz','1','1','7','10.5Hz','1','-1']
    assert p['BufferConditions']==['2','1','(Feedback)&&(TargetCode==1)','(Feedback)&&(TargetCode==2)']
    assert p['Adaptation'][:3]==['2','2','0']
    assert p['SourceChGain'][:17]==['16']+['1']*16
    assert p['SourceChOffset'][:17]==['16']+['0']*16
    assert p['SpatialFilter'][:2]==['10','3']
    filt=np.zeros((16,2))
    for i,j,w in np.array(p['SpatialFilter'][2:32],float).reshape(-1,3):
        filt[int(i)-1,[7,9].index(j)]=w
    np.testing.assert_array_equal(filt,montage())
    assert (d.end-d.begin<=47).all()

def settings(d):
    def seconds(k):
        v=d.params[k][0]
        assert v.endswith('s') and not v.endswith('ms')
        return float(v[:-1])
    return seconds('BufferLength'),seconds('FeedbackDuration')

def assess(d,x,m,speed):
    history=Buffer(m);out=[]
    for j,(y,a,q) in enumerate(zip(d.command,x,d.positions,strict=True)):
        if j:
            n=history.size()
            group='short' if np.any((n>0)&(n<m)) else ('full' if min(n)==m else 'one_full')
            states=history.mean()
            mu,sd=location_scale(states)
            u,v=supported(a,q)
            row=dict(group=group,steps=len(a),interior=len(v),available=0,negative_variance=int(np.any(~np.isfinite(sd))))
            if np.isfinite(sd).all() and len(v):
                estimates=(u[:,None]-mu)*speed/sd
                errors=v[:,None]-estimates
                gap=estimates[:,1]-estimates[:,0]
                row.update(available=len(v),numerator=errors[:,0]@gap,denominator=gap@gap,
                    under_one=np.sum(abs(errors[:,1])<1),sse=errors[:,1]@errors[:,1],
                    **dict(zip(METHODS,np.sum(abs(errors),axis=0),strict=True)))
            out.append(row)
        history.update(y,a)
    return pd.DataFrame(out)

def unit(job):
    p,key,raw,h=job
    if hashlib.sha256(raw).hexdigest()!=h:raise ValueError('Wrong file')
    d=parse(raw)
    setup(d)
    if p==7 and key=='NT24':
        assert len(d.edge)==13 and d.edge[-1]==-1 and d.end[-1]-d.begin[-1]==34
    else:assert len(d.edge)==24 and (d.edge>=0).all()
    bw,fb=settings(d)
    speed=2047.5*.128/fb
    x=packets(d.signal,d.begin,d.end)
    m=int(bw/.128)
    t=assess(d,x,m,speed)
    cfg=dict(person=p,phase='pilot' if p<=2 else 'held',factor=key[:2],setting=int(key[2:]),
             bw=bw,feedback_seconds=fb,m=m,velocity_unit=speed,events=len(x),open_trials=sum(d.edge<0),updates=sum(map(len,x)),
             zero_signal=sum((a==0).sum() for a in x))
    return t.assign(person=p,factor=key[:2],phase=cfg['phase'],setting=int(key[2:])),cfg

def jobs(path,only=None):
    ledger=pd.read_csv(ROOT/'results/S80/source/members.csv')
    live=ledger[ledger.dataset=='live'].set_index(['person','protocol'])
    for ds,p,key,b,crc in contents(path,only,'live'):
        row=live.loc[(p,key)]
        assert len(b)==row.bytes and f'{crc:08x}'==row.crc32
        yield p,key,b,row.sha256

def scores(t,cfg):
    cols=['numerator','denominator','under_one','sse','available','steps','interior','negative_variance',*METHODS]
    effects=[];summary=[]
    for phase,a in t.groupby('phase'):
        for factor,g in [('BW_CV',a[a.factor.isin(['BW','CV'])]),('NT',a[a.factor=='NT'])]:
            for z,q in g.groupby('group'):
                # NT is shown as a separate factor; never pooled with its BW overlaps.
                support=q.groupby('person')[cols].sum()
                d=support[support.available>0]
                names=dict(phase=phase,factor=factor,state=z)
                if not len(d):continue
                x=d[list(METHODS)].div(d.available,axis=0)
                ratio=d.numerator/d.denominator.replace(0,np.nan)
                summary.append(dict(**names,people=len(d),events=len(q),updates=sum(q.steps),interior=sum(q.interior),
                    estimate_steps=d.available.sum(),degenerate=sum(q.negative_variance),
                    within_one_pct=100*(d.under_one/d.available).mean(),rms=np.sqrt(d.sse/d.available).mean(),
                    correction_slope=ratio.mean(),slope_people=ratio.count(),**x.mean().to_dict()))
                if len(d)<2:continue
                for alt in [m for m in METHODS if m!='pending']:
                    diff=x[alt]-x.pending
                    primary=phase=='held' and factor=='BW_CV' and ((z=='short' and alt in ('ordinary','omitted','oldest'))
                                                                              or (z=='full' and alt=='always'))
                    effects.append(dict(**names,control=alt,primary=primary,exact=signflip(diff),**describe(diff)))
    e=pd.DataFrame(effects)
    e["holm"]=np.nan
    if e.primary.any():
        assert e.primary.sum()==4
        e.loc[e.primary,'holm']=holm(e.loc[e.primary,'exact'])
    config=cfg.groupby(['phase','factor','setting','bw','feedback_seconds','m','velocity_unit']).agg(
                   files=('person','size'),open_trials=('open_trials','sum'),events=('events','sum'),updates=('updates','sum'),zero_signal=('zero_signal','sum')).reset_index()
    return dict(setup=config,accuracy=pd.DataFrame(summary),changes=e)
def run(folder,dest,threads,phase='all'):
    path,_=source(folder)
    only=[1,2] if phase=='pilot' else None
    with ProcessPoolExecutor(max_workers=threads) as pool:records=list(pool.map(unit,jobs(path,only)))
    rows,cfg=zip(*records,strict=True)
    result=scores(pd.concat(rows,ignore_index=True),pd.DataFrame(cfg))
    dest.mkdir(exist_ok=True,parents=True)
    for k,v in result.items():v.to_csv(dest/(k+'.csv'),index=False)
    print(result['accuracy'].round(5).to_string(index=False))
    print(result['changes'].query("primary")[['state','control','n','estimate','lo','hi','positive','exact','holm']].round(6).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),*sys.argv[4:])
