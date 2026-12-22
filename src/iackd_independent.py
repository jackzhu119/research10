"""S231. Fit raw pulse times to first ball frame times, no derived input."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from iackd_clock import ROOT,KEY,FS
from affine_sequence import register,omit
from iackd_order import before

def relink(pulses,raw):
    """Only 14 edges and onset ticks. No labels, movement, EEG values or window selection."""
    g=pulses[pulses.code==14].groupby(KEY)
    links=[];rows=[]
    for k,t in raw.groupby(KEY):
        np.testing.assert_array_equal(t.trial,np.arange(len(t)))
        ticks=g.get_group(k).tick.to_numpy()
        x=ticks/FS;y=t.start.to_numpy()
        (f,(i,j)),(r,(a,b)),unique,used,total=register(x,y)
        assert i==-1
        p=omit(len(t),j)
        err=y[p]-(f.intercept+f.slope*x)
        if np.max(np.abs(err))>f.error+1e-8:raise ArithmeticError(k)
        args=dict(zip(KEY,k))
        rows.append(dict(**args,starts=len(y),edges=len(x),omitted=j,alternative_edge=a,alternative_behavior=b,
                error_ms=f.error*1000,runner_ms=r.error*1000,intercept=f.intercept,slope=f.slope,unique=unique,
                margin_ms=(r.error-f.error)*1000,ratio=r.error/f.error if f.error else np.inf,total=total,computed=used,
                one_frame=f.error<=1/60,challenger_frame=r.error<=1/60,witness=' '.join(map(str,f.witness))))
        if unique:
            links.append(pd.DataFrame(dict(**args,tick=ticks+54,trial=p,error_ms=1000*err,
                           uncorrected=before(y,(ticks+54)/FS),one_frame=f.error<=1/60)))
    return pd.concat(links,ignore_index=True),pd.DataFrame(rows)

def evaluate(z):
    s=z[z.event.notna()];l=s[s.target.notna()]
    ok=(l.target==l.rs)&(l.color==l.rc)
    return dict(raw_trials=len(z),pulses=z.tick.notna().sum(),tsv=len(s),labels=len(l),
          same_trial=(l.trial==l.uncorrected).sum(),same_conditions=ok.sum(),accidental=((l.trial!=l.uncorrected)&ok).sum(),
          wrong_direction=(l.target!=l.rs).sum(),wrong_color=(l.color!=l.rc).sum(),wrong_action=(l.target*l.color!=l.rs*l.rc).sum(),
          physical_derivative=z.segment.notna().sum(),inverse_same=(z.lm_trial==z.trial).sum(),
          inverse_conflict=(z.segment.notna()&z.lm_trial.ne(z.trial)).sum(),unique_new=(z.segment.isna()&z.tick.notna()).sum(),
          new_tsv=(s.segment.isna()).sum(),hits=z.r_hit.sum())

def main(base):
    private=base/'s231';private.mkdir(exist_ok=True);out=ROOT/'results/S231';out.mkdir(exist_ok=True)
    pulses=pd.read_csv(base/'s226/pulses.csv')
    raw=pd.read_csv(base/'s224/raw.csv',float_precision='round_trip')
    links,runs=relink(pulses,raw[KEY+['trial','start']])
    runs.to_csv(private/'runs.csv',index=False)
    links.to_csv(private/'timing.csv',index=False)
    events=pd.read_csv(base/'s224/events.csv')
    v=pd.read_csv(base/'s226/validated.csv')
    own=v[v.supported_14][KEY+['lm_trial','pred_tick','segment']].copy()
    own['tick']=np.rint(own.pred_tick).astype(int)+1
    tagged=links.merge(events,on=KEY+['tick'],how='left',validate='one_to_one')
    tagged=tagged.merge(own,on=KEY+['tick'],how='left',validate='one_to_one')
    z=raw.merge(tagged,on=KEY+['trial'],how='left',validate='one_to_one')
    z.to_csv(private/'mapping.csv',index=False)
    records=[]
    for nm,x in [('all',z),('first_person',z[z.person==1]),('others',z[z.person>1]),('one_frame',z[z.one_frame.eq(True)])]:
        records.append(dict(subset=nm,**evaluate(x)))
    t=pd.DataFrame(records)
    t.to_csv(out/'coverage.csv',index=False)
    rows=[]
    for scope,h in [('all',runs),('missing',runs[runs.omitted>=0]),('equal',runs[runs.omitted<0])]:
        rows.append(dict(scope=scope,sessions=len(h),edges=h.edges.sum(),starts=h.starts.sum(),unique=h.unique.sum(),one_frame=h.one_frame.sum(),
               challenger_frame=h.challenger_frame.sum(),max_error_ms=h.error_ms.max(),min_margin_ms=h.margin_ms.min(),
               min_runner_ms=h.runner_ms.min(),median_error_ms=h.error_ms.median(),min_ratio=h.ratio.min(),
               alternatives=h.total.sum(),evaluations=h.computed.sum()))
    c=pd.DataFrame(rows);c.to_csv(out/'stability.csv',index=False)
    s=z[z.target.notna()].copy()
    s['shift']=s.uncorrected-s.trial
    s['incorrect']=((s.target!=s.rs)|(s.color!=s.rc))
    s['slot']=s.trial%4+1
    s['duration_diff_ms']=1000*((s.touch-s.start)-(s.end-s.tick)/FS)
    s['step_s']=raw.groupby(KEY).start.diff()
    s['clocks_s']=s.start-s.tick/FS
    s.groupby(['slot','shift']).agg(count=('event','size'),errors=('incorrect','sum'),
             median_prior_gap=('step_s','median'),median_clock_offset=('clocks_s','median')).to_csv(out/'shifts.csv')
    print(c.round(4).to_string(index=False));print(t.to_string(index=False))
    print('timed events',tagged.event.notna().sum(),'physical inverses',len(own))
if __name__=='__main__':main(Path(sys.argv[1]))
