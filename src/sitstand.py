"""S199 Decode SitStand BIDS markers and cross-check EEGLAB source, including timeouts."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from external_cues import sitstand
from stats_common import describe,holm

ROOT=Path(__file__).resolve().parents[1]
NAMES='F3 Fz F4 FC5 FC1 FC2 FC6 C3 Cz C4 CP5 CP1 CP2 CP6 P3 Pz P4'.split()

def verified(path,table):
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    key='/'.join(path.parts[-3:])
    if table.loc[key,'sha256']!=sha:raise ValueError('Unexpected input '+key)
    return path

def markers(df):
    s=sitstand(df);code=df.value.to_numpy();samples=df['sample'].to_numpy()
    starts=np.flatnonzero(code==201)
    if starts[0]!=0 or np.any(np.diff(samples)<=0):raise ValueError('Event chronology')
    for name,n in [('observe',202),('imagine',203),('rest',200)]:
        ix=np.flatnonzero(code==n);sid=np.searchsorted(starts,ix,side='right')-1
        if len(sid)!=len(set(sid)):raise ValueError('Duplicate state')
        s[name]=-1;s.loc[sid,name]=samples[ix]
    for row,ix in zip(s.itertuples(),np.split(code,starts[1:])):
        seq=[201,202]
        if row.action>0:
            seq+=[203,row.action]
            if row.online>0:seq+=[100+row.online]
            seq+=[200]
        elif row.phase!='offline':raise ValueError
        if list(ix)!=seq:raise ValueError('Unexpected labels')
    s['duration']=np.where(s.online>0,(s.output-s['sample'])/250,np.nan)
    s['elapsed']=np.where(s.action>0,(s.rest-s['sample'])/250,np.nan)
    s['observe_duration']=np.where(s.action>0,(s['sample']-s.observe)/250,np.nan)
    s['after']=np.where(s.online>0,(s.rest-s.output)/250,np.nan)
    s['foreperiod']=np.where(s.action>0,(s['sample']-s.imagine)/250,np.nan)
    s['motor']=np.where(s.action>0,s.action%2,-1)
    return s

def load(root,design,person):
    tag=f'sub-{person:03}';base=tag+'/eeg/'+tag+'_task-sitstand_'
    refs=pd.read_csv(ROOT/'catalog/source_SitStand_signals.csv').set_index('file')
    events=pd.read_csv(ROOT/'catalog/Designs_metadata.csv').query("dataset=='SitStand'").set_index('file')
    def data(suffix):return verified(root/'SitStand'/(base+suffix),refs)
    f=data('eeg.set')
    a=loadmat(f,simplify_cells=True,variable_names=['data','srate','event','pnts','trials','chanlocs','nbchan'])
    b=pd.read_table(verified(design/'SitStand'/(base+'events.tsv'),events))
    meta=json.loads(data('eeg.json').read_text())
    chans=pd.read_table(data('channels.tsv'))
    assert meta['SamplingFrequency']==a['srate']==250 and a['trials']==1
    assert a['data'].shape==(a['nbchan'],a['pnts']) and np.isfinite(a['data']).all()
    assert chans.name.tolist()==[e['labels'] for e in a['chanlocs']]==NAMES
    assert (chans.units=='uV').all() and (chans.type=='EEG').all()
    np.testing.assert_array_equal([int(e['type']) for e in a['event']],b.value)
    np.testing.assert_array_equal([e['latency']-1 for e in a['event']],b['sample'])
    assert b['sample'].max()<a['pnts']
    return a['data'],markers(b).assign(person=person),len(b)

def order(s):
    x=s[s.phase=='online'].sort_values(['person','posture','slot']).copy()
    assert (x.groupby(['person','posture']).motor.sum()==15).all()
    x['out']=x.online>0
    x['correct']=(x.online==x.action)
    x['wrong']=x.out&~x.correct
    x['wrong_type']=x.out&((x.online-1)//2!=x.posture)
    x['unresolved']=~x.out
    x['at_half']=x.correct+.5*x.unresolved
    x['best_case']=x.correct.astype(int)+x.unresolved.astype(int)
    x['prior']=.5+.5*np.where(x.slot%2==0,1.,-1.)*(2*x.motor-1)
    # Audit with preceding TRUE cue, no access to past performance.
    x['switch']=np.where(x.slot==0,.5,(x.motor.shift()!=x.motor).astype(float))
    previous=x.groupby(['person','posture']).motor.cumsum()-x.motor
    x['quota']=.5+.5*np.sign((15-previous)/(30-x.slot)-.5)*(2*x.motor-1)
    x['by15']=np.where(x.out,x.duration,x.elapsed)
    return x

def summarize(s,dest):
    x=order(s)
    by=x.groupby('posture')
    cols=['correct','out','wrong','wrong_type','unresolved','at_half','best_case','prior','switch','quota','by15']
    view=by[cols].mean().join(by.size().rename('attempts'))
    view['observed']=by.out.sum()
    view['emitted_only']=by.correct.sum()/by.out.sum()
    view['reported_success']=[.9469,.9656]
    per=x.groupby(['posture','person'])
    view['se_all']=per.correct.mean().groupby('posture').sem()
    view['reported_seconds']=[4.70,4.77]
    view['detected_seconds']=per.duration.mean().groupby('posture').mean()
    view['se_seconds']=per.duration.mean().groupby('posture').sem()
    view.to_csv(dest/'outcomes.csv')
    x.groupby(['posture','motor']).agg(attempts=('out','size'),emitted=('out','sum'),
         matched=('correct','sum'),missing=('unresolved','sum'),detected_s=('duration','mean'),
         time_s=('by15','mean')).to_csv(dest/'classes.csv')
    x.groupby(['posture','out'])[['duration','elapsed','foreperiod','observe_duration','after']].agg(
         ['min','max','mean','count']).to_csv(dest/'timing.csv')
    steps=s[s.action>0].copy();steps['rounded_s']=steps.observe_duration.round().astype(int)
    steps.groupby(['phase','rounded_s']).agg(people=('person','nunique'),events=('person','size'),
        min_s=('observe_duration','min'),max_s=('observe_duration','max')).to_csv(dest/'stages.csv')
    effects=[]
    for k,g in by:
        mu=g.groupby(['person','motor']).unresolved.mean().unstack()
        effects.append(dict(posture=k,contrast='missing_motor_minus_idle',**describe(mu[1]-mu[0])))
    effects=pd.DataFrame(effects)
    for c in ['p','sign_p']:effects['holm_'+c]=holm(effects[c])
    effects.to_csv(dest/'contrasts.csv',index=False)
    # The planned delay contrast requires both correct and incorrect markers.
    if x.wrong.any():
        print(x[x.out].groupby('correct').duration.mean())
    else:print('No mis-matched outputs to estimate a latency contrast.')
    print(view.T.round(5).to_string())

def main(root,design,log,dest):
    for p in [log,dest]:p.mkdir(parents=True,exist_ok=True)
    data=[];refs=[]
    for i in range(1,33):
        a,x,n=load(root,design,i)
        refs.append(dict(person=i,events=n,samples=a.shape[1],array_sha256=hashlib.sha256(a.tobytes()).hexdigest()))
        data.append(x)
    rec=pd.DataFrame(refs);assert rec.array_sha256.is_unique
    s=pd.concat(data,ignore_index=True)
    assert len(s)==7680 and (s.action<0).sum()==1
    rec.to_csv(log/'checks.csv',index=False);s.to_csv(log/'markers.csv',index=False)
    pd.DataFrame([dict(recordings=len(rec),channels=len(NAMES),samples=rec.samples.sum(),verified_events=rec.events.sum(),
                     unique_arrays=rec.array_sha256.nunique(),attempts=len(s),missing_action=(s.action<0).sum())]).to_csv(dest/'integrity.csv',index=False)
    summarize(s,dest)
if __name__=='__main__':main(*map(Path,sys.argv[1:5]))
