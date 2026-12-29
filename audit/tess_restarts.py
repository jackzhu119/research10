"""S608 d1: distinguish interrupted launches from complete feedback runs."""
import zipfile
import re
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from tess_gdf import audit_trace,log_fields,Parts,CHECK,BASE,ROOT,tab,save,FS,physical,signals
from tess_features import data,record,SEVEN,norm_windows
from tess_trace import lookup

DIR=BASE/'s608extra'


def split(t,c):
    boundaries=np.flatnonzero(c==32766)
    assert c[0]==c[-1]==32766 and len(boundaries)in (2,3)
    last=boundaries[-2]
    assert len(c[last:])==102
    assert (c[last+1:-1].reshape(-1,5)[:,:2]==[1000,768]).all()
    return last


def main():
    w=data(1)
    DIR.mkdir(exist_ok=True)
    f=CHECK/'audit1_raw.csv'
    if not f.exists():w.to_csv(f,index=False)
    w=pd.read_csv(f)
    w['extra_cue']=0;w['extra_terminal']=0;w['clock_supported']=False
    w['anchor_event']=0;w['start_ordinal']=0;w['extra_start']=0
    w['cut_cue']=0;w['joint_clock']=''
    recover=[]
    with zipfile.ZipFile(Parts(1))as z:
        names=set(z.namelist())
        for a,r in w[w.kind=='online'].iterrows():
            if r.aligned==1 and r.trace_markers==1 and abs(r.clock_delta)<=1.1 and r.cue_dmin>=FS:continue
            m,x,n,t,c=record(1,int(r.j))
            name=z.infolist()[int(r.j)].filename
            assert m['sha256']==r.sha256 and m['ordered']
            i=split(t,c)
            log,p,how=lookup(None,names,name[:-4])
            assert log is not None and p is not None
            report,y=audit_trace(t[i:],c[i:],z.read(p),z.read(log))
            assert report['aligned']==1 and report['cue']==20 and report['left']==10
            assert report['trace_markers']==1 and report['trace_header']==1
            rel=round(float(r.clock-r.gdf_time),3)
            assert -1.1<=rel<r.seconds
            assert r.gdf_time-1.1<=r.clock<=r.gdf_time+t[i]/FS+1.1
            # Two filenames identify the initial launch rather than the complete
            # segment. The log has the timestamp of the completed run.
            dt=(datetime.strptime(log[-21:-4],'%Y_%m_%d_%H%M%S')-
                datetime.strptime(name[-21:-4],'%Y_%m_%d_%H%M%S')).total_seconds()
            assert r.gdf_time-1.1<=r.clock+dt<=r.gdf_time+t[i]/FS+1.1
            for k,v in report.items():w.loc[a,k]=v
            save(CHECK/'d1'/(r.code+'.npz'),**y)
            w.loc[a,'anchor_event']=int(t[i])
            w.loc[a,'start_ordinal']=int(i)
            w.loc[a,'clock_supported']=True
            w.loc[a,'joint_clock']=how
            w.loc[a,'cut_cue']=int(np.sum(y['execution']-y['cue']<FS))
            recover.append(dict(name=r.code,link=how,init_starts=int((c[:i]==32766).sum()),
                     refix=(t[i]/FS)-rel-dt,header_offset=rel,filename_offset=dt,
                     clock_disagreement=float(report['trace_dt']),cut=int(w.loc[a,'cut_cue'])))
            if i==0:continue
            prior=c[:i]
            cues=np.isin(prior,[769,770]);starts=np.isin(prior,[7691,7701])
            stops=np.isin(prior,[7692,7693,7702,7703,7694,7704])
            trials=prior[cues]
            assert len(trials)==starts.sum()==stops.sum()+1
            np.testing.assert_array_equal(trials,prior[starts]//10)
            assert (t[:i][starts]+FS<=t[i]).all()
            v=physical(x,n,SEVEN)
            raw,fs=signals(v,FS)
            def windows(ix):
                s=t[:i][ix,None]+np.arange(FS)
                return norm_windows(raw[:,s].transpose(1,0,2))
            save(DIR/(r.code+'_signals.npz'),cue=windows(cues),execution=windows(starts))
            save(DIR/(r.code+'_truth.npz'),y=trials-769,end_count=stops.sum())
            w.loc[a,'extra_cue']=len(trials);w.loc[a,'extra_terminal']=sum(stops)
            w.loc[a,'extra_start']=sum(starts)
    pd.DataFrame(recover).to_csv(DIR/'links.csv',index=False)
    o=w[w.kind=='online'].sort_values(['person','gdf_time'])
    gaps=o.gdf_time-o.groupby('person').gdf_time.shift()-o.groupby('person').seconds.shift()
    assert gaps.dropna().min()>=0 and o.trace_markers.eq(1).all()
    info=dict(online=len(o),released_cues=int(o.cue.sum()+o.extra_cue.sum()),
       complete=int(o.cue.sum()),all_terminals=int(o.result_events.sum()+o.extra_terminal.sum()),
       relaunch=int(o.extra_cue.gt(0).sum()),earlier=int(o.extra_cue.sum()),
       earlier_ended=int(o.extra_terminal.sum()),earlier_unfinished=int(o.extra_cue.sum()-o.extra_terminal.sum()),
       short_cue=int(o.cut_cue.sum()),clock_within_file=int(o.clock_delta.abs().gt(1.1).sum()),
       min_gap=float(gaps.min()),max_trace_difference=float(o.trace_dt.max()),relinked=sum(q['link']!='exact'for q in recover))
    print(info,flush=True)
    assert info['complete']==9120 and info['released_cues']==9165
    tab(608,'restarts1',[info])
    w.to_csv(CHECK/'audit1.csv',index=False)


if __name__=='__main__':main()
