"""Raw software samples. Do not equate an output command with sensory onset."""
from pathlib import Path
import sys,re
import numpy as np,pandas as pd
from scipy.ndimage import uniform_filter1d
from concurrent.futures import ProcessPoolExecutor
from cmt_schedule import ROOT
KEY=['person','block','trial']
COLS=['trial','sample_index','Time_s','MouseX_cm','MouseY_cm','StimX_cm','StimY_cm','RightX','RightY','LeftX','LeftY',
    'PupilAreaLeft_mm2','PupilAreaRight_mm2','EyeTimeTag','EEGTrigger','CircleColor']
GRID=np.arange(-2600,1601,5)
def avg(x):
    return uniform_filter1d(x,35,axis=-1,mode='nearest')
def onset(tm,sm):
    eligible=(tm>=30)&(tm<=1500)
    if not eligible.any():return None
    threshold=max(5.,.05*sm[eligible].max())
    good=(sm>threshold)&eligible
    a=np.diff(np.r_[0,good.astype(int),0])
    i=np.where(a==1)[0];h=np.where(a==-1)[0]
    v=i[h-i>=40]
    return v[0] if len(v)else None
def velocity(t,u,x,y,endpoint):
    good=np.isfinite(x+y)
    if good.sum()<3 or np.any(np.diff(t)<=0):return {},None
    tt=(t[good]-u)*1000
    grid=np.arange(np.ceil(tt[0]),np.floor(tt[-1])+1,dtype=int)
    if len(grid)<35:return {},None
    xy=np.array([np.interp(grid,tt,w[good]) for w in (x,y)])
    v=np.gradient(xy,.001,axis=1)
    sm=avg(np.linalg.norm(v,axis=0))
    acc=avg(np.linalg.norm(np.gradient(avg(v),.001,axis=1),axis=0))
    tan=avg(np.abs(np.gradient(sm,.001)))
    first=onset(grid,sm)
    col=np.array([np.interp(GRID,grid,h,left=np.nan,right=np.nan) for h in (*xy,sm,acc)])
    if first is None:return {},col
    r=dict(detected=1,rt=grid[first],mt=endpoint-grid[first])
    ix=np.flatnonzero((grid>=grid[first])&(grid<=endpoint))
    if len(ix):
        r.update(pv=sm[ix].max(),pa=acc[ix].max(),a_scalar=tan[ix].max(),
              pv_time=grid[ix[sm[ix].argmax()]],pa_time=grid[ix[acc[ix].argmax()]])
    return r,col

def meaneyes(eye):
    n=np.isfinite(eye).sum(axis=0)
    return np.divide(np.nansum(eye,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)
def med(x,mask):
    a=x[mask&np.isfinite(x)]
    return np.median(a) if len(a)else np.nan
def sign(x):
    return int(np.sign(x)) if np.isfinite(x) else 0
def markertimes(tt,v,a,b):
    # Use only the trial-local logged markers. Missing is kept as such.
    p=np.flatnonzero(v==a);q=np.flatnonzero(v==b)
    return (p[0],q[0]) if len(p)==1 and len(q)==1 and p[0]<q[0] else None
def trial(z,a):
    (trial,k,t,x,y,sx,sy,rx,ry,lx,ly,pl,pr,tag,code,color)=z
    assert np.array_equal(k,np.arange(1,len(k)+1))
    ii=markertimes(t,code,a.TargetTrigCode,a.GoTrigCode)
    h=np.diff(t)
    sentinel=(np.abs([rx,lx])==32767)|(np.abs([ry,ly])==32767)
    pup=np.array([pr,pl])
    e=np.stack([rx,lx]);r=meaneyes(e);ec=meaneyes(np.where(sentinel,np.nan,e))
    record=dict(person=a.person,block=a.block,trial=a.trial,n=len(k),markers=(code!=0).sum(),
      sentinel=sentinel.sum(),with_missing=(sentinel&np.isnan(pup)).sum(),raw_miss=np.isnan(e).sum(),
      eye_double_missing=np.isnan(ec).sum(),mouse_miss=np.isnan(x+y).sum(),time_back=(h<=0).sum(),min_dt=h.min(),
      mean_dt=h.mean(),max_dt=h.max(),tag_back=(np.diff(tag)<0).sum(),green=(color==2).any(),
      matched=ii is not None,detected=0,gaze=0,clean=0,hand=0,early=0)
    grid=np.full((7,len(GRID)),np.nan,dtype='f')
    if ii is None:return record,grid
    p,q=ii
    target,go=t[p],t[q]
    base=(t>=target-.5)&(t<target)&~np.isfinite(sx)
    earlier=(t>=target-1)&(t<target-.5)&~np.isfinite(sx)
    prev=(t>=go-.5)&(t<go)&np.isfinite(sx)
    late=(t>=go+.3)&(t<go+.5)
    touch=(a.ContactRel-go)*1000
    end=touch if np.isfinite(touch)else (t[-1]-go)*1000
    g=np.flatnonzero(color==2)
    d=med(r,prev)-med(r,base);cl=med(ec,prev)-med(ec,base)
    dh=med(x,late)-med(x,base);de=med(r,base)-med(r,earlier)
    record.update(gaze=sign(d),clean=sign(cl),hand=sign(dh),early=sign(de),dx=d,dx2=cl,hx=dh,ex=de,
       gaze_pre=med(r,base),gaze_preview=med(r,prev),stim=sign(med(sx,prev)),dist=np.nanmax(np.abs(sx[prev]-med(sx,prev))) if prev.any()else np.nan,
       target=target,go=go,loop_interval=go-target,loop_minus_hw=go-target-a.preview,
       tag_target=tag[p]-a.TargetTrigHW,tag_go=tag[q]-a.GoTrigHW,tag_software_gap=(tag[q]-tag[p])-(go-target),
       first_green=(t[g[0]]-go)*1000 if len(g) else np.nan,
       green_delay=(t[g[0]]-a.ContactRel)*1000 if len(g) else np.nan,
       contact=touch,endpoint=end,last=(t[-1]-go)*1000,
       samples_base=base.sum(),samples_preview=prev.sum(),samples_late=late.sum(),
       first_target_index=p+1,first_go_index=q+1,interval_target=t[p]-t[p-1],interval_go=t[q]-t[q-1],
       nonempty_before=np.isfinite(sx[:p]).sum())
    if h.min()<=0:return record,grid
    extra,mat=velocity(t,go,x,y,end);record.update(extra)
    if mat is not None:grid[:4]=mat
    rel=(t-go)*1.e3
    j=np.searchsorted(rel,GRID,side='right')-1
    keep=(j>=0)&(GRID<=rel[-1])
    for m,w in enumerate((ec,sx,color)):
        grid[4+m,keep]=w[j[keep]]
    return record,grid

def worker(args):
    base,pid,sub=args
    d=base/'s252';data=[];logs=[]
    for j,g in sub.groupby('block'):
        pref=f'sub-{pid:02}'
        name=pref+f'_task-cmt_acq-block_run-{j:02}_samples.csv'
        path=base/f'ms/CMT-Gaze{pid:02}/sourcedata/cursor_and_eyetracking'/pref/'beh'/name
        b=pd.read_csv(path,usecols=COLS,na_values=['n/a'])[COLS].to_numpy(float).T
        trial_id=b[0]
        cuts=np.where(np.diff(trial_id)!=0)[0]+1
        assert np.array_equal(trial_id[np.r_[0,cuts]],g.trial)
        for z,a in zip(np.split(b,cuts,axis=1),g.itertuples(),strict=True):
            row,x=trial(z,a);data.append(row);logs.append(x)
    np.savez_compressed(d/f'trace{pid:02}.npz',grid=GRID,
        columns=['x_cm','y_cm','speed','acceleration','gaze','target','color'],values=np.stack(logs))
    return pd.DataFrame(data)
def madflag(x):
    ok=np.isfinite(x)
    med=x[ok].median()
    return ok&(np.abs(x-med)>3*1.4826*np.median(np.abs(x[ok]-med)))
def main(base,workers=4):
    d=base/'s252';d.mkdir(exist_ok=True)
    out=ROOT/'results/S252';out.mkdir(exist_ok=True)
    x=pd.read_csv(base/'s250/schedule.csv')
    with ProcessPoolExecutor(workers)as p:
        records=pd.concat(p.map(worker,[(base,pid,g)for pid,g in x.groupby('person')]),ignore_index=True)
    r=x.merge(records,on=KEY,validate='1:1')
    assert len(r)==12852 and np.array_equal(r[KEY],x[KEY])
    r['valid_k']=r.pv.notna()&r.pa.notna()&(r.mt>0)
    r['mad']=r.groupby(['person','y'])[['pv','pa']].transform(madflag).any(axis=1)
    r.to_csv(d/'times.csv',index=False)
    inv=dict(trials=len(r),rows=r.n.sum(),matched=r.matched.sum(),markers=r.markers.sum(),green=r.green.sum(),
        success=r.success.sum(),late=((r.success==0)&r.ContactRel.notna()).sum(),no_contact=r.ContactRel.isna().sum(),
        color_disagrees=(r.success!=r.green).sum(),stim_disagrees=(r.stim!=2*r.s-1).sum(),moving_preview=(r.dist>0).sum(),
        stimulus_before=r.nonempty_before.sum(),onsets=r.detected.sum(),valid_k=r.valid_k.sum(),mad_flags=r.mad.sum(),
        nonpositive_mt=(r.mt<=0).sum(),negative_green=(r.green_delay<0).sum(),outside_trace=(r.contact>r['last']).sum())
    for k in ['sentinel','with_missing','raw_miss','eye_double_missing','mouse_miss','time_back','tag_back']:inv[k]=r[k].sum()
    tab=pd.Series(inv).rename('count')
    print(tab.to_string());tab.to_csv(out/'observations.csv')
    t=r[['n','mean_dt','min_dt','max_dt','target','go','loop_minus_hw','tag_target','tag_go','tag_software_gap',
          'green_delay','interval_go','interval_target','dist','samples_base','samples_preview','samples_late']].describe(
          percentiles=[.01,.5,.99]).T
    print(t.round(6).to_string());t.to_csv(out/'timing.csv')
    results=[]
    for name,keep in [('all',np.ones(len(r),bool)),('primary',r.primary),('MAD',r.primary&~r.mad&r.valid_k)]:
        a=r[keep];g=a.groupby(['person','z'])
        v=g[['rt','mt','pv','pa','a_scalar','endpoint','contact','success','pv_time','pa_time']].mean()
        m=v.groupby('z').mean()
        m['people']=v.groupby('z').size();m['trials']=a.groupby('z').size()
        m['valid']=a.groupby('z').valid_k.sum()
        m['cohort']=name;results.append(m.reset_index())
    k=pd.concat(results,ignore_index=True)
    k.to_csv(out/'kinematics.csv',index=False);print(k.round(4).to_string(index=False))

if __name__=='__main__':main(Path(sys.argv[1]),*map(int,sys.argv[2:]))
