"""Native sampling and conservative software-order timing bounds."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from cmt_kinematic import KEY,ROOT,madflag
PUBLISHED=np.array([680.90,574.08,515.89]);RATES=np.array([95.1,86.6,76.1])
def meanbox(t,m):
    end=np.arange(len(t))+1+(m-1)//2
    start=np.maximum(end-m,0);end=end.clip(max=len(t))
    c=np.r_[0,np.cumsum(t)]
    return (c[end]-c[start])/(end-start)
def motion(t,x,y,go,endpoint):
    ms=(t-go)*1.e3
    m=max(1,int(np.round(.035/np.median(np.diff(t)))))
    vel=np.array([np.gradient(w,t) for w in (x,y)])
    sm=meanbox(np.linalg.norm(vel,axis=0),m)
    accel=np.array([np.gradient(meanbox(v,m),t)for v in vel])
    pa=meanbox(np.linalg.norm(accel,axis=0),m)
    scalar=meanbox(np.abs(np.gradient(sm,t)),m)
    sel=(ms>=30)&(ms<=1500)
    active=sel&(sm>max(5.,.05*sm[sel].max()))
    a=np.diff(np.r_[0,active.astype(int),0])
    i=np.where(a==1)[0];h=np.where(a==-1)[0]
    ok=i[ms[np.minimum(h,len(ms)-1)]-ms[i]>=40.]
    if not len(ok):return dict(width=m)
    j=ok[0];z=(ms>=ms[j])&(ms<=endpoint)
    if not z.any():return dict(width=m)
    return dict(width=m,pv=sm[z].max(),pa=pa[z].max(),a_scalar=scalar[z].max(),rt=ms[j],mt=endpoint-ms[j],
                pv_time=ms[np.where(z)[0][sm[z].argmax()]])
def worker(arg):
    base,pid,z=arg;rs=[]
    for k,g in z.groupby('block'):
        d=base/f'ms/CMT-Gaze{pid:02}'
        f,=d.rglob(f'*_run-{k:02}_samples.csv')
        b=pd.read_csv(f,usecols=['trial','Time_s','MouseX_cm','MouseY_cm'])
        assert b.notna().all().all()
        for (_,u),a in zip(b.groupby('trial'),g.itertuples(),strict=True):
            rs.append(dict(person=pid,block=k,trial=a.trial,**motion(u.Time_s.values,u.MouseX_cm.values,u.MouseY_cm.values,a.go,a.endpoint)))
    return pd.DataFrame(rs)
def byperson(x):
    h=x.groupby(['person','z'])[['endpoint','interval_go']].mean()
    lower=h.endpoint.unstack().values
    upper=lower+1000*h.interval_go.unstack().values
    return lower,upper
def exclusions(a):
    return (a.sum(axis=0)-a)/(len(a)-1)
def bound(g,sel):
    l,h=byperson(g)
    assert l.shape[1]==3 and np.all(h>=l)
    if sel:l,h=exclusions(l),exclusions(h)
    else:l,h=l.mean(0,keepdims=True),h.mean(0,keepdims=True)
    l,h=np.c_[l,l[:,2]-h[:,0]],np.c_[h,h[:,2]-l[:,0]]
    pub=np.r_[PUBLISHED,PUBLISHED[2]-PUBLISHED[0]]
    return dict(lo=l.min(0),hi=h.max(0),published=pub,compatible=((pub>=l-.01)&(pub<=h+.01)).sum(0),
             jointly=((pub>=l-.01)&(pub<=h+.01)).all(1).sum())
def main(base):
    path=base/'s253';path.mkdir(exist_ok=True)
    out=ROOT/'results/S253';out.mkdir(exist_ok=True)
    x=pd.read_csv(base/'s252/times.csv')
    with ProcessPoolExecutor(4)as pool:
        z=pd.concat(pool.map(worker,[(base,a,g) for a,g in x.groupby('person')]),ignore_index=True)
    a=x.drop(columns=['rt','mt','pv','pa','mad','a_scalar','pv_time','valid_k']).merge(z,on=KEY,validate='1:1')
    a['valid_k']=a.pv.notna()&a.pa.notna()&(a.mt>0)
    a['mad']=a.groupby(['person','y'])[['pv','pa']].transform(madflag).any(axis=1)
    assert len(x)==len(a)==12852
    a.to_csv(path/'native.csv',index=False)
    ind=(x.tag_go+x.GoTrigHW).abs()<1.e-6
    q=pd.DataFrame([dict(trials=len(x),time_tag_zero=ind.sum(),target_tag_zero=((x.tag_target+x.TargetTrigHW).abs()<1.e-6).sum(),
           zero_vote=(x.gaze[ind]==0).sum(),zero_blocks=x.loc[ind,KEY[:2]].drop_duplicates().shape[0],
           early_contact_after_last=((x.contact>x['last'])&x.success.eq(1)).sum(),
           late_contact_after_last=((x.contact>x['last'])&x.success.eq(0)).sum())])
    q.to_csv(out/'tags.csv',index=False)
    tests=[];means=[]
    for model,s in [('native',a),('interpolated',x)]:
        for group,include in [('all',s.person>0),('primary',s.primary),('primary_mad',s.primary&s.valid_k&~s.mad)]:
            for status,sel in [('endpoint',s.person>0),('contact',s.contact.notna()),('success',s.success==1)]:
                z=s[include&sel]
                for excl in ([False,True]if group!='all'else [False]):
                    v=bound(z,excl);tests.extend(pd.DataFrame(dict(model=model,group=group,status=status,
                        exclude_one=excl,variable=['low','medium','fast','fast-minus-low'],**v)).to_dict('records'))
                g=z.groupby(['person','z'])[['rt','mt','pv','pa','a_scalar','pv_time','endpoint','success']].mean()
                c=g.groupby('z').mean();c['sd']=g.endpoint.groupby('z').std()
                c['n']=z.groupby('z').size();c['valid']=z.groupby('z').valid_k.sum()
                means.append(c.assign(model=model,status=status,group=group).reset_index())
    v=pd.DataFrame(tests);v.to_csv(out/'brackets.csv',index=False)
    print(v[(v.model=='native')&(v.group=='primary')&v.exclude_one].round(3).to_string(index=False))
    h=pd.concat(means,ignore_index=True)
    print(h[(h.model=='native')&(h.group=='primary')].round(4).to_string(index=False))
    h.to_csv(out/'kinematic.csv',index=False)
    f=x[x.primary].groupby(['person','z']).success.mean().unstack().values*100
    r=exclusions(f)
    q=pd.DataFrame(dict(adherent=f.mean(0),min32=r.min(0),max32=r.max(0),published=RATES,
           compatible32=(np.abs(r-RATES)<=.050001).sum(0),joint32=(np.abs(r-RATES)<=.050001).all(1).sum()))
    print(q.to_string(index=False));q.to_csv(out/'success.csv',index=False)
    a.groupby('width').valid_k.agg(['size','sum']).to_csv(out/'native_grid.csv')
if __name__=='__main__':main(Path(sys.argv[1]))
