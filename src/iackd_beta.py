"""S228. Equal-weight 2x2 within-run contrasts for a run-blocked hand study."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from iackd_clock import paths
from iackd_factors import ROOT,cohorts,estimates,tests,KEY

REGIONS=['beta_central','beta_front','beta_parietal','beta_direct','mu_central']
SCORES={'A':{'A':1},'H':{'H':1},'R':{'R':1},'P':{'P':1},'minus_R':{'R':-1},
        'active_late':{'A':1,'R':-1},'active_pre':{'A':1,'P':-1},'active_hold':{'A':1,'H':-1}}
FIELDS=['hand_proj','screen','palm','color','ba','votes','right','left']
COUNTS=['runs','n','missing','unsupported_runs']
def hand_motion(base,d):
    timing=pd.read_csv(base/'s225/runs.csv')
    shift=timing[timing.half=='fit'].set_index(KEY).offset
    items=[]
    for k,x in d.groupby(KEY):
        p=paths(base/'phase',*k)[1]
        a=pd.read_csv(str(p)+'_leap.tsv',sep='\t',usecols=['time','x_mm'])
        def at(t):return np.interp(t+shift.loc[k],a.time,a.x_mm,left=np.nan,right=np.nan)
        v=at(x.touch);h=at(x.touch+1);r=at(x.touch+2)
        items.append(x[KEY+['event']].assign(start_mm=at(x.start),touch_mm=v,one_mm=h,two_mm=r,
              active=np.abs(v-at(x.start)),hold=np.abs(h-v),late=np.abs(r-h),after=np.abs(r-v),toward_center=abs(v)-abs(r)))
    return pd.concat(items,ignore_index=True)

def factor_average(g):
    t=g.groupby(['person','hand']).mean(numeric_only=True).reset_index()
    if not t.groupby('person').size().eq(2).all():raise ArithmeticError('missing hand')
    t['hand_proj']=t.mean_score*t.side
    t['ba']=.5+.5*t.sign_score*t.side
    t['votes']=.5+.5*t.sign_score
    t['right']=t.ba.where(t.side==1)
    t['left']=t.ba.where(t.side==-1)
    return t.groupby('person')[FIELDS].mean()

def factorial(d,label,roi):
    x=d.copy()
    x['score']=sum(k*x[roi+'_'+w]for w,k in SCORES[label].items())
    if not np.isfinite(x.score).all():raise ValueError('non-finite score')
    x['vote']=np.sign(x.score)
    a=x.groupby(KEY+['ds','dc']).agg(mean_score=('score','mean'),sign_score=('vote','mean'),n=('score','size'),
                     side=('side','first'),palm_s=('action','first')).reset_index()
    a['screen']=a.mean_score*a.ds
    a['palm']=a.mean_score*a.palm_s
    a['color']=a.mean_score*a.dc
    u=a.groupby(KEY).agg(n=('n','sum'),cells=('n','size'),side=('side','mean'),mean_score=('mean_score','mean'),
                  sign_score=('sign_score','mean'),screen=('screen','mean'),palm=('palm','mean'),color=('color','mean')).reset_index()
    z=u[u.cells==4];t=factor_average(z)
    t['runs']=z.groupby('person').size()
    t['n']=z.groupby('person').n.sum()
    t['unsupported_runs']=u.groupby('person').size()-t.runs
    t['missing']=d.groupby('person').size()-t.n
    return t.reset_index().assign(roi=roi,method=label)

def main(base):
    x=pd.read_csv(base/'s227/features.csv',float_precision='round_trip')
    out=ROOT/'results/S228';out.mkdir(exist_ok=True)
    private=base/'s228';private.mkdir(exist_ok=True)
    rows=[];kine=None
    for name,d in cohorts(base,x):
        b=d[d.beta&d.r_hit]
        if name=='clock':
            kine=hand_motion(base,b)
            kine.to_csv(private/'palm.csv',index=False)
        for roi in REGIONS:
            for method in SCORES:rows.append(factorial(b,method,roi).assign(cohort=name))
    t=pd.concat(rows,ignore_index=True)
    t.to_csv(private/'people.csv',index=False)
    z=estimates(t.groupby(['cohort','roi','method']),FIELDS,COUNTS);z.to_csv(out/'estimates.csv',index=False)
    primary=t[(t.cohort=='clock')&(t.roi=='beta_central')]
    q=primary[primary.method=='active_late'].set_index('person')
    a=primary.pivot(index='person',columns='method',values='ba')
    w=tests(q,dict(BA=q.ba-.5,vs_active=q.ba-a.A,vs_late=q.ba-a.minus_R,vs_pre=q.ba-a.active_pre,
                  hand=q.hand_proj,palm=q.palm,screen=q.screen))
    w.to_csv(out/'tests.csv',index=False)
    y=kine.groupby('person')[['active','hold','late','after','toward_center']].median()
    s=y.describe().T
    s['trials']=kine[s.index].count();s.to_csv(out/'posture.csv')
    print(z[z['keys'].str.startswith('clock.beta_central')&z.schedule.eq('all')][['keys','people','runs','n']+FIELDS].round(4).to_string(index=False))
    print(w[['test','n','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))
    print(s.round(1))
if __name__=='__main__':main(Path(sys.argv[1]))
