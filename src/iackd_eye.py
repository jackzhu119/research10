"""S227. Calibrate only polarity on congruent practice runs. Score held runs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from iackd_factors import features,cohorts,tests,estimates,KEY,ROOT,EYE

FIELDS=['screen','congruent','incongruent','palm','palm_incongruent','common','tsv','common_minus_tsv','opposite','opposite_runs',
        'sign','sign_incongruent','sign_opposite','palm_sign','wrong_color','same_color']
COUNTS=['calibration','n','n_inc','n_common','n_opposite','runs','runs_inc','runs_opposite','flat']
def auc(y,x):
    y=np.asarray(y);x=np.asarray(x)
    if len(y)!=len(x) or not np.isfinite(x).all() or not np.isin(y,[-1,1]).all():raise ValueError('binary AUC')
    pos=y==1;n=pos.sum();m=len(y)-n
    if min(n,m)==0:return np.nan
    return (rankdata(x)[pos].sum()-n*(n+1)/2)/(m*n)

def supported(g):
    cal=g[(g.run==1)&(g.dc==1)]
    return set(cal.ds)=={-1,1} and set(cal.hand)=={'left','right'}

def calibrated(g,measure):
    cal=g[(g.run==1)&(g.dc==1)]
    te=g[g.run!=1].copy()
    if not supported(g):raise ValueError('Calibration unsupported')
    if not np.isfinite(g[measure]).all():raise ArithmeticError('Nonfinite')
    d=cal.groupby('ds')[measure].mean()
    polarity=np.sign(d.loc[1]-d.loc[-1])
    te['amp']=te[measure]*polarity
    te['vote']=np.sign(te.amp)
    te['polarity']=polarity
    return te,len(cal)

def evaluate(g,measure):
    u,n=calibrated(g,measure)
    r=[]
    for k,d in u.groupby(['hand','run']):
        def score(z,key='ds'):return auc(z[key],z.amp)
        z=d[d.target.notna()]
        r.append(dict(screen=score(d),palm=score(d,'action'),congruent=score(d[d.dc==1]),incongruent=score(d[d.dc==-1]),
              palm_incongruent=score(d[d.dc==-1],'action'),common=score(z),tsv=score(z,'target'),
              opposite_runs=score(d[d.target==-d.ds]),flat=int(d.amp.nunique()==1),same_color=score(d[d.dc==d.color]),
              wrong_color=score(d[d.dc==-d.color])))
    a=pd.DataFrame(r)
    same=a.common.notna()&a.tsv.notna()
    a.loc[~same,['common','tsv']]=np.nan
    inc=u[u.dc==-1];opp=u[u.target==-u.ds]
    def sign(z,key='ds'):return .5+.5*(z.vote*z[key]).mean()
    return dict(calibration=n,n=len(u),n_inc=len(inc),n_common=u.target.notna().sum(),n_opposite=len(opp),
         runs=len(a),runs_inc=a.incongruent.count(),runs_opposite=a.opposite_runs.count(),flat=a.flat.sum(),
         polarity=u.polarity.iloc[0],**a.drop(columns='flat').mean().to_dict(),common_minus_tsv=(a.common-a.tsv).mean(),
         opposite=auc(opp.ds,opp.amp),sign=sign(u),sign_incongruent=sign(inc),sign_opposite=sign(opp),palm_sign=sign(u,'action'))

def main(base):
    private=base/'s227';private.mkdir(exist_ok=True);out=ROOT/'results/S227';out.mkdir(exist_ok=True)
    x=features(base)
    x.to_csv(private/'features.csv',index=False)
    rows=[];counts=[]
    for cohort,d in cohorts(base,x):
        counts.append(dict(cohort=cohort,n=len(d),eye=d.eye.sum(),early=d.early.sum(),beta=d.beta.sum(),hit=d.r_hit.sum()))
        for name,k in [('prepare','eye'),('early','early')]:
            for sensor in EYE:
                for pid,g in d[d[k]].groupby('person'):
                    if not supported(g):
                        if cohort!='raw_frame':raise ValueError('primary missing calibration')
                        continue
                    rows.append(dict(cohort=cohort,window=name,sensor=sensor,person=pid,**evaluate(g,sensor+'_'+name)))
    t=pd.DataFrame(rows);t.to_csv(private/'people.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'coverage.csv',index=False)
    z=estimates(t.groupby(['cohort','window','sensor']),FIELDS,COUNTS)
    z.to_csv(out/'estimates.csv',index=False)
    b=t[(t.cohort=='clock')&(t.window=='prepare')&(t.sensor=='HEOG')]
    w=tests(b,dict(incongruent_screen=b.incongruent-.5,opposite_screen=b.opposite-.5,screen_minus_table=b.common_minus_tsv))
    w.to_csv(out/'tests.csv',index=False)
    print(z[z['keys'].str.endswith('prepare.HEOG')][['keys','schedule','people','n','n_opposite','flat','screen','congruent',
            'incongruent','palm','tsv','opposite','sign']].round(4).to_string(index=False))
    print(w.round(5).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
