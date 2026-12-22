"""S223. Same-session contrasts at the maximum feasible effective sample size."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from balance_projection import design,project,reversal
from eye_physiology import LEVELS,ROIS
from multisite_source import sha
from stats_common import describe,holm

MEASURES=['R','symmetric','A','combined','regional','regional_sym','vs_alpha','vs_upper']
def outcomes(v):
    np.testing.assert_array_equal(v['levels'],LEVELS);np.testing.assert_array_equal(v['rois'],ROIS)
    def band(lo,hi):
        power=np.sum(abs(v['spectrum'].astype(complex)[...,lo-8:hi-7])**2,axis=-1)
        if (power[:,:,:6]<=0).any():raise ValueError('non-positive band power')
        return np.diff(np.log(power[:,:,:6]),axis=-1)[...,0]
    b=band(13,30);old=v['beta']
    np.testing.assert_allclose(b[:,:,0],old,rtol=0,atol=1e-6)
    r=-old[:,6];a=old[:,1:4].mean(1)
    sym=-b[:,6,1];out=-b[:,6,2:6].mean(1)
    alpha=-band(8,12)[:,6,0];upper=-band(35,44)[:,6,0]
    return np.column_stack([r,sym,a,a+r,r-out,sym-out,r-alpha,r-upper])
def paired(root):
    src=root/'s218';sig=root/'s217'
    eyes=pd.read_csv(src/'receipts.csv');rec=pd.read_csv(sig/'receipts.csv').set_index('file')
    pairs=eyes.pivot(index=['person','day'],columns='task',values='strict')
    assert pairs.all(axis=1).sum()==43
    for i,x in pairs[pairs.all(axis=1)].groupby('person'):
        days=[];labels=[];modes=[];gaze=[];values=[]
        for (_,d) in x.index:
            for task,m in [('ME',1),('MI',-1)]:
                name=f'{task}-{i:02}-{d}.npz'
                assert sha(sig/name)==rec.loc[name,'sha256'] and sha(src/name)==eyes.set_index('file').loc[name,'sha256']
                with np.load(sig/name)as v,np.load(src/name)as g:
                    y=v['y']*2-1
                    np.testing.assert_array_equal(np.sort(y),np.repeat([-1,1],20))
                    z=g['value'];np.testing.assert_array_equal(g['windows'],['pre','active','post','last','second'])
                    geo=(z[:,[1,3,2],:2]-z[:,[0],:2]).reshape(40,6)
                    gaze.append(geo);days.extend([d]*40);modes.extend([m]*40);labels.extend(y)
                    values.append(2*m*y[:,None]*outcomes(v))
        yield i,np.asarray(days),np.asarray(labels),np.asarray(modes),np.concatenate(gaze),np.concatenate(values)
def calculations(root,dst):
    rows=[];audit=[]
    for i,d,y,m,g,q in paired(root):
        complete=np.isfinite(g).all(1);keep=np.ones(len(d),bool)
        data=dict(day=d,y=y,m=m,complete=complete,gaze=g,contrast=q)
        for method,ok,feat in [('uncorrected',keep,g[:,:0]),('complete',complete,g[:,:0]),
                              ('moments',complete,g),('absolute',complete,np.column_stack([g,abs(g)]))]:
            z=design(d[ok],y[ok],m[ok],feat[ok])
            w=project(z)
            if method=='uncorrected':np.testing.assert_allclose(w,1.,atol=1e-10)
            if len(w) and w.sum()>0:
                e=w.sum();w0=w/e
                np.testing.assert_allclose(w0@z,0,atol=1e-6,rtol=0)
                np.testing.assert_allclose((w0@w0)*e,1.,atol=1e-7)
                np.testing.assert_allclose(w0@m[ok],0.,atol=1e-8)
                if method=='moments':
                    np.testing.assert_allclose((w0*m[ok])@g[ok],0,atol=1e-6)
                for label,r in zip(MEASURES,q[ok].T):
                    effect=w0@r
                    sensitivity=reversal(z,r,w) if method=='moments' else np.nan
                    rows.append(dict(person=i,weights=method,measure=label,contrast=effect,
                          positive_reversal=sensitivity,eff=e,fraction=e/len(w)))
                data[method]=np.zeros(len(d));data[method][ok]=w0
            audit.append(dict(person=i,weights=method,eligible=int(ok.sum()),events=len(d),days=len(d)//80,
                   ess=float(w.sum()),max_residual=float(np.max(abs(w@z/w.sum()))) if w.sum() else np.nan))
        np.savez_compressed(dst/f'weights-{i:02}.npz',**data)
    return pd.DataFrame(rows),pd.DataFrame(audit)
def run(root,out):
    dst=root/'s223'
    for p in [dst,out]:p.mkdir(exist_ok=True,parents=True)
    t,s=calculations(root,dst)
    t.to_csv(dst/'estimates.csv',index=False);s.to_csv(dst/'support.csv',index=False)
    p=s.groupby('weights').agg(people=('person','size'),included=('ess',lambda x:int((x>0).sum())),events=('events','sum'),
        eligible=('eligible','sum'),ess=('ess','sum'),median_ess=('ess','median'),max_error=('max_residual','max'))
    p.to_csv(out/'balance.csv');print(p.round(5).to_string())
    summary=[]
    for (method,name),b in t.groupby(['weights','measure']):
        good=b[b.contrast>0].positive_reversal
        summary.append(dict(weights=method,measure=name,**describe(b.contrast),
            median_remaining=good.median() if good.notna().any() else np.nan,
            mean_remaining=good.mean(),impossible=int((good==0).sum()) if method=='moments' else np.nan))
    u=pd.DataFrame(summary);i=u.weights=='moments';assert i.sum()==8
    for col in ['p','sign_p']:u.loc[i,'holm_'+col]=holm(u.loc[i,col])
    u.to_csv(out/'effects.csv',index=False)
    print(u[i][['measure','n','estimate','lo','hi','positive','holm_p','holm_sign_p','median_remaining']].round(6).to_string(index=False))
    print(u.pivot(index='measure',columns='weights',values='estimate').round(5).to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
