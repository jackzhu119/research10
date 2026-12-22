"""S254b. Independently retrieve the indicated block from all 306 behavioral clocks.
One match made with codes is contradicted by hardware timing.
"""
from pathlib import Path
import numpy as np,pandas as pd,sys
from scipy.optimize import linprog
from cmt_schedule import ROOT
def affine(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    x=x-x[0];y=y-y[0]
    # Optimize residual relative to nominal scale with normalized columns.
    sc=x[-1];z=x/sc
    mat=np.c_[z,np.ones(len(x))];u=np.vstack([mat,-mat]);b=np.r_[y-x,x-y]
    r=linprog([0.,0.,1.],A_ub=np.c_[u,-np.ones(len(u))],b_ub=b,bounds=[(None,None),(None,None),(0,None)],method='highs')
    if not r.success:raise ValueError(r.message)
    s,c,e=r.x
    if abs(np.max(abs(y-x-z*s-c))-e)>1e-5:raise ValueError('check minimax')
    return 1.+s/sc,e
def distances(keys,candidates,expected):
    err=abs(candidates-keys)
    avg=err.mean(1)
    best=np.delete(avg,expected).min()
    return dict(err=avg[expected],max=err[expected].max(),alt=best,
            top=avg[expected]<best,rank=1+(np.delete(avg,expected)<=avg[expected]).sum())
def evidence(t,g,x,person,block,slot):
    idx=(person-1)*9+(block-1)
    hw=x[['TargetTrigHW','GoTrigHW']].to_numpy().reshape(306,42,2)[:,slot,:]*1.e3
    sources={'go':(np.diff(g),np.diff(hw[:,:,1],axis=1)),
               'target':(np.diff(t),np.diff(hw[:,:,0],axis=1)),
               'preview':(g-t,hw[:,:,1]-hw[:,:,0]),
               'logged':(g-t,(x.go-x.target).to_numpy().reshape(306,42)[:,slot]*1000)}
    result={}
    for k,pair in sources.items():
        result.update({k+'_'+key:v for key,v in distances(*pair,idx).items()})
    rate,error=affine(hw[idx].ravel(),np.column_stack([t,g]).ravel())
    result.update(ppm=1.e6*(rate-1),affine_error=error)
    return result
def identify(df,x):
    p=df[df.coverage].copy()
    k=((p.person.diff()!=0)|(p.block.diff()!=0)|(p.trial.diff()!=1)|(p.segment.diff()!=0)).cumsum()
    rows=[];verified=np.zeros(len(df),bool)
    for _,a in p.groupby(k):
        person=a.person.iloc[0];block=a.block.iloc[0]
        if len(a)<2:v=dict(go_top=False)
        else:v=evidence(a.target.values,a.go.values,x,person,block,a.trial.values-1)
        rows.append(dict(person=person,block=block,n=len(a),start=a.trial.iloc[0],end=a.trial.iloc[-1],**v))
        if v['go_top']:verified[a.index]=True
    return verified,pd.DataFrame(rows)
def summary(v,out):
    info=[]
    for m,g in v.groupby('go_top'):
        for k in ['go','target','preview','logged']:
            info.append(dict(verified=m,metric=k,spans=len(g),trials=g.n.sum(),min_trials=g.n.min(),first=g[k+'_top'].sum(),
                 median_rank=g[k+'_rank'].median(),worst_rank=g[k+'_rank'].max(),median_mae=g[k+'_err'].median(),
                 largest_mae=g[k+'_err'].max(),worst=g[k+'_max'].max(),nearest_alternative=g[k+'_alt'].min(),
                 median_affine=g.affine_error.median(),max_affine=g.affine_error.max(),min_ppm=g.ppm.min(),max_ppm=g.ppm.max()))
    a=pd.DataFrame(info);print(a.round(6).to_string(index=False));a.to_csv(out/'independent_clock.csv',index=False)
def main(base):
    out=ROOT/'results/S254';d=base/'s254'
    df=pd.read_csv(d/'verified.csv')
    x=pd.read_csv(base/'s252/times.csv')
    assert np.array_equal(df[['person','block','trial','y']],x[['person','block','trial','y']])
    ok,q=identify(df,x)
    q.to_csv(d/'ranks.csv',index=False);df['linked']=ok;df.to_csv(d/'paired.csv',index=False)
    summary(q,out)
    print('command-only and independently linked',df.coverage.sum(),ok.sum())
if __name__=='__main__':main(Path(sys.argv[1]))
