"""S417. Exactly separate opportunity and rate in the matched calibration experiment."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab,ROOT
from calibration_match import run

OUT=BASE/'s417out'


def pairs(g):
    with np.load(OUT/(g+'.npz'))as a:
        H,source,test,keys=[a[k]for k in ('hit','source','recipient','keys')]
    n=len(source)
    if not np.isin(H,[0,1]).all():raise ValueError('Ties require an explicit coupling')
    blocks=[]
    for j,p in enumerate(source):
        v=H[:,test==p,:]
        self_=np.broadcast_to(v[j],v.shape)
        measures=[]
        for w in (self_,v):
            b=w[:,:,:1];joint=w[:,:,1:]
            measures.extend([np.broadcast_to(1-b,joint.shape),(1-b)*joint,b*(1-joint)])
        for s in (0,1):
            for t in (0,1):
                common=(self_[:,:,:1]==s)&(v[:,:,:1]==t)
                measures.extend([np.broadcast_to(common,v[:,:,1:].shape),
                   common*self_[:,:,1:],common*v[:,:,1:]])
        blocks.append(np.stack([m.mean(1)for m in measures],-1))
    return np.stack(blocks,1),keys[1:]


def mix(H):
    ii=np.arange(len(H))
    return H[~np.eye(len(ii),dtype=bool)].mean(0)


def components(a):
    e0,r0,h0,e1,r1,h1=a[:6]
    r=r0/e0;t=r1/e1
    u=h0/(1-e0);v=h1/(1-e1)
    e=(e0+e1)/2
    out=dict(own_error=e0,other_error=e1,own_rescue=r,other_rescue=t,own_harm=u,other_harm=v,
             own_gain=r0-h0,other_gain=r1-h1,own_net_per_error=(r0-h0)/e0,other_net_per_error=(r1-h1)/e1,
             diff_net_per_error=(r1-h1)/e1-(r0-h0)/e0,excess_gain=(r1-h1)-(r0-h0),
             opportunity=(e1-e0)*(r+t+u+v)/2,rate=e*(t-r)-(1-e)*(v-u),
             rescue_component=e*(t-r),harm_component=-(1-e)*(v-u))
    assert abs(out['excess_gain']-out['opportunity']-out['rate'])<1.e-10
    for tag,(f,x,y)in zip(['both_wrong','other_correct','own_correct','both_correct'],a[6:].reshape(4,3)):
        out[tag+'_mass']=f
        for key,val in [('own',x),('other',y),('difference',y-x)]:
            out[tag+'_'+key]=val/f if f>0 else np.nan
    assert abs(sum(out[c+'_mass']for c in ['both_wrong','other_correct','own_correct','both_correct'])-1)<1.e-10
    return out


def summary():
    rows=[]
    source={}
    for g in LCD:
        H,keys=pairs(g)
        theta=mix(H)
        leave=np.stack([mix(np.delete(np.delete(H,i,0),i,1))for i in range(len(H))])
        assert np.max(abs(theta-leave.mean(0)))<1.e-10
        source[g]=theta,leave
    prev=pd.read_csv(ROOT/'results/S414/match.csv')
    for group in [*LCD,'LCD']:
        devices=list(LCD)if group=='LCD'else [group]
        total=sum(len(source[g][1])for g in devices)
        full=sum(source[g][0]*len(source[g][1])/total for g in devices)
        for j,key in enumerate(keys):
            agg=components(full[j])
            V={f:0 for f in agg}
            for g in devices:
                mu,leave=source[g]
                n=len(leave)
                pseudo=[components(full[j]+(z-mu[j])*n/total)for z in leave[:,j]]
                for field in V:
                    vals=np.array([q[field]for q in pseudo])
                    V[field]+=(n-1)*vals.var()
            rec=prev[(prev.g==group)&(prev.stat=='accuracy')&(prev.method=='gain_'+key)]
            assert abs(agg['excess_gain']+rec.difference.item())<1e-9
            for c,estimate in agg.items():
                se=np.sqrt(V[c])
                rows.append(dict(g=group,model=key,people=total,metric=c,estimate=estimate,se=se,
                   low=estimate-1.96*se,high=estimate+1.96*se))
    tab(417,'decomposition',rows)
    print(pd.DataFrame(rows).query("g=='LCD' and model=='joint_empirical'").round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='summary':summary()
        else:run(cmd,retain=True)
