"""S418. Compare exact time averaging of score coordinates to finite rotations."""
import sys
from itertools import permutations
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab
from rotation_decomposition import HOME,OUT,KEYS
from held_appliance import pool
from transfer_panel import OUT as REF
from noise_pretraining import weights
from appliance_eeg import center,hit,idx,interval,bits


def data(g):
    files=[HOME/(g+'.npz')] if g in ('LCD','BS')else sorted(f for f in HOME.glob(g+'-*.npz')if not f.stem.startswith(g+'-00'))
    z=[];meta=[]
    for path in files:
        with np.load(path)as a:
            if not a.files:continue
            X=a['X']
            views=list(a['view'])
        with np.load(BASE/'s412features'/path.name)as b:
            ix=b['view']=='real'
            assert len(X)==ix.sum()
            m={k:b[k][ix]for k in ('first','last','evaluation_mask','person')}
            use=m['evaluation_mask']
            assert np.all(use>=0)
        z.append(X)
        meta.append(m)
    x=np.concatenate(z)
    a={key:np.concatenate([m[key]for m in meta])for key in meta[0]}
    y=a['evaluation_mask']
    n=len(y)
    assert n==dict(LCD=1796,BS=420,EP=192,SP=602)[g]
    people=a['person'].astype(str)
    tag=np.array([u[:2]for u in people]if g in ('LCD','BS')else[g]*n)
    return dict(zip(views,x.transpose(1,0,2,3,4))),people,tag,a['first'],a['last'],y


def pscore(records,g):
    inputs,people,device,first,last,Y=records
    w,v=weights(4 if g=='LCD'else 6)
    n=len(Y)
    u=np.arange(n)
    included=Y[u,first].astype(bool)
    rows=[]
    for view in ['real','shift','noise']:
        z=inputs[view]
        for kind,mask in [('full',[1,1,1,1]),('independent_origins',[1,0,0,0]),('common_origin',[1,1,0,0]),
             ('self',[1,0,1,0]),('cross',[0,1,0,1]),('edges',[0,0,1,1]),('circular_cross',[0,1,0,0]),
             ('truncated_cross',[0,0,0,1]),('truncated_self',[0,0,1,0]),('without_independent',[0,1,1,1])]:
            F=np.einsum('ndkl,d->nkl',z,np.array(mask))
            score=F@w
            r=np.isclose(score,score.max(1,keepdims=True),rtol=0,atol=1e-12)
            prob=r/r.sum(1,keepdims=True)
            rows.append(pd.DataFrame(dict(g=device,person=people,observed=included,view=view,part=kind,
                  first=prob[u,first],last=hit(F@v,last),covered=(prob*Y).sum(1),
                  first_chance=1/Y.shape[1],cover_chance=Y.mean(1),
                  active_margin=(center(score)*Y).sum(1)/Y.sum(1),first_margin=center(score)[u,first])))
        if view=='shift':
            # Analytic independent rotation has exactly washed out arbitrary origin choice.
            a,b=inputs['real'][:,0],z[:,0]
            # A poorly conditioned sensor Gram makes independent eigensolves
            # inaccurate. Require an independent SVD replay of every exception.
            err=abs(a-b).max((1,2))
            bad=err>1.e-7
            np.testing.assert_allclose(a[~bad],b[~bad],rtol=1.e-7,atol=1.e-7)
            for direction in (w,v):
                np.testing.assert_array_equal((a@direction).argmax(1),(b@direction).argmax(1))
            if bad.any():
                assert g=='SP'
                checked=pd.read_csv(OUT/'conditioning.csv')
                fails=checked[checked.legacy_error>1.e-7]
                assert len(fails)==bad.sum()and fails.agreed.all()and fails.svd_error.max()<1.e-7
                np.testing.assert_allclose(np.sort(err[bad]),np.sort(fails.legacy_error),
                                           rtol=1.e-8,atol=1.e-15)
    return pd.concat(rows,ignore_index=True)


def allocation(name,records):
    inputs,people,device,first,last,Y=records
    fr,p,y,fold=pool(name)
    assert np.array_equal(people,p)
    rows=[]
    with np.load(BASE/'s410out'/(name+'_params.npz'))as a:w=np.stack([a['empirical%d'%i]for i in fold])
    for view in ('real','clock'):
        with np.load(REF/('group-'+name+'-real-'+view+'.npz'))as a:
            e=center(a['svm'])*w[:,0,None]
            joint=a['joint_empirical']
        z=inputs[view]
        b=np.einsum('ndkl,nl->ndk',z,w[:,1:])
        np.testing.assert_allclose(e+b.sum(1),joint,atol=1e-6,rtol=1e-6)
        for stat,fn in [('accuracy',hit),('loss',bits)]:
            val=np.stack([fn(e+sum((b[:,j]for j in range(4)if i&(1<<j)),start=np.zeros_like(e)),y)for i in range(16)])
            inc=np.zeros((4,len(e)))
            for order in permutations(range(4)):
                old=0
                for j in order:
                    ns=old|(1<<j)
                    inc[j]+=val[ns]-val[old]
                    old=ns
            inc/=24
            np.testing.assert_allclose(inc.sum(0),val[15]-val[0],atol=1e-8,rtol=1e-8)
            h={u:t for u,t in zip(KEYS,inc)}
            h.update(eeg=val[0],both=val[15],gain=val[15]-val[0],independent=val[1],common=val[3],
                 self=val[5],cross=val[10],without_independent=val[14],gain_from_cross=val[15]-val[5])
            rows.append(pd.DataFrame(dict(g=device,person=people,view=view,stat=stat,**h)))
    return pd.concat(rows,ignore_index=True)


def run(g):
    OUT.mkdir(exist_ok=True)
    record=data(g)
    d=pscore(record,g)
    d.to_csv(OUT/(g+'.csv'),index=False)
    print(g,d[d.view=='real'].groupby(['part','person'])[['first','covered']].mean().groupby('part').mean().round(4).to_string(),flush=True)
    if g in ('LCD','BS'):
        r=allocation(g,record)
        r.to_csv(OUT/(g+'_stack.csv'),index=False)
        print(r[r.stat=='accuracy'].groupby(['view','person'])[list(KEYS)+['gain','eeg','self']].mean().groupby('view').mean().round(5).to_string(),flush=True)


def summary(groups):
    d=pd.concat([pd.read_csv(OUT/(g+'.csv'))for g in groups],ignore_index=True)
    j=pd.concat([pd.read_csv(OUT/(g+'_stack.csv'))for g in groups if g in ('LCD','BS')],ignore_index=True)
    out=[];stack=[];contrasts=[]
    for g in (list(LCD)if 'LCD'in groups else [])+groups:
        def sub(w):return w[w.g.isin(LCD)if g=='LCD'else w.g==g]
        for phase,v in [('all',sub(d)),('contains',sub(d)[sub(d).observed]),('excludes',sub(d)[~sub(d).observed])]:
            if phase!='all'and g in [*LCD,'LCD']:continue
            for (view,t),r in v.groupby(['view','part']):
                if phase!='all'and view!='real':continue
                fields=['first','last','covered','first_margin','active_margin']if phase=='all'else['first','covered']
                m=r.groupby(['g','person'])[fields].mean()
                I=idx(g,m.index.get_level_values('g'),seed=418)
                for field in fields:
                    out.append(dict(g=g,condition=phase,view=view,part=t,metric=field,people=len(m),n=len(r),
                        **interval(m[field].to_numpy(),I)))
        V=sub(d)
        for stat in ['first','covered','first_margin','active_margin']:
            a=V.pivot_table(index=['g','person'],columns=['view','part'],values=stat)
            ii=idx(g,a.index.get_level_values('g'),seed=418)
            for view in ['real','noise']:
                for part in ('full','common_origin','self','cross','circular_cross','without_independent'):
                    h=a[view,part]-a[view,'independent_origins']
                    contrasts.append(dict(g=g,view=view,part=part,reference='independent_origins',metric=stat,people=len(h),
                          **interval(h.to_numpy(),ii)))
        for (view,stat),h in sub(j).groupby(['view','stat']):
            a=h.drop(columns=['view','stat']).groupby(['g','person']).mean()
            ii=idx(g,a.index.get_level_values('g'),seed=418)
            for k in a:
                stack.append(dict(g=g,view=view,stat=stat,item=k,people=len(a),n=len(h),**interval(a[k].to_numpy(),ii)))
    tab(418,'profiles',out);tab(418,'changes',contrasts);tab(418,'assignment',stack)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:run(g)
