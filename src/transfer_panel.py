"""S400. LOSO SVM readout and a separately fitted five-group-by-four-group stack."""
import sys,itertools
import numpy as np
import pandas as pd
from first_order import BASE,tab
from held_appliance import pool,OUT as INPUT,data,fold_list
from noise_pretraining import features,newton,weights
from appliance_eeg import idx,interval,hit,bits,center,design,fit_logit

OUT=BASE/'s400scores'
MODES=['real','clock','disjoint','real_unscaled']


def lag(name,mode):
    frames,p,y,fold=pool(name)
    k=frames[0].k
    loc=OUT/(name+'-'+mode+'-lag.npz')
    if not loc.is_file():
        X=data(name,mode)[0].reshape(len(y),k,31,400)
        F=np.stack([features(v.transpose(0,2,1))[0]for v in X])
        np.savez_compressed(loc,F=F)
    with np.load(loc,allow_pickle=False)as a:F=a['F']
    w,_=weights(k)
    return {'empirical':F,'frozen':(F@w)[...,None]}


def check_views(name):
    frames,p,y,fold=pool(name)
    k=frames[0].k
    ids=np.asarray([f.digits for f in frames])-1
    slots=np.argsort(ids.reshape(len(y),10,k),axis=2)
    assert np.all(np.take_along_axis(ids.reshape(len(y),10,k),slots,axis=2)==np.arange(k))
    return design(slots,k),np.eye(k)[ids[:,0]]


def fit_joint(name,mode):
    keys=[mode]+(['clock','disjoint'] if mode=='real'else [])
    OUT.mkdir(exist_ok=True)
    F={key:lag(name,key)for key in keys}
    fr,p,y,fold=pool(name)
    K=fr[0].k
    positions,first=check_views(name)
    outputs={a:{}for a in keys}
    def record(key,ix,method,value):
        assert value.shape==(len(ix),K)
        if method not in outputs[key]:outputs[key][method]=np.full((len(y),K),np.nan)
        assert not np.isfinite(outputs[key][method][ix]).any()
        outputs[key][method][ix]=value
    for i in range(5):
        train=fold!=i
        tr=np.flatnonzero(train)
        test=np.flatnonzero(~train)
        stack=np.full((len(y),K),np.nan)
        for j in range(5):
            if j==i:continue
            label='g'+str(min(i,j))+str(max(i,j))
            with np.load(INPUT/(name+'-'+mode+'-'+label+'.npz'))as z:
                q=z['held_indices']
                assert np.array_equal(q,np.flatnonzero((fold==j)|(fold==i)))
                subset=fold[q]==j
                stack[q[subset]]=z['held'][subset]
        assert np.isfinite(stack[train]).all()and np.isnan(stack[test]).all()
        assert not set(p[tr])&set(p[test])
        e=center(stack[tr])[...,None]
        s=np.sqrt(np.mean(e*e));assert s>0
        e/=s;yt=y[tr]
        v=fit_logit(e,yt)
        o=fit_logit(positions[tr],yt)
        w=fit_logit(np.concatenate([e,positions[tr]],axis=2),yt)
        scales={};comb={};single={}
        for h,f in F[mode].items():
            scales[h]=np.sqrt(np.mean(f[tr]**2,axis=(0,1)))
            assert np.all(scales[h]>0)
            feat=f[tr]/scales[h]
            solver=fit_logit if h=='frozen'else newton
            single[h]=solver(feat,yt)
            comb[h]=solver(np.concatenate([e,feat],axis=2),yt)
        with np.load(INPUT/(name+'-'+mode+'-g'+str(i)+'.npz'))as z:
            assert np.array_equal(test,z['held_indices'])
            for key in keys:
                A=z['held'if key==mode else key]
                B=center(A)[...,None]/s
                record(key,test,'svm',A)
                record(key,test,'calibrated',B@v)
                record(key,test,'first',first[test])
                record(key,test,'order',positions[test]@o)
                t=B[...,0]*w[0]
                b=positions[test]@w[1:]
                record(key,test,'joint_order',b+t)
                record(key,test,'remove_order',t)
                record(key,test,'order_zero_eeg',b)
                for h,f in F[key].items():
                    signal=B[...,0]*comb[h][0]
                    a=f[test]/scales[h]
                    c=a@comb[h][1:]
                    record(key,test,h,a@single[h])
                    record(key,test,'joint_'+h,c+signal)
                    record(key,test,'remove_'+h,signal)
                    record(key,test,h+'_zero_eeg',c)
    for key,values in outputs.items():
        assert all(np.isfinite(x).all()for x in values.values())
        np.savez_compressed(OUT/('group-'+name+'-'+mode+'-'+key+'.npz'),**values)
        print(name,mode,'to',key,{u:round(hit(a,y).mean(),4)for u,a in values.items()
                                  if u in ['svm','first','order','joint_order','joint_empirical','empirical','frozen']},flush=True)


def loso(name,mode):
    OUT.mkdir(exist_ok=True)
    frames,p,y,fold=pool(name)
    k=frames[0].k
    keys=[mode]+(['clock','disjoint'] if mode=='real'else [])
    pred={key:np.full((len(y),k),np.nan)for key in keys}
    details=[]
    for tag,q in fold_list(name,p,fold):
        if mode=='real_unscaled' and tag.startswith('g'):continue
        with np.load(INPUT/(name+'-'+mode+'-'+tag+'.npz'))as a:
            assert len(set(p[q])&set(p[np.setdiff1d(np.arange(len(y)),q)]))==0
            assert np.array_equal(q,a['held_indices'])and a['train_n']==len(y)-len(q)
            details.append(dict(name=name,mode=mode,stage=tag[0],warn=a['tangent_warnings'].item(),
                                residual=a['residual'].item(),condition=a['condition'].item(),
                                fraction_sv=a['sv'].sum()/k/a['train_n'].item()))
            if tag.startswith('p'):
                for key in keys:pred[key][q]=a['held'if key==mode else key]
            elif tag=='full'and name=='LCD':
                np.savez_compressed(OUT/('transfer-BS-'+mode+'-'+mode+'.npz'),svm=a['transfer'])
    for key,a in pred.items():
        assert np.isfinite(a).all()
        np.savez_compressed(OUT/('loso-'+name+'-'+mode+'-'+key+'.npz'),svm=a)
    pd.DataFrame(details).to_csv(OUT/(name+'-'+mode+'-checks.csv'),index=False)


def summary():
    s=[];pairs=[];ctrl=[];details=[]
    data={}
    for p in sorted(OUT.glob('*.npz')):
        if p.name.endswith('-lag.npz'):continue
        split,name,train,test=p.stem.split('-')
        meta=dict(split=split,cohort=name,training=train,evaluation=test)
        fr,who,y,_=pool(name)
        idg=np.array([r.g for r in fr]);k=fr[0].k
        index=pd.DataFrame(dict(g=idg,person=who,y=y))
        with np.load(p)as z:
            H={m:hit(z[m],y)for m in z}
            B={m:bits(z[m],y)for m in z if m not in ('first','svm')}
        for stat,h in [('accuracy',H),('bits',B)]:
            if not h:continue
            r=pd.DataFrame(h)
            m=r.groupby([index.g,index.person]).mean()
            I=idx(name,m.index.get_level_values('g'),seed=400)
            for model in m:
                v=m[model].to_numpy()
                s.append(dict(**meta,stat=stat,model=model,people=len(v),blocks=len(fr),k=k,
                       micro=r[model].mean(),median=np.median(v),**interval(v,I)))
            for extra in ['order','frozen','empirical']:
                j='joint_'+extra
                if j not in m:continue
                for ref in ['svm','calibrated','remove_'+extra]:
                    if ref not in m:continue
                    v=(m[j]-m[ref]).to_numpy()
                    pairs.append(dict(**meta,stat=stat,model=j,reference=ref,positive=int((v>1e-10).sum()),
                            negative=int((v< -1e-10).sum()),**interval(v,I)))
            if stat=='accuracy':data[split,name,train,test]=m
    for (sp,c,tr,te),q in data.items():
        if te!='clock':continue
        cmp=tr if tr=='real' else 'disjoint'
        r=data[sp,c,cmp,'disjoint']
        assert r.index.equals(q.index)
        for key in r:
            u=(q[key]-r[key]).to_numpy()
            ctrl.append(dict(split=sp,cohort=c,training=tr,model=key,contrast='clock_minus_disjoint',
                        **interval(u,idx(c,q.index.get_level_values('g'),seed=400))))
    checks=pd.concat([pd.read_csv(p)for p in OUT.glob('*-checks.csv')])
    for (name,mode,stage),z in checks.groupby(['name','mode','stage']):
        details.append(dict(cohort=name,mode=mode,stage=stage,n=len(z),warnings=z.warn.sum(),
                   max_residual=z.residual.max(),max_condition=z.condition.max(),support_vectors=z.fraction_sv.mean()))
    for key,v in [('accuracy',s),('changes',pairs),('null_contrasts',ctrl),('diagnostics',details)]:tab(400,key,v)
    print(pd.DataFrame(s).query("model=='svm' and split!='group'")[['split','cohort','training','evaluation','estimate','ci025','ci975']].round(4).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    elif sys.argv[1]=='lag':
        OUT.mkdir(exist_ok=True)
        for m in MODES[:-1]:lag(sys.argv[2],m)
    else:
        for name in sys.argv[1:]:
            for mode in MODES:
                loso(name,mode)
                if mode!='real_unscaled':fit_joint(name,mode)
