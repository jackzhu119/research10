"""S466. Matched command decisions with an ordinary xDAWN base readout.
Explicit timing and hidden overlap are scored separately, never combined.
"""
import os,sys,gc
import numpy as np
import pandas as pd
from first_order import BASE,tab
from display_conventional import common,examples,fit_covariance,records,predict,DEVS,DEST as BASELINE
from independent_clock import OUT as CLOCK
from command_traces import load
from common_commands import aggregate,score
from appliance_eeg import fit_logit,bits,interval,idx
from five_codes import votes
from marker_inference import adjust
from terminal_observers import density
from composition_scores import sign_test
from rotation_decomposition import save
OUT=BASE/'s466out'

def supervised(a):
    X,_,_=examples(a,['real'])
    X=X['real'];y=a.label.astype(int).ravel()
    def run(group):
        key=OUT/'base'/(a.dev+'_'+''.join(map(str,sorted(group)))+'.npz')
        h=np.isin(a.fold,group)
        assert not set(a.people[h]) & set(a.people[~h])
        if not key.exists():
            tr=np.flatnonzero(np.repeat(~h,12));te=np.flatnonzero(np.repeat(h,12))
            z,_,audit=fit_covariance(X,y,tr,te)
            save(key,z=z,mask=h,**audit)
        with np.load(key)as q:
            np.testing.assert_array_equal(h,q['mask'])
            return h,q['z'],[float(q[x]) for x in ('max_score_diff','max_cov_diff','warnings')]
    evidence=np.full((5,len(y)//12,12),np.nan)
    quality=[]
    for i in range(5):
        for k in range(i,5):
            h,z,v=run(sorted({i,k}))
            for outer in {i,k}:
                dest=k if i==outer else i
                q=a.fold==dest
                assert np.isnan(evidence[outer,q]).all()
                evidence[outer,q]=z[q[h]]
            quality.append(dict(device=a.dev,first=i,second=k,holds=h.sum(),max_score_diff=v[0],
                                max_cov_diff=v[1],warnings=v[2]))
        print(a.dev,'completed held SVM',i,flush=True)
    assert np.isfinite(evidence).all()
    with np.load(BASELINE/(a.dev+'_task_evidence.npz'))as q:
        actual=evidence[a.fold,np.arange(len(a.fold))]
        np.testing.assert_allclose(actual,q['real'],rtol=0,atol=1e-8)
        np.testing.assert_array_equal(votes(actual),votes(q['real']))
    save(OUT/(a.dev+'_nested.npz'),E=evidence)
    pd.DataFrame(quality).to_csv(OUT/(a.dev+'_checks.csv'),index=False)

def intervals(a,dev):
    D=[];tag=[];roles=[]
    for p in range(2,22):
        with np.load(CLOCK/'clock'/(dev+'_%02d.npz'%p))as q:D.append(q['dt'])
        with np.load(CLOCK/'eval'/(dev+'_%02d.npz'%p))as q:
            tag.append(q['C']);roles.append(q['Y'])
    t=np.stack(D).reshape(-1,60)
    ip=np.random.default_rng([462,1 if dev=='PC'else 2]).random(t.shape).argsort(1)
    def exchange(x):return np.take_along_axis(x,ip,axis=1)
    code=exchange(np.stack(tag).reshape(-1,60))
    z=((np.arange(36)//6==code[:,:,None])|(np.arange(36)%6+6==code[:,:,None]))
    np.testing.assert_array_equal(z,a.membership)
    np.testing.assert_array_equal(exchange(np.stack(roles).reshape(-1,60)),a.Y)
    return exchange(t),ip%12==11

def raw(a,tr,te,D,is_end,mode=0):
    G=a.C[tr,0,:,1]
    h=score(G,a.Y[tr],a.C[te,mode],a.membership[te])
    if mode:return h
    output=[]
    for family in [~is_end,is_end]:
        ref=family[tr];enc=family[te]
        z=np.zeros(enc.shape)
        z[enc]=density(D[tr][ref],a.Y[tr][ref],D[te][enc])
        output.append(aggregate(a.membership[te],z))
    return np.concatenate([np.stack(output,axis=2),h],axis=2)

def pairwise(z):
    if z.ndim!=2 or z.shape[1]!=12:raise ValueError('expected 12 channels')
    x=(z[:,:6,None]+z[:,None,6:]).reshape(-1,36)
    out=x-x.mean(1,keepdims=True)
    np.testing.assert_array_equal(predict(out),votes(z))
    return out

def combine(a,k,E,D,is_end):
    h=a.fold
    test=h==k;tr=~test
    f=pairwise(E)
    q=np.full((len(h),36,4),np.nan)
    for i in np.unique(h[tr]):
        u=(h!=i)&tr
        assert set(a.people[u]).isdisjoint(a.people[~u])
        q[h==i]=raw(a,u,h==i,D,is_end)
    q[test]=raw(a,tr,test,D,is_end)
    Z=np.concatenate([q,f[:,:,None]],axis=2)
    scale=np.sqrt((Z[tr]**2).mean((0,1)))
    scale[scale==0]=1.
    z=Z/scale
    assert np.isfinite(z).all()
    stats=[]
    ans=dict(svm=f[test],uniform=np.zeros_like(f[test]))
    for name,cols in [('calibrated',[4]),('clock11',[0]),('clock12',[0,1]),('hidden',[2,3]),
       ('joint11',[0,4]),('joint12',[0,1,4]),('joint_hidden',[2,3,4])]:
        W=fit_logit(z[tr][:,:,cols],a.y[tr])
        ans[name]=z[test][:,:,cols]@W
        w=np.zeros(5);w[cols]=W
        stats.append(dict(device=a.name,fold=k,model=name,n=test.sum(),interior=w[0],stop=w[1],
             root=w[2],successor=w[3],svm=w[4]))
        if name.startswith('joint'):
            # Uniform marginalization of schedule-to-candidate assignments.
            vals=z[test][:,:,cols[:-1]]
            u=(vals@W[:-1]).mean(1,keepdims=True)
            ans[name+'_neutral']=z[test][:,:,4]*W[-1]+u
            if W[-1]>0:np.testing.assert_array_equal(predict(ans[name+'_neutral']),predict(f[test]))
        if name=='joint_hidden':
            for mode,label in [(1,'gaussian'),(2,'disjoint')]:
                alt=raw(a,tr,test,D,is_end,mode)/scale[2:4]
                ans['joint_'+label]=alt@W[:2]+z[test][:,:,4]*W[2]
    return ans,stats

def run(dev):
    a=load(dev)
    if not (OUT/(dev+'_nested.npz')).is_file():
        b=common(dev)
        np.testing.assert_array_equal(b.fold,a.fold)
        np.testing.assert_array_equal(b.y,a.y)
        supervised(b)
    with np.load(OUT/(dev+'_nested.npz'))as q:E=q['E']
    D,mask=intervals(a,dev)
    scores={};coefs=[]
    for k in range(5):
        p,c=combine(a,k,E[k],D,mask)
        coefs+=c
        for key,v in p.items():scores.setdefault(key,np.full((len(a.y),36),np.nan))[a.fold==k]=v
    with np.load(BASELINE/(dev+'_task.npz'))as q:
        np.testing.assert_array_equal(predict(scores['svm']),q['xd_real'])
    assert all(np.isfinite(v).all()for v in scores.values())
    save(OUT/(dev+'.npz'),**scores,person=a.people,y=a.y,fold=a.fold)
    pd.DataFrame(coefs).to_csv(OUT/(dev+'_coefs.csv'),index=False)
    print(dev,{k:round(float(predict(x)[np.arange(len(a.y)),a.y].mean()),4)for k,x in scores.items()},flush=True)

def report():
    scores=[];eff=[];checks=[];coefs=[];moves=[];main=[]
    for dev in DEVS:
        with np.load(OUT/(dev+'.npz'))as z:q=dict(z)
        who=q.pop('person');y=q.pop('y');h=q.pop('fold')
        checks.append(pd.read_csv(OUT/(dev+'_checks.csv')))
        coefs.append(pd.read_csv(OUT/(dev+'_coefs.csv')))
        prob={k:predict(x)for k,x in q.items()}
        hits=pd.DataFrame({k:x[np.arange(len(x)),y]for k,x in prob.items()})
        losses=pd.DataFrame({k:bits(x,y)for k,x in q.items()if k!='svm'})
        b=hits.groupby(who).mean();u=losses.groupby(who).mean()
        B=idx(dev,[0]*len(b),seed=466)
        meta=dict(device=dev,n=len(y),people=len(b))
        for key,v in b.items():
            scores.append(dict(**meta,model=key,hits=hits[key].sum(),ties=np.sum(prob[key].max(1)<1),
                 loss_bits=u[key].mean()if key in u else np.nan,**interval(v.to_numpy(),B)))
        for i,(l,r)in enumerate([('joint12','svm'),('joint_hidden','svm'),('joint11','svm'),
                    ('joint12','joint11'),('joint_gaussian','joint_disjoint'),('joint_hidden','joint_gaussian'),
                    ('joint_hidden_neutral','svm'),('joint12_neutral','svm'),('calibrated','svm')]):
            v=(b[l]-b[r]).to_numpy();pos,neg,p=sign_test(v)
            row=dict(**meta,left=l,right=r,pos=pos,neg=neg,p=p,**interval(v,B))
            if i<2:main.append(row)
            efbits=interval((u['calibrated'if r=='svm'else r]-u[l]).to_numpy(),B)
            row.update({'bits_saved_'+k:s for k,s in efbits.items()})
            eff.append(row)
            flips=np.any(prob[l]!=prob[r],axis=1)
            up=(hits[l]>hits[r]).to_numpy();down=(hits[l]<hits[r]).to_numpy()
            moves.append(dict(**meta,left=l,right=r,outcome_improvements=up.sum(),outcome_losses=down.sum(),
                              different_top=flips.sum(),other_changes=(flips &~up &~down).sum()))
    assert len(main)==4
    for r,t in zip(main,adjust([r['p']for r in main])):r['holm']=t
    for k,v in [('accuracy',scores),('effects',eff),('primary',main),('decisions',moves),
                   ('implementation',pd.concat(checks)),('weights',pd.concat(coefs))]:
        tab(466,k,v)
    print(pd.DataFrame(main).round(5).to_string(index=False))

if __name__=='__main__':
    for s in sys.argv[1:]:
        if s=='report':report()
        else:
            assert s in DEVS
            run(s);gc.collect()
