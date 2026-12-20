"""S49. Complete joint moves on empirical sites and new semi-synthetic placements."""
from pathlib import Path
import sys,gc
from dataclasses import replace
import pandas as pd
import numpy as np
from inverse_projection import score,project,orient,agree,unit,edges,cosines,ORIENTATIONS
from wide_data import materialize,plans,streams,stg_blocks,split,template,ROOT,LABELS
from wide_inverse import localize
from joint_search import Joint
from stats_common import describe

def planted_case(index):
    rng=np.random.default_rng(490000+index)
    size=(2,4,6)[index%3]
    shared=(index//3)%2==0
    mode='H' if (index//6)%2==0 else 'own'
    sites=rng.choice(62,size if shared else 2*size,replace=False)
    a=rng.choice([-1,1],size=size)
    w=np.zeros((2,62))
    w[0,sites[:size]]=a
    if shared:w[1,sites]=a*rng.permutation(np.tile([-1,1],size//2))
    else:w[1,sites[size:]]=rng.choice([-1,1],size=size)
    assert w[0]@w[1]==0
    return dict(problem=index,support=size,shared=shared,ref=mode),w

def generate_block(b,run,w,mode):
    # The cell deadline is the end of the available recording, never the generated event.
    history=[np.empty((0,2)) for _ in range(4)]
    xs=[];stops=[];terminal=[]
    for j,step in enumerate(b.steps):
        y=b.command[j]-1
        z=step@w.T
        end=len(z)
        if b.run[j]>1 and b.run[j]<=run:
            a=np.stack([v.mean(0) for v in history])
            s=np.stack([(v*v).mean(0) for v in history])
            idx=np.array([[0,1],[2,3] if mode=='own' else [0,1]])
            select=(idx,np.array([0,1])[:,None])
            mu=a[select].mean(1)
            sd=np.sqrt(s[select].mean(1)-mu**2)
            path=((z-mu)/sd).cumsum(0)
            cross=np.where(abs(path).max(1)>=28.62)[0]
            if len(cross):end=int(cross[0])+1
            if b.run[j]==run:
                terminal.append(path[end-1])
                stops.append(end<len(z))
        xs.append(step[:end])
        history[y]=np.concatenate([history[y],z[:end]])[-750:]
    # True outcomes are deliberately not used in the generating process.
    synthetic=replace(b,n=np.array([len(x) for x in xs]),actual=np.zeros_like(b.actual),steps=xs)
    return synthetic,np.array(stops),np.array(terminal)

def simulate(blocks,run,w,mode):
    records=[];early=[];terminal=[]
    for original in blocks:
        b,stopped,pos=generate_block(original,run,w,mode)
        records.append(b);early.append(stopped);terminal.append(pos)
    data=materialize(records,run,mode)
    data.design.early=np.concatenate(early)
    actual=np.concatenate(terminal)
    np.testing.assert_allclose(project(data.design,w),actual,rtol=1e-6,atol=1e-6)
    targets=edges(actual)
    return data,targets

def simulation(base,jobs,dest):
    a,b=split()
    tr=list(stg_blocks(base,a))
    te=[item for item in stg_blocks(base,b) if item.visit==1]
    assert len(tr)==168 and len(te)==82
    logs=[];planted=[]
    for i in range(36):
        key,true=planted_case(i)
        mode=key['ref']
        cal,_=simulate(tr,2,true,mode)
        problem=Joint(cal.design,jobs)
        w,trace=problem.solve_joint()
        loss=problem.loss(w)
        np.testing.assert_allclose(loss,score(cal.design,w),atol=1e-9)
        pattern=unit(w)
        T=orient(project(cal.design,w),cal.request,cal.design.early)[0]
        c=cosines(w,true)
        perms=np.array([((r.T@pattern)*unit(true)).sum() for r in ORIENTATIONS])
        oracle=ORIENTATIONS[perms==perms.max()]
        exact=any(np.array_equal(r.T@w,true) for r in oracle)
        for name,z in [('planted',true),('estimated',oracle[0].T@w)]:
            for axis,vector in zip('xy',z):
                planted.append(dict(**key,model=name,axis=axis,**dict(zip(LABELS,vector.astype(int)))))
        info=dict(calibration=sum(cal.design.early),usable_blocks=sum(np.bincount(cal.design.block[cal.design.early],minlength=len(tr))>1),
                   cosine=c.mean(),worst=c.min(),exact=bool(exact),cost=loss,true_cost=score(cal.design,true),
                   active_sites=sum((w!=0).any(0)),moves=len([r for r in trace if r['selected'] and not r['terminal']]))
        del problem,cal
        test,labels=simulate(te,3,true,mode)
        m=test.design.early
        v=project(test.design,w)
        logs.append(dict(**key,**info,test=sum(m),test_cost=score(test.design,w),test_true_cost=score(test.design,true),
                         aligned=100*agree(v,labels,oracle)[m].mean(),prompt=100*agree(v,labels,T)[m].mean()))
        del test
        gc.collect()
        if (i+1)%6==0:print('simulations completed',i+1,flush=True)
    data=pd.DataFrame(logs)
    data.to_csv(dest/'planted.csv',index=False)
    pd.DataFrame(planted).to_csv(dest/'placements.csv',index=False)
    print(data.groupby(['support','shared'])[['cosine','exact','aligned','prompt']].mean().round(4).to_string())

def prior_vector(key):
    q=pd.read_csv(ROOT/'results/S48/weights.csv')
    select=q[(q.method=='Signed')&(q.dataset==key['dataset'])&(q.task==key['task'])&(q.split==key['split'])]
    selected=select[select.orientation==0]
    x=selected.sort_values('source_axis')
    assert len(x)==2
    return np.sign(x[LABELS].values).astype(np.int64)

def empirical(base,jobs,dest):
    logs=[];certificates=[];locations=[];coefficients=[];performance=[]
    for key,tr,te,ref,_ in plans():
        cal=materialize(streams(base,key,tr),2,ref)
        problem=Joint(cal.design,jobs)
        prior=prior_vector(key)
        prior_loss=problem.loss(prior)
        opt=problem.options(prior)
        w,trace=problem.solve_joint()
        c=problem.certify(w)
        np.testing.assert_allclose(score(cal.design,w),c['measured'],atol=1e-8)
        T=orient(project(cal.design,w),cal.request,cal.design.early)[0]
        prev_names=orient(project(cal.design,prior),cal.request,cal.design.early)[0]
        certificates.append(dict(**key,prior_cost=prior_loss,best_x=opt[0][0],best_y=opt[1][0],best_joint=opt[2][0],
                                 **c,orientations=len(T)))
        logs.extend([dict(**key,**q) for q in trace])
        expected=template(key['task'])
        loc,vec=localize(unit(w),T,expected)
        for rec in loc:
            row=w.T@T[rec['orientation']]
            target=0 if rec['axis']=='x' else 1
            locations.append(dict(**key,**rec,exact=np.array_equal(row[:,target],expected[target])))
        coefficients.extend([dict(**key,**r) for r in vec])
        del problem,cal
        test=materialize(streams(base,key,te),3,ref)
        y=test.actual;goal=test.request
        z=project(test.design,w);old=project(test.design,prior)
        for metric,label,mask in [('reached',y,y>0),('misses',y,(y>0)&(y!=goal)),('goal_on_miss',goal,(y>0)&(y!=goal))]:
            r=pd.DataFrame({'proposed':agree(z,label,T)[mask]*100,'previous':agree(old,label,prev_names)[mask]*100})
            r=r.groupby(test.person[mask]).mean()
            performance.append(dict(**key,metric=metric,support=sum(mask),new=r.proposed.mean(),old=r.previous.mean(),
                        test_cost=score(test.design,w),**describe(r.proposed-r.previous)))
        del test
        gc.collect()
    for fname,x in [('trace',logs),('checks',certificates),('locations',locations),('weights',coefficients),('agreement',performance)]:
        pd.DataFrame(x).to_csv(dest/(fname+'.csv'),index=False)
    print(pd.DataFrame(certificates)[['dataset','task','split','prior_cost','best_joint','measured','subspace_excess']].round(6).to_string(index=False))
    print(pd.DataFrame(performance).query('metric=="reached"')[['dataset','task','split','new','old','test_cost']].round(4).to_string(index=False))

if __name__=='__main__':
    base,dest=map(Path,sys.argv[1:3])
    jobs=int(sys.argv[3]) if len(sys.argv)>3 else 1
    dest.mkdir(exist_ok=True,parents=True)
    empirical(base,jobs,dest)
    simulation(base,jobs,dest)
