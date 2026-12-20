"""S50. Coverage of the true plane and exact ternary basis resolution."""
from pathlib import Path
import sys,gc
import numpy as np
import pandas as pd
from inverse_projection import ORIENTATIONS,project,score,orient,agree,unit,cosines
from wide_data import LABELS,ROOT,fer_blocks,stg_blocks,split
from joint_evaluation import simulate,planted_case
from joint_search import Joint
from plane import basis,contains

def draw(index):
    rng=np.random.default_rng(500000+index)
    size=(2,4,6,8)[index%4]
    sharing=('none','half','all')[(index//4)%3]
    overlap={'all':size,'half':size//2,'none':0}[sharing]
    mode='H' if (index//12)%2==0 else 'own'
    pos=rng.choice(62,size*2-overlap,replace=False)
    signs=rng.choice([-1,1],size=size)
    w=np.zeros((2,62),int)
    w[0,pos[:size]]=signs
    other=np.r_[pos[:overlap],pos[size:]]
    w[1,other]=signs*rng.permutation(np.tile([-1,1],size//2)) if overlap==size else rng.choice([-1,1],size=size)
    assert np.count_nonzero(w[0]*w[1])==overlap and np.linalg.matrix_rank(w)==2
    return dict(problem=index,support=size,shared=sharing,ref=mode),w

def archived(index):
    key,w=planted_case(index)
    old=pd.read_csv(ROOT/'results/S49/placements.csv')
    # Only use the unoriented span. No matching between the estimated rows and known rows is required.
    staged=old[(old.problem==index)&(old.model=='estimated')].sort_values('axis')[LABELS].values
    return key,w,staged.astype(int)

def true_names(w,true):
    c=np.array([((t.T@unit(w))*unit(true)).sum() for t in ORIENTATIONS])
    return ORIENTATIONS[c==c.max()]

def stats(cal,test,target,w,true):
    votes,_=orient(project(cal.design,w),cal.request,cal.design.early)
    align=true_names(w,true)
    z=project(test.design,w);use=test.design.early
    return dict(exact=any(np.array_equal(t.T@w,true) for t in align),cosine=cosines(w,true).mean(),
          held_cost=score(test.design,w),aligned=100*agree(z,target,align)[use].mean(),prompt=100*agree(z,target,votes)[use].mean())

def trial(tr,te,index,jobs,recheck):
    if recheck:key,true,start=archived(index)
    else:key,true=draw(index)
    cal,_=simulate(tr,2,true,key['ref'])
    if not recheck:
        search=Joint(cal.design,jobs)
        start,trace=search.solve_joint()
        del search
    result,meta=basis(cal.design,start)
    assert contains(result,true)==contains(start,true)
    test,y=simulate(te,3,true,key['ref'])
    before=stats(cal,test,y,start,true)
    after=stats(cal,test,y,result,true)
    if recheck:
        prior=pd.read_csv(ROOT/'results/S49/planted.csv').set_index('problem').loc[index]
        assert np.isclose(prior.cosine,before['cosine'])
        # S49 archived estimated rows are aligned to planted labels for scoring. When
        # own-axis references differ a swap changes objective. Only the span is invariant.
    metrics=dict(**key,**meta,calibration=int(cal.design.early.sum()),test=int(test.design.early.sum()),
                true_cost=score(cal.design,true),plane=contains(start,true),**{'before_'+k:v for k,v in before.items()},**after)
    vectors=[dict(**key,name=name,axis='xy'[j],**dict(zip(LABELS,vec))) for name,a in
             [('planted',true),('joint',start),('basis',result)] for j,vec in enumerate(a)]
    return metrics,vectors

def run(base,dest,jobs):
    dest.mkdir(exist_ok=True,parents=True)
    for legacy in (True,False):
        if legacy:
            a,b=split()
            train=list(stg_blocks(base,a));test=[t for t in stg_blocks(base,b) if t.visit==1]
            assert len(train)==168 and len(test)==82
        else:
            def subjects(k):
                return [s for group in ('MI','MIOSA','MIOSA1','MIOSA2','OSA') for s in fer_blocks(base,range(k,26,2),group)]
            train=subjects(1);test=subjects(2)
            assert len(train)==192 and len(test)==177
        summary=[];placement=[]
        for i in range(36 if legacy else 72):
            row,coeff=trial(train,test,i,jobs,legacy)
            summary.append(row);placement.extend(coeff)
            if (i+1)%12==0:print('completed',i+1,flush=True)
            gc.collect()
        name='previous' if legacy else 'novel'
        g=pd.DataFrame(summary)
        g.to_csv(dest/(name+'.csv'),index=False)
        pd.DataFrame(placement).to_csv(dest/(name+'_placements.csv'),index=False)
        print(g.groupby(['support','shared'])[['before_exact','plane','exact','aligned','prompt']].mean().round(4).to_string(),flush=True)
        del train,test
        gc.collect()
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
