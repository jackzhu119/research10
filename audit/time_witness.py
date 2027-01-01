"""S789. Test endpoint dependence without inspecting any evaluation key."""
from collections import defaultdict
import numpy as np,pandas as pd
from code_equivalence import (BASE,ROOT,PLAN,NUM,OUT as OLD,digest,tab,path,seal,check,gaze,routine,free)
from suffix_replay import compare,predictions
from prefix_symmetry import group
from stop_clock import clocks

OUT=BASE/'s789twins'
KEY=['panel','condition','person','file','action']


def readers():
    for g in 'FN':
        f=PLAN/(g+'.csv')
        assert dict(meta=digest([f])['sha256'],**seal(g))==check(NUM[g],'seal')
        for i,t in pd.read_csv(f).groupby('file'):
            with np.load(path(g,i))as z:
                for j,r in enumerate(t.itertuples()):
                    meta=(g,r.condition,r.person,i,r.action)
                    yield meta,z['masks'][z['trial']==j],64,z['w'][0,j],float(z['coefficient']),z['prob'][0,:,j],None
    for g in 'JHIMK':
        ref='S761/seal'if g!='I'else 'S762/eeg_seal'
        assert routine.seal(g)==pd.read_csv(ROOT/f'results/{ref}.csv').set_index('panel').loc[g].to_dict()
        if g=='H':assert all(check(755,'seal')[k]==v for k,v in gaze.seal().items())
        for a in routine.included(g):
            if a['phase']!='Test':continue
            with np.load(routine.clk.name(a,routine.OUT))as z:
                p=z['probability'][0];w=z['evidence'][0];beta=float(z['coefficient'])
            if g=='H':
                with np.load(gaze.name(a,gaze.OUT))as t:
                    score=t['scores'];credit=t['predicted']
                    np.testing.assert_array_equal(credit[7],p[0])
                    np.testing.assert_allclose(w,score[7],rtol=0,atol=1.e-11)
            for j,(m,t,end)in enumerate(routine.clk.source(a)):
                assert (np.diff(t)==32).all()and end-t[-1]==32
                meta=(g,a['condition'],a['person'],a['index'],j)
                yield meta,m,32,w[j],beta,p[:,j],(score[0,j],credit[8,j])if g=='H'else None
    assert free.stamp()==check(773,'seal')
    f=free.prior/'audit.csv'
    assert digest([f])==check(771,'readout')
    # Use only inclusion and file identifiers in the external arm.
    roster=pd.read_csv(f,usecols=['valid','condition','file','trial'])
    beta=check(773,'plan')['coefficient']
    for i,a in enumerate(free.tasks()):
        filename=a['file'].split('/')[-1].removesuffix('.dat')+'.npz'
        with np.load(free.DATA/'design'/filename)as z:m=z['display']
        with np.load(free.DATA/'clock'/filename)as z:q=z['trial']
        with np.load(free.OUT/f'{i:02}.npz')as z:
            p=z['prob'][:,0];w=z['evidence'][:,0];indices=z['indices'];person=int(z['person'])
        u=roster[roster.file==i].set_index('trial')
        for j,h in enumerate(indices):
            if not u.loc[h,'valid']:continue
            meta=('ds005028',u.loc[h,'condition'],person,i,h)
            yield meta,m[q==h],32,w[j],beta,p[j],None


def challenged(args,options):
    meta,m,step,w,beta,actual,eye=args
    deadline=2*step+154
    sizes=sorted(q for q in options if q*step>deadline and q<=len(m))
    assert sizes[-1]==len(m)
    e=None if eye is None else eye[0]
    q=predictions(m,step,deadline,sizes,w,beta,e)
    np.testing.assert_array_equal(q['exposed'][-1],actual[3])
    np.testing.assert_array_equal(q['current'][-1],actual[0])
    if e is not None:np.testing.assert_array_equal(q['assisted'][-1],eye[1])
    early=m[np.arange(len(m))*step<deadline]
    t=group(early,q['exposed'][-1])
    v=dict(zip(KEY,meta));v['seen']=int(np.sum(abs(q['exposed'][-1]-q['cut'][-1]))>1.e-12)
    v['classes']=t['classes'];v['separated']=int(t['tv']>1.e-12)
    v['future']=int((len(m)-(205+step-1)//step)*step>=deadline)
    if e is not None:
        v['assisted_symmetry']=int(group(early,q['assisted'][-1])['tv']>1.e-12)
    tests=compare(q['exposed'][-1],q['exposed'][:-1])
    # Independent direct replay at the shortest and realised endpoints.
    for j in [0,len(sizes)-1]:
        n=sizes[j];a=m[:n]
        ix,_,_=clocks(a,np.arange(n)*step,int(n*step),256)
        z=w+beta*a[ix]
        top=z>=z.max()-1.e-12
        np.testing.assert_array_equal(top/top.sum(),q['exposed'][j])
        np.testing.assert_array_equal(a[:len(early)],early)
    v.update(tests)
    for name in ['current','cut']+(['assisted']if eye is not None else []):
        u=compare(q[name][-1],q[name][:-1])
        assert not u['witness']
        v[name+'_witness']=int(u['witness'])
    return v


def main():
    a=list(readers())
    assert len(a)==9641
    options=defaultdict(set)
    for meta,m,*_ in a:options[meta[:2]].add(len(m))
    r=pd.DataFrame([challenged(args,options[args[0][:2]])for args in a])
    # Comparison with published blind alerts uses no target channel either.
    parts=[]
    for i in (787,788):
        f=OLD/(str(i)+'.csv')
        assert digest([f])==check(i,'readout')
        parts.append(pd.read_csv(f,usecols=KEY+['symptoms','classes','future_mask','cut_tv']))
    h=pd.concat(parts).set_index(KEY).sort_index();j=r.set_index(KEY).sort_index()
    assert h.index.equals(j.index)
    for p,q in [('classes','classes'),('symptoms','separated'),('future_mask','future')]:
        np.testing.assert_array_equal(h[p],j[q])
    np.testing.assert_array_equal(h.cut_tv>1.e-12,j.seen)
    OUT.mkdir(exist_ok=True)
    f=OUT/'probes.csv';r.to_csv(f,index=False)
    def describe(g,c,t):
        w=t[t.testable]
        return dict(panel=g,condition=c,total=len(t),testable=len(w),unavailable=len(t)-len(w),
              twins=w.alternatives.sum(),different=w.different.sum(),
              any_change=w.witness.sum(),visible=sum(w.future==0),different_visible=sum(w.witness&(w.future==0)),
              only_witness=sum(w.witness&(w.separated==0)),both=sum(w.witness&(w.separated==1)),
              only_symmetry=sum((~w.witness)&(w.separated==1)),
              neither=sum((~w.witness)&(w.separated==0)),fraction=w.different.sum()/max(w.alternatives.sum(),1),
              eeg_witness=w.current_witness.sum(),cut_witness=w.cut_witness.sum(),
              gaze_eligible=w.assisted_witness.notna().sum(),gaze_witness=w.assisted_witness.sum(),
              gaze_breaks_role=w.assisted_symmetry.sum())
    data=[describe(g,c,q)for (g,c),q in r.groupby(['panel','condition'])]
    allrow=describe('all','all',r)
    assert sum(allrow[x]for x in ['only_witness','both','only_symmetry','neither'])==allrow['testable']
    tab(789,'readout',[digest([f])]);tab(789,'checks',data);tab(789,'total',[allrow])
    print(allrow)


if __name__=='__main__':main()
