"""S555-556. Precompute purely structural top-one forecasts and fix model inputs."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from clinical_phase import PANELS,OUT as CLINICAL,split,target
from native_pair_bias import design,DESIGN,DATA,OUT as NATIVE
from verify_native_bias import verify as bnci_verified
from bciaut_blind import name,graphs,VIEWS,JOBS
from bciaut_scores import OUT as VISIT,MODES
from verify_bciaut_scores import verify as aut_verified
from verify_bciaut_blind import basis
from pair_exclusion import overlap
from simultaneous import cartesian,objects,opportunity
from typing_packets import digest
from rotation_decomposition import save
from won_blind import log_odds

OUT={i:BASE/f's{i}out'for i in (555,556)}


def matrix(edge,g):
    """Put one link graph into separate commands, given a stored chronological key."""
    a,b=np.asarray(edge[:,:2]).T
    assert np.all(g[a]==g[b]) and np.all(a!=b)
    n=np.bincount(g)
    assert np.ptp(n)==0 and np.all(np.diff(g)>=0)
    w=int(n[0]);z=np.zeros((len(n),w,w),bool)
    z[g[a],a%w,b%w]=True
    z[g[a],b%w,a%w]=True
    return z


def cal_beta(y,edges):
    contact=(edges&y[:,None,:]).any(2)
    return log_odds(y.ravel(),~contact.ravel())if contact.any() and not contact.all()else 0.


def store(tag,person,visit,part,n,j,ix,labels,t,span,scores,beta,graphs0):
    """The non-Pz forecast only uses incidence, roles, order and support."""
    rec=[]
    for block,(a,b,times)in enumerate(zip(ix,labels,t)):
        z=overlap(times,span)
        for h in [1,2]:
            credit=opportunity(a,b,h,z)
            rec.append(dict(study=tag,part=part,person=person,visit=visit,file=j,block=block,held=h,axes=len(a),
             choices=a.shape[1]**len(a),exposures=a.shape[-1],forecast=credit))
    assert len(scores)==len(ix)==len(labels)==len(t)
    save(OUT[n]/'inputs'/f'{j:03d}.npz',ix=np.stack(ix),target=np.stack(labels),wave=scores,beta=beta,**graphs0)
    return rec


def bnci(row):
    tag,p,i=row['task'],int(row['person']),row['index']
    f=f'{i:03d}.npz'
    frame=split(tag)
    d=frame[frame.person==p]
    with np.load(DESIGN/'physical'/f)as z:
        t=z['t'];y=z['y'];rank=z['rank']
    assert len(t)==len(d)
    g=np.repeat(np.arange(len(t)),t.shape[1])
    use=d.test.to_numpy()
    assert np.array_equal(use,np.sort(use))
    q={}
    with np.load(NATIVE/'graph'/f)as z:
        for k,mode in zip(('whole','shared','independent'),('recorded','shared','independent')):
            e=z[mode].astype(int)
            e[:,:2]=rank[e[:,:2]]
            q[k]=matrix(e,g)
    beta=cal_beta(y[~use],q['whole'][~use])
    with np.load(NATIVE/'learn'/f)as z:
        x=z['x'][np.argsort(rank)].reshape(*t.shape,-1)
        np.testing.assert_array_equal(z['y'],y.ravel()[rank])
    ix=[];roles=[];scores=[]
    with np.load(CLINICAL/'pred'/f'{tag}-{p}.npz')as z:
        for r,v,q0 in zip(d[use].itertuples(),x[use],y[use]):
            with np.load(DATA/'keys'/r.file)as a:
                choice=int(a['cue'].item())
                code=a['mask']
                pos,goal=cartesian(code,choice)
                np.testing.assert_array_equal(code[:,choice],q0)
                np.testing.assert_array_equal(np.sort(pos[np.arange(2),goal].ravel()),np.flatnonzero(q0))
                ix.append(pos);roles.append(goal)
            s=z[f'{r.number}_real_wave'][z[f'{r.number}_real_path']]
            assert s.shape==q0.shape
            np.testing.assert_allclose(s,v@z['w'][32:],atol=1.e-10)
            scores.append(s)
    return store(tag,p,0,'held',556,i,ix,roles,t[use],201,np.stack(scores),beta,{k:h[use]for k,h in q.items()})


def aut(job):
    p,v=job;f=name(p,v);j=(p-1)*7+v-1
    data,t,g=basis(f)
    ref=data[1];gap=len(data[0]['y'])
    calls,_=graphs(f)
    mats={}
    for k in MODES:
        e=calls[k]['edges']
        i,h=e[:,:2].T
        if np.any((i<gap)!=(h<gap)):raise ValueError('cross-stage exposure')
        u=e[(i>=gap)&(h>=gap)].copy();u[:,:2]-=gap
        mats[k]=matrix(u,ref['block'])
    with np.load(VISIT/'scores'/f)as z:
        beta=z['official_beta'][0,0]
        scores=z['official'][:,0].reshape(50,-1)
    cal=calls['whole']['edges']
    cal=matrix(cal[cal[:,0]<gap],data[0]['block'])
    np.testing.assert_allclose(beta,cal_beta(data[0]['y'].reshape(20,-1),cal),atol=1.e-12)
    ix=[];targets=[]
    for flash,obj,truth in zip(ref['flash'].reshape(50,-1),ref['object'],ref['y'].reshape(50,-1)):
        ids,y=objects(flash,obj)
        np.testing.assert_array_equal(ids[0,y[0]],np.flatnonzero(truth))
        ix.append(ids);targets.append(y)
    return store('bciaut',p,v,'pilot'if p==1 else'held',555,j,ix,targets,ref['clock'].reshape(50,-1),346,scores,beta,mats)


def fingerprint(n):
    return digest(list((OUT[n]/'inputs').glob('*.npz'))+[OUT[n]/'expected.csv'])


def run(n):
    if n==556:
        bnci_verified()
        seal=pd.read_csv(ROOT/'results/S513/seal.csv').set_index('kind')
        assert digest(list((CLINICAL/'pred').glob('*.npz')))==seal.loc['pred'].to_dict()
        assert digest(list((DESIGN/'physical').glob('*.npz'))+[DESIGN/'physical.csv'])==pd.read_csv(ROOT/'results/S534/seal.csv').iloc[0].to_dict()
        jobs,fn=design(),bnci
    elif n==555:
        aut_verified()
        jobs,fn=JOBS,aut
    else:raise ValueError('unknown panel')
    records=[]
    with ProcessPoolExecutor(3)as pool:
        for j,h in enumerate(pool.map(fn,jobs),1):
            records.extend(h)
            if j%14==0:print('opportunities',j,flush=True)
    df=pd.DataFrame(records)
    assert not df.duplicated(['file','block','held']).any()
    df.to_csv(OUT[n]/'expected.csv',index=False)
    summary=df.groupby(['study','part','held']).agg(people=('person','nunique'),files=('file','nunique'),blocks=('block','size'),
           options=('choices','first'),min_reps=('exposures','min'),max_reps=('exposures','max'),forecast=('forecast','mean')).reset_index()
    tab(n,'forecast',summary)
    tab(n,'seal',[fingerprint(n)])
    print(summary.round(6).to_string(index=False))


if __name__=='__main__':run(int(sys.argv[1]))
