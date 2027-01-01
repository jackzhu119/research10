"""S761. A fixed EEG score stream augmented only after aggregation.

At 850 ms the last two controls use information the system cannot have
known at that time. Evaluate them expressly as bias probes.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import pandas as pd,numpy as np
import terminal_clock as clk
from terminal_eval import FOCUS,MEASURED
from panel_clock import BASE,ROOT,verify,name,signal,margin,train,features,tab,digest,save
import layout_equal as eq
import eye_first as eye
import eye_matched as held
from stop_bonus import bonus,attach
from evidence_rotation import split_max

OUT=BASE/'s761pred'
METHODS=['eeg','first','last','clock']
BUDGET=['early','final']


def coefficients(testgroups=clk.PANELS):
    f=MEASURED/'actions.csv'
    assert digest([f])==pd.read_csv(ROOT/'results/S760/readout.csv').to_dict('records')[0]
    all_rows=pd.read_csv(f)
    beta={};report=[]
    for g in testgroups:
        p=[(s,c)for s,c in FOCUS if s!=g]
        h=all_rows.loc[all_rows.phase.eq('Test')].copy()
        donor=h.loc[[k in p for k in zip(h.panel,h.condition)]].copy()
        assert g not in set(donor.panel)
        w=1./donor.groupby('panel').person.transform('nunique')
        w/=donor.groupby(['panel','person']).condition.transform('nunique')
        w/=donor.groupby(['panel','person','condition']).file.transform('size')
        np.testing.assert_allclose(w.groupby(donor.panel).sum().values,1.,rtol=0,atol=1e-13)
        x=bonus(donor.width/donor.choices,donor.cue_hit_available,w)
        beta[g]=x
        report.append(dict(panel=g,sources='+'.join(sorted(donor.panel.unique())),
                  actions=len(donor),inclusion=np.average(donor.cue_hit_available,weights=w),
                  prevalence=np.average(donor.width/donor.choices,weights=w),beta=x))
    return beta,report


def groups(request=clk.PANELS):
    sets=defaultdict(lambda:defaultdict(list))
    for g in request:
        for a in clk.jobs(g):
            v=a['session']if g not in 'JHI'else 1
            c='all'if g in 'JHI'else a['condition']
            sets[g,a['person'],v,c][a['phase']].append(a)
    return [(key,dict(group))for key,group in sets.items()]


def obtain(a,fit):
    if a['panel']in 'JHI':return signal(a,fit)
    assert not fit or a['phase']=='Train'
    folder,j,h=a['record']
    with np.load(clk.kb.VIEW/folder/('%03d-x.npz'%j))as z:
        x,e=features(z['x'])
        assert z['supported'].all()
    with np.load(clk.kb.VIEW/folder/('%03d-s.npz'%j))as z:
        t=z['tick'].astype(int);d=z['mask'].astype(int);u=z['trial']
    table=pd.read_csv(clk.kb.TRACE/folder/f'{j:03d}.csv',usecols=['start','last','end'])
    stop=table.end.to_numpy()
    assert np.array_equal(stop-table['last'].to_numpy(),np.full(len(table),32))
    out=dict(x=x,t=t,m=d,j=u,keep=t+154<=stop[u])
    if fit:
        r=clk.kb.read(a['record'],True)
        out['role']=r['y']
    return out


def raw(a,v,model):
    if a['panel']=='J':
        with np.load(name(a,eq.OUT))as z:
            np.testing.assert_array_equal(z['keep'],v['keep'])
            z0=np.zeros(len(v['keep']))
            z0[v['keep']]=z['margins'][0]
            return z0
    return margin(model,v['x'])


def prepare(a,model,x):
    g=a['panel'];v=obtain(a,False)
    scores=raw(a,v,model)
    with np.load(clk.name(a))as z:
        n=z['length'];k=z['k'];members=z['member'];p=z['vote']
    early=[];full=[];late=[];sizes=[];after=[];ids=[];stream=[];ons=[]
    for j in range(len(n)):
        cut=v['j']==j
        assert n[j]==cut.sum()
        z=cut&v['keep'];m=v['m'][z];b=scores[z];t=v['t'][cut]
        assert len(b)>=3 and np.all(np.diff(t)==32) and k[j]==len(t)-7
        assert t[2]-t[0]==64 and t[2]+154<t[-1]+32
        np.testing.assert_array_equal(m[:3],v['m'][cut][:3])
        early.append(b[:3]@m[:3]);full.append(b@m)
        sizes.append(len(b))
        after.append(t[k[j]]>t[2]+154)
        late.append(t[-1]+32>t[2]+154)
        ons.append(t[k[j]]-t[0]);ids.append(np.flatnonzero(z));stream.append(b)
    assert all(late)
    W=np.stack((early,full))
    assert W.shape==(2,len(n),v['m'].shape[1])
    choices=[]
    for s in W:
        t=np.stack([s]+[attach(s,members[:,j],x)for j in [3,2,0]])
        choices.append(split_max(t))
    choice=np.stack(choices)
    count=0
    if g=='J':
        with np.load(name(a,eq.OUT))as z:
            positions=np.cumsum(z['positions'])
            np.testing.assert_array_equal(choice[1,0],z['decision'][0][positions-1])
    if g=='H'and a['phase']=='Test':
        with np.load(name(a,eye.OUT))as z:
            np.testing.assert_allclose(W,z['scores'][[7,4]],rtol=0,atol=1.e-10)
    if g=='H':
        with np.load(name(a,held.OUT))as z:
            np.testing.assert_array_equal(choice[0,0],z['probability'][:,6])
            np.testing.assert_array_equal(choice[1,0],z['probability'][:,1])
    if g in 'JH':count=len(n)
    score=np.concatenate(stream);index=np.concatenate(ids)
    np.testing.assert_array_equal(score,scores[v['keep']])
    save(clk.name(a,OUT),names=METHODS,probability=choice,index=index,stream=score,
         position=sizes,coefficient=x,after=after,requires_future_end=late,
         onset=ons,evidence=W,mask=members[:,0],clock_credit=p[:,0])
    return dict(panel=g,condition=a['condition'],phase=a['phase'],files=1,actions=len(n),past_verified=count,
                early_flash=3*len(n),final_flash=len(score),end_in_future=sum(late),
                unseen_mask=sum(after),window_samples=218)


def one(job):
    (g,i,v,c),pack,x=job
    templates=[obtain(a,True)for a in pack['Train']]if g!='J'else []
    m=train(templates)if templates else None
    r=[prepare(a,m,x)for a in pack['Test']]
    if g in 'JHI':
        for j,a in enumerate(pack['Train']):
            t=train(templates[:j]+templates[j+1:])if g in 'HI'else None
            r.append(prepare(a,t,x))
    return r


def included(g):return [a for a in clk.jobs(g)if a['phase']=='Test'or g in 'JHI']


def seal(g):
    return digest([clk.name(a,OUT)for a in included(g)])


def main():
    clk.check()
    for g in clk.PANELS:
        assert clk.snapshot(g)==pd.read_csv(ROOT/'results/S760/seal.csv').set_index('panel').loc[g].to_dict()
    for num,key,rec in [(757,'seal_J',eq.seal()),(756,'seal',held.seal())]:
        assert rec==pd.read_csv(ROOT/f'results/S{num}/{key}.csv').iloc[0].to_dict()
    x,t=coefficients()
    tasks=[(a,b,x[a[0]])for a,b in groups()]
    with ProcessPoolExecutor(3)as pool:d=pd.DataFrame([s for r in pool.map(one,tasks)for s in r])
    q=d.groupby(['panel','phase','condition','window_samples'],as_index=False).sum()
    assert q.loc[q.phase=='Test','actions'].sum()==5478
    for k,z in [('coefficient',t),('clocks',q.to_dict('records')),
                ('seal',[dict(panel=g,**seal(g))for g in clk.PANELS])]:tab(761,k,z)
    print(pd.DataFrame(t).to_string(index=False))
    print(q.to_string(index=False))


if __name__=='__main__':main()
