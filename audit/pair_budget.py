"""S793. How much new calibration? Only one fixed intermediate budget.

A single active bipolar measurement, plus a previously fixed optional
spare for a known missing site. No decoding of missingness here.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from layout_readout import paired,correct
from bipolar_choice import refit,evaluate
from reserve_site import policy,weights
import lead_transfer as a
import longitudinal_score as b
import longitudinal_source as c
import longitudinal_fit as d
from flash_lda import head,moments

FOLDER=BASE/'s793half'
BUDGETS=['reuse','half','full']

def jobs():
    for g in ['Lee','GIPSA']:
        for dr in a.pairs(g):
            for u,v in dr:yield g,u,v
    for i in c.PEOPLE:
        for j in c.VISITS[1:]:yield 'BCIAUT',(i,1),(i,j)

def file(job):
    g,s,t=job
    return FOLDER/('fit'if g!='BCIAUT'else 'aut')/('_'.join(map(str,t))+'.npz')

def check():
    for folder in [a.VOTE,a.CHOICE,a.PLAN,a.ASSESS]:a.check(folder)
    assert digest([a.path(t,a.NATIVE)for g,s,t in jobs()if g!='BCIAUT'])==pd.read_csv(
          ROOT/'results/S719/cross_seal.csv').iloc[0].to_dict()
    assert c.seal()==pd.read_csv(ROOT/'results/S734/input_seal.csv').to_dict('records')
    assert d.seal()==pd.read_csv(ROOT/'results/S734/model_seal.csv').iloc[0].to_dict()
    assert digest(list(b.OUT.glob('*.npz')))==pd.read_csv(ROOT/'results/S734/test_seal.csv').iloc[0].to_dict()
    c.check('keys')

def seal():return digest([file(t)for t in jobs()])

def data(job):
    g,s,t=job
    if g=='BCIAUT':
        prior=b.get(d.file(*s));later=b.get(d.file(*t));train=b.get(c.path(*t))
        x,y=train['x'],train['y']
        np.testing.assert_array_equal(train['command'],np.repeat(np.arange(20),80))
        return x,y,20,c.EDGES,prior['rank'],prior['choice'],prior['pair'],later['pair']
    (n,k,r,x,y,*_),pairs,sites,full=a.read(t)
    with np.load(a.path(s,a.PLAN))as q:assert tuple(q['sites'])==sites
    with np.load(a.path(s,a.ASSESS))as q:
        np.testing.assert_array_equal(q['pairs'],pairs)
        base=q['weights']
    with np.load(a.path(s,a.VOTE))as q:
        rank=q['scores'][:,:,-1].mean(0)
        assert q['columns'][-1]=='command'
        np.testing.assert_array_equal(q['pairs'],pairs)
    with np.load(a.path(s,a.CHOICE))as q:choice=q['policy'][0,a.SCHEMES.index('command')]
    assert (y.reshape(-1,n).sum(1)==k).all()and n*k*r>0 and len(y)%(n*r)==0
    return x,y,len(y)//(n*r),pairs,rank,choice,base,full

def fit(job):
    g,s,t=job
    x,y,n,pairs,rank,chosen,old,full=data(job)
    q=n//2;m=q*(len(y)//n)
    assert q>=1 and m>0 and len(y)%n==0
    assert np.isfinite(x).all()
    triples,ix,p=policy(pairs,rank)
    w=p['protected']
    np.testing.assert_array_equal(chosen,weights(rank))
    np.testing.assert_allclose(np.bincount(ix[:,2],weights=w,minlength=len(rank)),chosen)
    if g=='BCIAUT':
        u=b.get(d.file(*s))
        np.testing.assert_array_equal(ix,u['survivors'])
        np.testing.assert_array_equal(w,u['probability'][0])
    coeff=[];delta=[]
    for i,e in enumerate(pairs):
        def train(num):
            u,v=refit(x[:num,e],y[:num])
            return np.r_[u,v]
        if g=='BCIAUT':half=train(m)
        else:
            # S717 input bins are already temporally centered.
            u,v=head(moments(x[:m,e[0]]-x[:m,e[1]],y[:m]))
            half=np.r_[u,v]
            np.testing.assert_allclose(half,train(m),atol=1.e-8,rtol=1.e-8)
        fresh=train(len(y))
        delta.append(abs(fresh-full[i]).max())
        np.testing.assert_allclose(fresh,full[i],atol=1.e-8,rtol=1.e-8)
        coeff.append(half)
    save(file(job),bank=np.stack([old,coeff,full]),pairs=pairs,survivors=ix,spare=w,
         chosen=chosen,n=n,half=q)
    return dict(panel=g,records=1,source_choices=len(rank),full_n=n,half_n=q,full_flashes=len(y),
                half_flashes=m,full_fit_crosscheck=max(delta))

def freeze():
    check()
    with ProcessPoolExecutor(3)as p:rows=pd.DataFrame(p.map(fit,jobs(),chunksize=2))
    assert len(rows)==176
    z=rows.groupby(['panel','full_n','half_n']).agg(dict(records='sum',source_choices='sum',
        full_flashes='sum',half_flashes='sum',full_fit_crosscheck='max')).reset_index()
    tab(793,'budget',z);tab(793,'seal',[seal()])
    print(z.to_string(index=False))

def read(job):
    g,s,t=job;info=b.get(file(job))
    v=info['bank'];e=info['pairs'];ix=info['survivors'];w=info['spare'];chosen=info['chosen']
    if g=='BCIAUT':
        person=t[0]
        z=b.get(c.path(*t,'test'))
        x=z['x'];k=len(x)//(8*50)
        with np.load(c.KEYS/c.name(*t))as f:
            answer=f['test_object']
            np.testing.assert_array_equal(f['test_flash'],z['flash'])
        mask=np.eye(8)[z['flash']].reshape(50,k*8,8)
        ref=b.get(b.OUT/c.name(*t))['hit'][:56].reshape(2,28,50)
    else:
        person=t[1]
        (n,k,r,_,_,_,x,y),_,pairs=a.locked(t)
        np.testing.assert_array_equal(e,pairs)
        mask,answer,_=a.task(t,n,k,r,y)
        with np.load(a.path(t,a.NATIVE))as f:
            ref=f['correct'][:,:,:,-1]
            np.testing.assert_array_equal(f['policy'][a.SCHEMES.index('command')],chosen)
            np.testing.assert_array_equal(f['pairs'],e)
    assert mask.shape[0]==len(answer)and np.prod(mask.shape[:2])==len(x)
    # Every pair consumes only its own two measurements.
    z=np.stack([np.stack([evaluate(x[:,edge],(h[:-1],h[-1]))for edge,h in zip(e,row)])for row in v])
    y=z.reshape(3,len(e),len(answer),-1)
    score=np.einsum('bpij,ijk->bpik',y,mask)
    best=score>=score.max(3,keepdims=True)-1e-12
    hit=(best/best.sum(3,keepdims=True))[:,:,np.arange(len(answer)),answer]
    np.testing.assert_array_equal(hit[[0,2]],ref)
    # Independent direct summation restricted to selected survivors.
    for u in np.unique(ix[w>0]):
        for i,m in enumerate(mask):
            trial=y[1,u,i]
            control=np.array([trial[np.flatnonzero(a0)].sum()for a0 in m.T])
            np.testing.assert_allclose(control,score[1,u,i],atol=1.e-9,rtol=1.e-10)
            np.testing.assert_array_equal(control>=control.max()-1.e-12,best[1,u,i])
    rows=[]
    for r,name in enumerate(BUDGETS):
        means=hit[r].mean(-1)
        remaining=means[ix]
        typical=w@remaining.mean(1);low=w@remaining.min(1)
        np.testing.assert_allclose(w@remaining[:,2],chosen@means,atol=1e-14)
        rows.append(dict(panel=g,person=person,budget=name,commands=len(answer),
            new_labels=[0,int(info['half']),int(info['n'])][r],core=chosen@means,
            uniform_loss=typical,worst_loss=low,core_failure=w@remaining[:,:2].mean(1),
            pairs=len(e),credits=len(e)*len(answer)))
    return rows

def score():
    check()
    assert seal()==pd.read_csv(ROOT/'results/S793/seal.csv').iloc[0].to_dict()
    with ProcessPoolExecutor(3)as p:z=pd.DataFrame([v for g in p.map(read,jobs(),chunksize=2)for v in g])
    z.to_csv(FOLDER/'visits.csv',index=False)
    assert len(z)==528 and z.commands.sum()==3*(2112+4200)
    tests=[];desc=[]
    for g,row in z.groupby('panel'):
        y=row.groupby(['person','budget']).mean(numeric_only=True).reset_index()
        cur=y.pivot(index='person',columns='budget',values='core')
        for left,right in [('half','reuse'),('full','half')]:
            u,v=cur[[left,right]].to_numpy().T
            tests.append(dict(panel=g,left=left,right=right,left_credit=u.mean(),right_credit=v.mean(),
                              **paired(u-v,793)))
        for budget in BUDGETS:
            w=y[y.budget==budget]
            r=row[row.budget==budget]
            desc.append(dict(panel=g,budget=budget,people=len(w),records=len(r),commands=r.commands.sum(),
               labelled=r.new_labels.sum(),verified_credits=r.credits.sum()if budget!='half'else 0,
               **w[['core','uniform_loss','worst_loss','core_failure']].mean().to_dict()))
    correct(tests);tab(793,'primary',tests);tab(793,'loss',desc)
    print(pd.DataFrame(tests).round(6).to_string(index=False))
    print(pd.DataFrame(desc).round(5).to_string(index=False))

if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
