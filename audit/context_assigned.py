"""S779-780. Exact reduction after sealing models and all assigned features."""
from concurrent.futures import ProcessPoolExecutor
from context_freeze import (BASE,ROOT,np,pd,READ,name,seal,confirm,all_panels,physical,
                score,digest,tab,fold)
from context_reduce import build
from context_factor import direct,measured,shuffled_now,split_max
from layout_readout import paired,correct

MAIN=['current','past','joint','refit']
SHAM=['sham_current','sham_joint']
FRESH=['fresh_past','fresh_joint','fresh_refit']
COLS=MAIN+SHAM+FRESH+['raw','covered']
DRY=['dynamic','singleepoch','twoepochs','threeepochs']
RUN=None


def init():
    global RUN
    RUN=build(BASE)


def one(z):
    g,i,v,u=z
    with np.load(name(z))as f:
        s=f['component'];active=f['active'];a=f['recorded'];r=f['sham'];arm=int(f['held'])
    assert arm==fold(z)
    np.testing.assert_array_equal(measured(s),a)
    np.testing.assert_array_equal(shuffled_now(s),r)
    y,issued=physical(z)
    b={k:j for j,k in enumerate(active)}
    t=np.array([b.get(k,-1)for k in y])
    ix=np.arange(len(y))
    def hits(p):return p[:,ix,t]*(t>=0)
    fresh,count=RUN(s,t)
    if len(t)<=7:
        np.testing.assert_allclose(hits(direct(s)),fresh,atol=1.e-12,rtol=0)
    raw=split_max(score(z)[3:])[ix,y]
    outcomes=np.vstack([hits(a),hits(r),fresh,raw,t>=0])
    d=pd.DataFrame(outcomes.T,columns=COLS)
    assert d.min().min()>=0 and d.max().max()<=1.+1.e-9
    d['panel']=g;d['person']=i;d['visit']=v;d['run']=u;d['fold']=arm;d['at']=ix+3
    if len(issued):
        seen=np.array([b.get(k,-1)for k in issued])
        d['issued_ok']=issued==y
        for h,w in zip(MAIN,a):d[h+'_issued']=w[ix,seen]*(seen>=0)
    return d,count


def test(b,g,tasks,num,out):
    for x,y in tasks:
        out.append(dict(panel=g,left=x,right=y,estimate=b[x].mean(),baseline=b[y].mean(),
                      **paired(b[x]-b[y],num)))


def main():
    confirm()
    assert seal()==pd.read_csv(ROOT/'results/S779/seal.csv').iloc[0].to_dict()
    jobs=[z for zz in all_panels().values()for z in zz]
    with ProcessPoolExecutor(3,initializer=init)as pool:
        zz=list(pool.map(one,jobs,chunksize=3))
    d=pd.concat([v for v,_ in zz],ignore_index=True)
    assert len(d)==10838 and sum(n for _,n in zz)==1462627080
    READ.mkdir(exist_ok=True)
    a=READ/'windows.csv';d.to_csv(a,index=False)
    old=BASE/'s775read'
    assert digest([old/'outcomes.csv',old/'issued.csv'])==pd.read_csv(ROOT/'results/S775/readout.csv').iloc[0].to_dict()
    index=['panel','person','visit','run','at']
    q=pd.read_csv(old/'outcomes.csv').set_index(index).sort_index()
    cmp=d.set_index(index).sort_index()
    np.testing.assert_allclose(q[['centroid','eeg','seen']],cmp[['past','raw','covered']],rtol=0,atol=1.e-13)
    b=d.groupby(['panel','fold','person','visit'])[COLS].mean().groupby(['panel','fold','person']).mean().reset_index()
    dry=b[b.panel.isin(DRY)]
    assert (dry.groupby('person').size()==4).all()
    z=dry.groupby(['fold','person'],as_index=False)[COLS].mean();z['panel']='dry_equal'
    b=pd.concat([b,z],ignore_index=True)
    summary=[];rank=[];effects=[];main=[];adapt=[]
    for g,t in b.groupby('panel'):
        for f,u in [('both',t)]+list(t.groupby('fold')):
            h=dict(panel=g,fold=f,people=len(u))
            summary.append(dict(**h,**u[COLS].mean().to_dict()))
            for before,after,base in [('joint','fresh_joint','current'),
                    ('joint','fresh_refit','current'),('joint','fresh_joint','raw'),
                    ('joint','fresh_refit','raw'),('past','fresh_past','current'),
                    ('joint','sham_joint','current')]:
                x=u[before]-u[base];y=u[after]-u[base]
                rank.append(dict(**h,before=before,after=after,base=base,
                    wins_before=int((x>1e-12).sum()),wins_after=int((y>1e-12).sum()),
                    losses_before=int((x< -1e-12).sum()),losses_after=int((y< -1e-12).sum()),
                    lost=int(((x>1e-12)&(y< -1e-12)).sum()),gained=int(((y>1e-12)&(x< -1e-12)).sum())))
            focal=f==0 and g in ['Lee','Won','dry_equal']
            tests=[('joint','current'),('fresh_joint','current'),('joint','fresh_joint')]
            training=[('fresh_refit','fresh_joint'),('fresh_refit','current')]
            if focal:
                test(u,g,tests,779,main)
                test(u,g,training,780,adapt)
            for x,y in tests+training+[('joint','sham_joint'),('current','sham_current'),
                              ('refit','joint'),('joint','past')]:
                r=paired(u[x]-u[y],779);r.pop('p')
                effects.append(dict(panel=g,fold=f,left=x,right=y,**r))
    assert len(main)==9 and len(adapt)==6
    correct(main);correct(adapt)
    logs=[]
    for k,w in d[d.panel=='Won'].groupby('fold'):
        for u,t in [('all',w)]+list(w.groupby('issued_ok')):
            items=MAIN+[h+'_issued'for h in MAIN]
            logs.append(dict(fold=k,correct=u,commands=len(t),people=t.person.nunique(),**t[items].mean().to_dict()))
    for n,h,t in [(779,'primary',main),(779,'levels',summary),(779,'rank',rank),
          (779,'effects',effects),(779,'issued',logs),(779,'readout',[digest([a])]),(780,'primary',adapt)]:
        tab(n,h,t)
    m=pd.DataFrame(summary)
    print(m[(m.fold==0)&m.panel.isin(['Lee','Won','dry_equal'])].round(5).to_string(index=False))
    print(pd.DataFrame(main+adapt)[['panel','left','right','change','lo','hi','wins','losses','holm']].round(6).to_string(index=False))
    rr=pd.DataFrame(rank)
    print(rr[(rr.fold==0)&rr.panel.isin(['Lee','Won','dry_equal'])&(rr.base=='current')&(rr.before=='joint')&(rr.after!='sham_joint')].to_string(index=False))


if __name__=='__main__':main()
