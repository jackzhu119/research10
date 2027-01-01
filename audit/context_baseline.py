"""S775. Group-independent nearest-centroid and separate audit of phase scores."""
from collections import defaultdict
import sys
import numpy as np,pandas as pd
from hidden_history import (BASE,ROOT,tab,verify,stamp_files,digest,cases,score,answers,file,
               paired,correct,EVAL,GROUPS,splits,sel,ROSTER,path,save,dry,DRY,DK,FIELDS)
from rank_score import fc,OUT as PREV
from context_centroid import fit,predict

OUT=BASE/'s775frozen'
READ=BASE/'s775read'
NAMES=['mode','centroid','permuted']


def fold(z):
    g,i,v,u=z
    f=(1-list(ROSTER[g]).index(i)%2 if g in GROUPS else i%2)
    if g in GROUPS:assert f==splits(z[:3])
    # First reference people have f=1. Primary evaluation has f=0.
    return f


def histories(z):
    a=score(z)
    return np.stack([a[i:i+3]for i in range(len(a)-3)])


def independent(prev,template):
    # This direct version does not import the rank, split, phase, or
    # forecasting functions from the original implementation.
    def fractional(w):
        opt=w.max(1,keepdims=True)-w<=1.e-12
        return opt/opt.sum(1,keepdims=True)
    a=prev[:,:,:,None];b=prev[:,:,None,:]
    h=((a>b).sum(-1)+.5*((a==b).sum(-1)-1))/(prev.shape[-1]-1)
    v=np.zeros((len(h),len(template)))
    for j in [-3,-2,-1]:
        v+=h[:,j+3]@template[(np.arange(len(template))+j)%len(template)].T
    return fractional(fractional(v)@template)


def plans(z):return OUT/file(z).name


def seal():return digest([plans(z)for z in cases()])


def all_panels():
    w=defaultdict(list)
    for z in cases():w[z[0]].append(z)
    return w


def prepare():
    rows=[]
    for g,zz in all_panels().items():
        past={z:histories(z) for z in zz}
        for f in [0,1]:
            t=[z for z in zz if fold(z)!=f]
            held=[z for z in zz if fold(z)==f]
            donors={z[1]for z in t};users={z[1]for z in held}
            assert donors and users and not donors&users
            a=np.concatenate([past[z]for z in t])
            model=fit(a,np.concatenate([answers(z)[3:]for z in t]))
            count=0
            for z in held:
                x=past[z]
                with np.load(file(z))as q:
                    p=q['table'];r=q['estimate'][FIELDS.index('ordered')]
                history=independent(x,p)
                np.testing.assert_allclose(r,history,rtol=0,atol=1.e-13)
                s=predict(model,x)
                # One row at a time. Even the last row works without current EEG.
                s0=predict(model,x[-1:])
                for h in NAMES:np.testing.assert_array_equal(s[h][-1],s0[h][0])
                save(plans(z),names=NAMES,f=f,bank=model[1],freq=model[0],
                     history=history,prob=np.stack([s[h]for h in NAMES]))
                count+=len(x)
            rows.append(dict(panel=g,fold=f,train_people=len(donors),held_people=len(users),
                train=len(a),test=count,seen=(model[0]>0).sum(),keys=len(model[0])))
    assert sum(q['test']for q in rows)==10838
    tab(775,'seal',[seal()]);tab(775,'training',rows)
    print('histories independently reproduced:',sum(q['test']for q in rows))


def physical(z):
    g,i,v,u=z
    r=sel(g,u)
    if g in GROUPS:
        with np.load(path(z[:3],PREV))as a:
            y=a['answer'][r];issued=a['issued'][r]
        assert len(issued)==(len(y)if g=='Won' else 0)
    else:
        with np.load(dry(i,g,DRY))as s:
            n=s['counts'];idx=s['index'];first=s['prediction'][-1]
        with np.load(dry(i,g,DK))as a:
            t=a['label'][-len(idx):]
        starts=np.r_[True,idx[:-1]!=idx[1:]]
        y=t[starts]
        np.testing.assert_array_equal(np.repeat(y,n),t)
        np.testing.assert_array_equal(np.repeat(first[starts],n,axis=0),first)
        y=y[r];issued=[]
    np.testing.assert_array_equal(y,answers(z))
    return y[3:],np.array(issued)[3:]


def read():
    assert seal()==pd.read_csv(ROOT/'results/S775/seal.csv').iloc[0].to_dict()
    assert fc.table(PREV)==pd.read_csv(ROOT/'results/S746/seal.csv').to_dict('records')
    times=pd.read_csv(ROOT/'results/S752/isolation.csv').set_index('panel')
    assert times.min_intercommand_ms.min()>0
    assert (times[['grouped_links','forward_links']]==0).all().all()
    rows=[];logs=[]
    for z in cases():
        g,i,v,u=z
        y,issued=physical(z)
        with np.load(plans(z))as a:
            f=int(a['f']);t=a['prob'];old=a['history'];freq=a['freq']
            assert f==fold(z) and a['names'].tolist()==NAMES
        with np.load(file(z))as r:
            b=r['estimate'];np.testing.assert_array_equal(b[FIELDS.index('ordered')],old)
            qq={**dict(zip(NAMES,t)),**dict(zip(FIELDS,b))}
        for j,key in enumerate(y):
            info=dict(panel=g,person=i,visit=v,run=u,at=j+3,fold=f)
            q={h:s[j,key]for h,s in qq.items()}
            d=q['joint']-q['ordered']
            rows.append(dict(**info,seen=int(freq[key]>0),**q,
                             rescue=max(d,0),loss=max(-d,0),extra=d))
            if len(issued):
                logs.append(dict(**info,issued_hit=int(issued[j]==key),**q,
                         **{h+'_issued':s[j,issued[j]] for h,s in qq.items()}))
    READ.mkdir(exist_ok=True)
    a=pd.DataFrame(rows);w=pd.DataFrame(logs)
    assert len(a)==10838 and len(w)==864
    out=[READ/'outcomes.csv',READ/'issued.csv']
    a.to_csv(out[0],index=False);w.to_csv(out[1],index=False)
    prior=pd.read_csv(EVAL/'results.csv')
    ij=['panel','person','visit','run','at']
    np.testing.assert_allclose(a.set_index(ij).sort_index()[FIELDS],prior.set_index(ij).sort_index()[FIELDS],atol=1.e-13)
    panels=[];dry_rows=[];log=[];net=[];tests=[]
    def add(b,g,h):
        tests.append(dict(panel=g,comparison='centroid-'+h,level=b.centroid.mean(),
                     reference=b[h].mean(),**paired(b.centroid-b[h],775)))
    metrics=NAMES+FIELDS+['extra','rescue','loss','seen']
    for g,r in a.groupby('panel'):
        p=r.groupby(['person','fold','visit'])[metrics].mean().groupby(['person','fold']).mean().reset_index()
        for f,t in [('both',p)]+list(p.groupby('fold')):
            idx=r if f=='both'else r[r.fold==f]
            panels.append(dict(panel=g,fold=f,people=len(t),queries=len(idx),**t[metrics].mean().to_dict()))
            if f==0:
                if g in ['Lee','Won']:add(t,g,'mode');add(t,g,'permuted')
                if g not in GROUPS:dry_rows.append(t)
        z0=paired(p.extra,775);z0.pop('p')
        net.append(dict(panel=g,queries=len(r),current=p.eeg.mean(),past=p.ordered.mean(),
            joint=p.joint.mean(),gain=r.rescue.sum(),harm=r.loss.sum(),**z0))
    p=pd.concat(dry_rows,ignore_index=True)
    assert (p.groupby('person').size()==4).all()and len(p)==24
    add(p.groupby('person')[metrics].mean(),'dry_equal','mode')
    assert len(tests)==5
    correct(tests)
    for f,b in [('both',w)]+list(w.groupby('fold')):
        for k,t in [('all',b),('correct',b[b.issued_hit==1]),('error',b[b.issued_hit==0])]:
            ns=['centroid','mode','permuted','ordered','joint','eeg']
            log.append(dict(fold=f,subset=k,people=t.person.nunique(),commands=len(t),
                        **t[['issued_hit']+ns+[n+'_issued'for n in ns]].mean().to_dict()))
    for h,q in [('levels',panels),('extra',net),('issued',log),('primary',tests),('readout',[digest(out)])]:
        tab(775,h,q)
    print(pd.DataFrame(tests).round(7).to_string(index=False))
    print(pd.DataFrame(log).iloc[:3,:12].round(5).to_string(index=False))
    print(pd.DataFrame(net).iloc[:,:8].round(5).to_string(index=False))


if __name__=='__main__':
    verify()
    assert stamp_files()==pd.read_csv(ROOT/'results/S774/seal.csv').iloc[0].to_dict()
    assert digest([EVAL/'results.csv'])==pd.read_csv(ROOT/'results/S774/readout.csv').iloc[0].to_dict()
    if sys.argv[1]=='prepare':prepare()
    else:
        assert sys.argv[1]=='score'
        read()
