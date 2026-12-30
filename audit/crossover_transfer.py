"""S644: exact S639 estimator and class-count matched controls on S605.
Identical folds to S640. Use training label bits only, never key IDs
or held bits as inputs. All storage of per-person scores is private.
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from functools import lru_cache
import json,re,sys
import numpy as np,pandas as pd
from likelihood_inputs import (SAMPLES,S601,signature,train,NATIVE,OB,name,load,
    remove_constant,rectangle,HOME,ID,AUDIT,DATA,CH,field)
from keyboard_portability import RISK,seal as previous,BASE,ROOT,tab,digest,save,OLD
from keyboard_crossover import fit
from openbmi_table import instruction
from role_exposure import solve
from fold_expectation import audit as assess_design
from rest_compare import assess,holm

OUT=BASE/'s644matched'
RESULT=BASE/'s644scores'
TAGS=('Lee','cb','comb','rc')


@lru_cache(None)
def partition():
    u=pd.read_csv(OLD/'checks.csv',usecols=['panel','key','j','person','visit','slots','digest'])
    rng=np.random.default_rng(640)
    a=pd.read_csv(RISK/'report.csv').query('source=="previous" and condition=="row"').set_index('key')
    info={}
    for key,g in u.groupby('key',sort=True):
        n,w=len(g),int(g.slots.iloc[0])
        folds=(rng.permutation(n*w)%5).reshape(n,w)
        assert g.slots.nunique()==1
        p=g.panel.iloc[0]
        if p not in TAGS:continue
        assert a.loc[key,'forced_mean']==1 and a.loc[key,'auc_optimal']==1
        info[key]=(p,int(g.person.iloc[0]),int(g.visit.iloc[0]),folds,
                   tuple(g.sort_values('j').digest),a.loc[key,'mean_pairs'])
    assert len(info)==170
    return info


def lee(i,v,stage):
    f=name(OB,i,v,stage)
    with np.load(NATIVE/'mapping'/f)as z:
        src=z['source'];t=z['t'].reshape(-1,60)
        y=z['source_order'].astype(bool)if stage=='train'else None
    w=load('wave',f)
    a=w['sums'][:,4:16,:]*(w['scale']/50.)
    x=remove_constant(a.reshape(-1,60,12,4))
    np.testing.assert_allclose(x,remove_constant(w['x'].reshape(-1,60,12,4)),rtol=1.e-8,atol=2.e-9)
    x=x.reshape(-1,48)[np.argsort(src)].reshape(-1,60,48)
    return x,t,y


@lru_cache(None)
def originals():
    bank={item['file'].rsplit('/',1)[-1][:-4]:item for item in
          (json.loads(r)for r in (HOME/'manifest.ndjson').read_text().splitlines())}
    d=pd.read_csv(AUDIT/'files.csv')
    return {(f.condition,f.person,f.prompt):(f.key,HOME/ID/bank[f.key]['file'],f.file_hash)
        for f in d[d.phase=='copy'].itertuples()}


def extract(p,i,v):
    key=f'{p}_{i}_{v}'
    _,path,expected=originals()[p,i,v]
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==expected
    L=int(re.search(rb'HeaderLen=\s*(\d+)',raw[:256])[1])
    h=raw[:L].decode('latin1')
    names=field(h,'ChannelNames').split()[1:]
    width=int(re.search(r'StatevectorLen=\s*(\d+)',h)[1])
    u=np.frombuffer(raw,dtype=np.dtype([('x','<f4',32),('unused','u1',width)]),offset=L)
    a=u['x'][:,[names.index(j)for j in CH]]
    with np.load(S601/'packs'/(key+'.npz'))as z:t=z['tick']
    return rectangle(a,t,256)[0]


def command_labels(p,i,v):
    if p=='Lee':return instruction('test')
    k=originals()[p,i,v][0]
    with np.load(DATA/'design'/(k+'.npz'))as z:return z['cue']


def rows(key):
    with np.load(S601/'packs'/(key+'.npz'))as z:
        a=z['table'];t=z['tick'].astype(np.int64)
    return a,t


def forecast(key):
    p,i,v,folds,hashes,units=partition()[key]
    a,t=rows(key);r,w=folds.shape
    assert a.shape==(r,w,36)and t.shape==(r,w)
    assert tuple(sha256(q.astype('u1').tobytes()).hexdigest()for q in a)==hashes
    assert np.ptp(a.sum(1))==0
    if p=='Lee':
        cal,_,bits=lee(i,v,'train')
        x,clock,_=lee(i,v,'test')
        np.testing.assert_array_equal(t,clock)
        width=600
    else:
        x=extract(p,i,v);cal=extract(p,i,1-v)
        f=originals()[p,i,1-v][0]
        with np.load(DATA/'design'/(f+'.npz'))as z:bits=z['flags'].astype(bool)
        width=154
    assert x.shape==(r,w,48 if p=='Lee'else 96)
    assert (t[1:].min(1)-t[:-1].max(1)>=width).all()
    b=train(cal,bits)
    with np.load(SAMPLES/(key+'.npz'))as z:
        np.testing.assert_allclose(b,z['weight'],atol=1.e-10,rtol=1.e-10)
        np.testing.assert_allclose(x@b,z['scores'],atol=1.e-10,rtol=1.e-10)
    cal=cal.reshape(-1,x.shape[-1])
    assert len(cal)==len(bits)
    # Access service. One query is evaluated at a time. Same fold
    # excluded in all ordinary background training commands.
    y=command_labels(p,i,v)
    def oracle(idx):return a[idx//w,idx%w,y[idx//w]]
    z=np.full((2,2,r*w),np.nan)
    certain=np.full((r,w),-1,dtype=np.int8)
    overlap=np.empty((r,w),bool)
    total=0;meta=[]
    for j in range(r):
        f=folds[j]
        overlap[j]=((abs(t[j,:,None]-t[j])<width)&(f[:,None]!=f)).any(1)
        d,_=assess_design(a[j],f)
        assert d['forced']==1.
        total+=d['compared']
        for h in range(5):
            held=f==h
            if not held.any():continue
            visible=np.flatnonzero(~held)+j*w
            m,_=solve(a[j],~held,oracle(visible))
            certain[j,held]=m[held]
            for side,donor in enumerate(((j-1)%r,(j+1)%r)):
                match=fit(j,h,donor,folds,x,oracle,(cal,bits),
                     [644,TAGS.index(p),i,v,j,h,side])
                idx,val,n,pos,nh,ph=match
                assert np.isnan(z[side][:,idx]).all()
                z[side][:,idx]=val
                meta.append([j,h,side,n,pos,nh,ph])
    np.testing.assert_allclose(total,units,rtol=0,atol=1.e-8)
    assert np.isfinite(z).all()and np.isin(certain,[0,1]).all()
    save(OUT/(key+'.npz'),score=z.reshape(2,2,r,w),covered=overlap,
         certain=certain,fold=folds,meta=np.array(meta),reversed=np.sum(np.diff(t,axis=1)<=0))
    return key


def seal(write=False):
    previous()
    assert signature()==pd.read_csv(ROOT/'results/S605/direct.csv').iloc[0].to_dict()
    log=[]
    for p in TAGS:
        paths=[OUT/(k+'.npz')for k,v in partition().items()if v[0]==p]
        log.append(dict(panel=p,**digest(paths)))
    if write:tab(644,'seal',log)
    else:assert log==pd.read_csv(ROOT/'results/S644/seal.csv').to_dict(orient='records')


def score():
    seal()
    detail=[]
    for key,(p,i,v,f,*_)in partition().items():
        a,t=rows(key)
        y=command_labels(p,i,v)
        label=a[np.arange(len(a)),:,y].astype(bool)
        with np.load(OUT/(key+'.npz'))as z:
            score=z['score'];covered=z['covered'];rev=z['reversed'].item()
            np.testing.assert_array_equal(z['fold'],f)
            # Explicit rule baseline on these exact folds: every test role determined.
            np.testing.assert_array_equal(z['certain'],label)
            fits=len(z['meta'])
        for side in [0,1]:
            rec=dict(panel=p,person=i,visit=v,direction=side,commands=len(a),rows=t.size,
                exposed=covered.sum(),reversed=rev,models=fits,pairs=0,own=0.,other=0.,fixed=0,worse=0)
            for j,roles in enumerate(label):
                u=np.flatnonzero(roles);l=np.flatnonzero(~roles)
                m,n=np.where(f[j,u,None]==f[j,l])
                pred=score[side,:,j]
                d=pred[:,u[m]]-pred[:,l[n]]
                h=(d>0).astype(float)+.5*(d==0)
                rec['pairs']+=len(m);rec['own']+=h[0].sum();rec['other']+=h[1].sum()
                rec['fixed']+=int((h[0]>h[1]).sum());rec['worse']+=int((h[0]<h[1]).sum())
            detail.append(rec)
    RESULT.mkdir(exist_ok=True)
    d=pd.DataFrame(detail)
    d.to_csv(RESULT/'record.csv',index=False)
    counts=d[d.direction==0].groupby('panel',as_index=False).agg(
        people=('person','nunique'),files=('person','size'),commands=('commands','sum'),
        rows=('rows','sum'),exposed=('exposed','sum'),reversed=('reversed','sum'),pairs=('pairs','sum'))
    counts['certified']=counts.rows
    counts['rule_auc']=1.
    assert counts.commands.sum()==4404 and counts.rows.sum()==224640+220*(180+110+120)
    tab(644,'access',counts)
    results=[];tests=[]
    for direction in ['both','previous','next']:
        z=d if direction=='both'else d[d.direction==int(direction=='next')]
        u=z.groupby(['panel','person'],as_index=False).sum(numeric_only=True)
        assert (u.pairs>0).all()
        u['sibling']=u.own/u.pairs;u['independent']=u.other/u.pairs
        x=u[u.panel!='Lee']
        assert (x.groupby('person').size()==3).all()
        sets={tag:u[u.panel==tag]for tag in TAGS}
        sets['ds005028']=x.groupby('person').mean(numeric_only=True)
        for tag,a in sets.items():
            b=z[z.panel==tag]if tag!='ds005028'else z[z.panel!='Lee']
            result=dict(panel=tag,direction=direction,sibling=a.sibling.mean(),independent=a.independent.mean(),
               models=b.models.sum(),repaired_pairs=b.fixed.sum(),damaged_pairs=b.worse.sum(),
               **assess((a.sibling-a.independent).to_numpy(),644))
            results.append(result)
            if direction=='both'and tag in ('Lee','ds005028'):tests.append(result)
    assert len(tests)==2
    for q,p in zip(tests,holm([r['p_sign']for r in tests])):q['holm']=p
    tab(644,'levels',results);tab(644,'primary',tests)
    print(pd.DataFrame(results).query('direction=="both"')[['panel','n','sibling','independent','mean','lo','hi','better','worse','tied','holm']].round(7).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='score':score()
    elif sys.argv[1]=='verify':seal(True)
    elif sys.argv[1]=='pilot':print(forecast('Lee_3_1'))
    else:
        tasks=[k for k,r in partition().items()if (r[0]=='Lee')==(sys.argv[1]=='lee')]
        with ProcessPoolExecutor(int(sys.argv[2]))as pool:
            for j,k in enumerate(pool.map(forecast,tasks)):
                if (j+1)%10==0:print(j+1,k,flush=True)
