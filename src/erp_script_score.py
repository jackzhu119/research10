"""S570. Validate physical coordinates, then score held commands. One prompt, not 104."""
from collections import defaultdict
import sys
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.stats import rankdata,binomtest
from first_order import BASE,ROOT,tab
from matrix_views import SCRIPT,OB,name,load
from openbmi_native import NATIVE
from erp_script import signature,OUT,JOBS,MODELS,MODES,readout,templates
from rotation_decomposition import save

STORE=BASE/'s570score'


def local_auc(y,z):
    """One value per command. Half-credit per tied positive-negative pair."""
    assert np.isfinite(z).all()
    assert y.shape==z.shape and y.shape[-1]==60
    assert np.all(y.sum(axis=-1)==10)
    return ((rankdata(z,axis=-1)*y).sum(-1)-55)/500


def verify_local(y,z):
    exact=[]
    for row,v in zip(y.astype(bool),z):
        diff=v[row,None]-v[None,~row]
        exact.append(((diff>0).sum()+.5*(diff==0).sum())/500)
    np.testing.assert_allclose(local_auc(y,z),exact,rtol=0.,atol=1.e-13)


def get_y(p,v,phase):
    return load('role',name(OB,p,v,phase))['y'].astype(int).reshape(-1,60)


def person(p,v,info):
    key=name(OB,p,v,'test')
    ref=get_y(1,1,'test')
    cal=get_y(p,v,'train')
    true=get_y(p,v,'test')
    with np.load(NATIVE/'mapping'/key)as a:
        s=a['source'];t=a['t'];placed=a['source_order'].astype(int)
    assert np.array_equal(np.argsort(t),s)
    np.testing.assert_array_equal(t[s],load('onset',key)['t'])
    assert np.array_equal(placed[s],true.ravel())
    y=placed.reshape(36,60)
    rank=np.argsort(s).reshape(y.shape)%60
    times=t.reshape(y.shape);offsets=times-times.min(1,keepdims=True)
    np.testing.assert_array_equal(times.argsort(1).argsort(1),rank)
    role=[str(sha256(x.astype('u1').tobytes()).hexdigest())for x in true]
    design=templates(cal,ref)
    known=np.isin(list(SCRIPT['test']),list(SCRIPT['train']))
    rows=[];checks=[]
    with np.load(OUT/'predictions'/key)as b,np.load(OUT/'graphs'/key)as g:
        base=b['eeg']
        ey=local_auc(y,base)
        verify_local(y,base)
        reference=load('wave',key)['x']@b['weight']
        np.testing.assert_allclose(base.ravel()[s],reference,atol=1e-10,rtol=1e-10)
        modes=dict(clock=rank,anonymous=g['native_anonymous'].reshape(y.shape))
        for mode in MODES:
            pos=g[mode+'_packet']
            modes[mode]=pos
            valid=(pos>=0).all(1)
            recovered=(rank==pos).all(1)
            relative=(offsets==g[mode+'_offset']).all(1)
            assert np.all((pos<0).all(1)|valid)
            checks.append(dict(**info,mode=mode,packets=36,available=valid.sum(),correct=recovered.sum(),
                  times=relative.sum(),links=len(g[mode+'_edges']),raw=len(g[mode+'_raw']),
                  anonymous_valid=int((g[mode+'_anonymous']>=0).sum()),
                  anonymous_correct=int((g[mode+'_anonymous']==rank.ravel()).sum())))
        for mode,pos in modes.items():
            for method in (['donor_rank','own_rank']if mode=='anonymous'else MODELS):
                h=mode+'_'+method
                d,j=b[h+'_design'],b[h+'_joint']
                pred=readout(design[method],pos,base)
                np.testing.assert_allclose(d,pred[0],rtol=0.,atol=1.e-11)
                np.testing.assert_allclose(j,pred[1],rtol=0.,atol=1.e-11)
                verify_local(y,d);verify_local(y,j)
                a=local_auc(y,d);q=local_auc(y,j)
                for sub,keep in [('all',np.ones(36,bool)),('shared',known),('new',~known)]:
                    if sub!='all'and method!='character':continue
                    if not keep.any():continue
                    out=dict(**info,mode=mode,model=method,characters=sub,commands=int(keep.sum()),
                        held_pos=int(y[keep].sum()),AUC=float(ey[keep].mean()),design=float(a[keep].mean()),
                        joint=float(q[keep].mean()),delta=float((q[keep]-ey[keep]).mean()),
                        oracle=int(np.sum(q[keep]==1)),design_oracle=int(np.sum(a[keep]==1)),
                        command_gain=int((q[keep]>ey[keep]).sum()),command_loss=int((q[keep]<ey[keep]).sum()))
                    rows.append(out)
        # Shift the *whole* donor status array. Do not perturb individual flashes.
        roll=[]
        for shift in range(36):
            target=(np.roll(ref,shift,axis=0),np.ones_like(ref))
            d,j=readout(target,modes['native'],base)
            roll.append([local_auc(y,d).mean(),local_auc(y,j).mean(),np.sum((np.roll(ref,shift,axis=0)==true).all(1))])
        scheduled=(ref==true).all(1)
        for h in range(36):
            assert np.array_equal(y[h,np.argsort(rank[h])],true[h])
        save(STORE/key,auc=ey,cyclic=np.asarray(roll),matched=scheduled,shared=known)
        protocol=dict(**info,template=sha256(true.astype('u1').tobytes()).hexdigest(),matched=int(scheduled.sum()),
                  bit_matches=int((ref==true).sum()),prompt_full=int(scheduled.all()),orders=len(set(role)),
                  cal_equal=(cal==ref[:len(cal)]).all(1).sum())
        trn=np.array(list(SCRIPT['train']))
        by_char=[]
        for c,per in zip(SCRIPT['test'],true):
            subset=cal[trn==c]
            if not len(subset):continue
            by_char.append((np.all(subset==subset[0]), np.any((subset==per).all(1)),np.all(subset==per)))
        protocol.update(known=len(by_char),unseen=36-len(by_char))
        for q,field in enumerate(('cal_consistent','char_exists','char_unanimous')):
            protocol[field]=sum(int(i[q])for i in by_char)
        return rows,checks,protocol,np.asarray(roll),role


def finish():
    d=pd.read_csv(ROOT/'results/S570/seal.csv').set_index('kind')
    for row in signature():
        h=row.pop('kind')
        assert row==d.loc[h].to_dict()
    allrows=[];quality=[];scripts=[];shifts=[];patterns=[]
    for p,v in JOBS:
        part='held'if p>2 else 'pilot'+str(p)
        a,b,c,h,z=person(p,v,dict(p=p,v=v,split=part))
        allrows.extend(a);quality.extend(b);scripts.append(c)
        if p>2:shifts.append(h);patterns.append(z)
    records=pd.DataFrame(allrows);check=pd.DataFrame(quality);prompt=pd.DataFrame(scripts)
    for nm,x in [('epochs',records),('graphs',check),('mask',prompt)]:
        x.to_csv(STORE/(nm+'.csv'),index=False)
    core=['split','mode','model','characters']
    u=records.groupby(core+['p'],as_index=False)[['AUC','joint','design','delta']].mean()
    t=u.groupby(core,as_index=False)[['AUC','joint','design','delta']].mean()
    s=records.groupby(core,as_index=False)[['commands','held_pos','oracle','design_oracle','command_gain','command_loss']].sum()
    tab(570,'comparison',t.merge(s,on=core))
    tab(570,'timing',check.drop(columns=['p','v']).groupby(['split','mode'],as_index=False).sum())
    out=[]
    for part,g in prompt.groupby('split'):
        tally=g.drop(columns=['p','v','template','split','orders']).sum().to_dict()
        out.append(dict(split=part,people=g.p.nunique(),recordings=len(g),prompts=g.template.nunique(),
                 commanded_texts=1,unique_min=g.orders.min(),unique_max=g.orders.max(),**tally))
    tab(570,'scripts',out)
    by_ordinal=np.array(patterns)
    tab(570,'diversity',[dict(ord=i+1,role_patterns=len(set(by_ordinal[:,i])))for i in range(36)])
    m=np.mean(shifts,axis=0)
    tab(570,'cyclic',[dict(shift=i,design=v[0],joint=v[1],matched_per_script=v[2])for i,v in enumerate(m)])
    tab(570,'prompt_test',[dict(null='whole-script cyclic',templates=36,stimulus_texts=1,
             design_p=(m[:,0]>=m[0,0]-1.e-12).mean(),joint_p=(m[:,1]>=m[0,1]-1.e-12).mean())])
    results=[]
    rng=np.random.default_rng(570)
    picks=rng.integers(0,52,(10000,52))
    for method in ['donor_rank','script']:
        g=u[(u.split=='held')&(u.model==method)&(u['mode']=='native')&(u.characters=='all')].sort_values('p')
        assert len(g)==52 and g.p.nunique()==52
        q=g.delta.to_numpy()
        pos=int((q>1.e-12).sum());neg=int((q< -1.e-12).sum())
        lo,hi=np.quantile(q[picks].mean(1),[.025,.975])
        results.append(dict(model=method,people=len(g),EEG=g.AUC.mean(),design=g.design.mean(),joint=g.joint.mean(),
            delta=q.mean(),lo=lo,hi=hi,gain=pos,loss=neg,ties=52-pos-neg,
            p_sign=binomtest(pos,pos+neg).pvalue if pos+neg else 1.))
    arr=pd.DataFrame(results).sort_values('p_sign')
    arr['holm']=np.minimum(1.,np.maximum.accumulate(arr.p_sign.to_numpy()*[2,1]))
    tab(570,'primary',arr)
    print(arr.to_string(index=False))
    print(pd.DataFrame(out).to_string(index=False))


if __name__=='__main__':finish()
