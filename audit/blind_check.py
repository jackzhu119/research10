"""S662. Keep the anonymized proposals fixed. Link to official time and
character records separately. All estimates here are retrospective.
"""
import numpy as np,pandas as pd
from new_p300 import D,fetch
from yagan_signal import Y,ROOT,BASE,WIDTH,M,G,verify,save,tab,digest
from blind_plan import PLAN,OUT
from yagan_value import arrays
from flash_lda import moments,head,margin
from fold_exposure import probe,combine,pairs,summarize
from temporal_folds import contact,cut
from impact_value import stats
from concurrent.futures import ProcessPoolExecutor

PLANS=['event','cycle','character','run']


def sample_clock(i,index,run,labels):
    h=arrays(i,'sources')
    ts=[];xx=[];roles=[]
    table=pd.DataFrame(h['records'],columns=h['keys'])
    assert list(table.run)==list(range(10))
    for j in range(10):
        row=table.iloc[j]
        if row.kept!=1:
            assert (i,j)==(9,3)
            continue
        key=f'sub-{i}/ses-0/eeg/sub-{i}_ses-0_task-p300_run-{j}_events.tsv'
        fetch(key)
        t=pd.read_csv(D/'nm'/key,sep='\t').iloc[:int(row.windows)]
        ts.extend(t['sample'])
        xx.extend([j]*len(t))
        roles.extend((t.value==2).astype(int))
    o=np.random.default_rng([658,i,0]).permutation(len(ts))
    a=np.asarray(ts,dtype=np.int64)[o]
    b=np.asarray(xx)[o]
    np.testing.assert_array_equal(labels,np.asarray(roles)[o])
    np.testing.assert_array_equal(b[index],np.broadcast_to(run[:,None],index.shape))
    assert (np.diff(a[index])>0).all()
    return a[index].ravel(),b[index].ravel()


def independent_check(run,samples,f,hit,edges):
    # Walk sorted onsets directly, without nearest-neighbor searches.
    full=np.zeros(len(f),int)
    for delta in range(1,len(f)):
        overlap=(run[delta:]==run[:-delta])&(samples[delta:]-samples[:-delta]<WIDTH)
        if not overlap.any():break
        different=overlap&(f[delta:]!=f[:-delta])
        full[delta:]+=different
        full[:-delta]+=different
    np.testing.assert_array_equal(hit,full)
    assert edges==full.sum()//2


def pair_check(truth,f):
    # Alternative comparison count by per-fold cross tabulation.
    a=np.asarray(f)
    def total(y,b):
        code=b+np.arange(len(y))[:,None]*(b.max()+1)
        neg=np.bincount(code.ravel(),weights=1-y.ravel())
        pos=np.bincount(code.ravel(),weights=y.ravel())
        return int(neg@pos)
    return total(truth,a),total(truth.reshape(-1,G),a.reshape(-1,G))


def read(i):
    frozen=arrays(i,'hidden')
    gold=arrays(i,'assessment')
    x=arrays(i,'training')
    ix=gold['index']
    y=gold['y'][ix]
    feat=x['x'].reshape(ix.size,-1)
    t,r=sample_clock(i,ix,x['run'],gold['y'])
    assert (np.diff(r)>=0).all() and (np.diff(t)[np.diff(r)==0]>0).all()
    coords=np.full(len(gold['y']),-1)
    coords[ix.ravel()]=np.arange(ix.size)
    obs=coords[frozen['observed']]
    assert (obs>=0).all()
    u={tuple(v)for v in ix}
    assert all(tuple(v)in u for v in frozen['observed'])
    assert np.all(y.reshape(-1,G).sum(1)==2)
    with np.load(PLAN/f'p{i:02d}.npz')as z:
        folds={'event':frozen['fold'][ix],'cycle':z['cycle'][ix],
               'character':z['character'][ix],'run':r.reshape(ix.shape)}
    common=folds['event']*5+folds['cycle']
    original=folds['event']
    e=pair_check(y,original);all_four=pair_check(y,common)
    ledger=[];rows=[];out={}
    for k,plan in folds.items():
        f=plan.ravel()
        contact_n,p=contact(r,t,f,WIDTH)
        independent_check(r,t,f,contact_n,p)
        q,a,bad=probe(y.ravel(),obs,f,check=True)
        wrong=int(np.sum((a!=0)&((a>0)!=y.ravel())))
        raw=np.full(ix.size,np.nan)
        sizes=[]
        for fold in np.unique(f):
            test=f==fold
            model=head(moments(feat[~test],y.ravel()[~test]))
            raw[test]=margin(model,feat[test])
            sizes.append(int((~test).sum()))
        if k=='run':
            np.testing.assert_allclose(raw.reshape(ix.shape),frozen['raw'][ix],atol=1e-9,rtol=0)
        s=dict(eeg=raw.reshape(ix.shape),quota=q.reshape(ix.shape),joint=combine(raw,a).reshape(ix.shape))
        char,ce=cut(f,M);cycle,cy=cut(f,G)
        ledger.append(dict(plan=k,people=1,characters=len(ix),eligible=ix.size,unmatched=ix.size-obs.size,
                           split_character=char,same_char=ce,split_cycle=cycle,same_cycle=cy,
                           touching=int((contact_n>0).sum()),cross_pairs=p,
                           forced=int(np.count_nonzero(a)),wrong=wrong,bad=bad,minimum=min(sizes),maximum=max(sizes)))
        groups=[('common',common,all_four),('own',plan,pair_check(y,plan))]
        if k!='cycle':groups.append(('reference',original,e))
        for mode,labels,totals in groups:
            keys,rec=pairs(y,labels,G,s)
            d=summarize(keys,rec)
            assert totals==(d['pairs'],d['within_pairs'])
            rows.append(dict(plan=k,mode=mode,**d,increment=d['joint']-d['eeg']))
        out.update({k+'_'+key:v for key,v in s.items()})
        out[k+'_fold']=plan
        out[k+'_contact']=contact_n
    save(OUT/f'p{i:02d}.npz',**out)
    return ledger,rows


def main():
    for k in ['hidden','training','assessment','sources']:verify(k)
    assert digest(list(PLAN.glob('*.npz')))==pd.read_csv(ROOT/'results/S662/seal.csv').drop(columns=['component']).iloc[0].to_dict()
    with ProcessPoolExecutor(3)as ex:
        d=list(ex.map(read,range(2,19)))
    a=pd.DataFrame([x for y,z in d for x in y])
    b=pd.DataFrame([x for y,z in d for x in z])
    tab(662,'contact',a.groupby('plan',sort=False).agg({k:'min'if k=='minimum'else'max'if k=='maximum'else'sum' for k in a if k!='plan'}).reset_index())
    report=[];differences=[]
    for mode in ['common','reference','own']:
        sel=b[b['mode']==mode]
        base=sel[sel.plan=='event']
        for k in PLANS:
            x=sel[sel.plan==k]
            if not len(x):continue
            assert len(x)==17
            if mode!='own':
                assert (x.pairs.values==base.pairs.values).all()and (x.within_pairs.values==base.within_pairs.values).all()
            report.append(dict(mode=mode,plan=k,people=len(x),pairs=x.pairs.sum(),within=x.within_pairs.sum(),
                        **{w:x[w].mean()for w in ['eeg','quota','joint','increment','cycle_eeg','cycle_quota','cycle_joint']}))
            if mode!='own':
                for key,c in [('joint_eeg',x.increment),('eeg_event',x.eeg.values-base.eeg.values),('joint_event',x.joint.values-base.joint.values)]:
                    z=stats(c,662)
                    differences.append(dict(mode=mode,plan=k,contrast=key,**{h:z[h]for h in ['mean','lo','hi','better','worse','tied']}))
    tab(662,'levels',report)
    tab(662,'paired',differences)


if __name__=='__main__':main()
