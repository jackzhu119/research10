"""S353. Cross-check OSF Gyurkovics et al. assignments and release masks."""
import pandas as pd
import numpy as np
from replication_files import ROOT,BASE,folder,digest
from pair_cycles import factor,rotation,separated,certify
from transition_design import projection

TASKS=['flanker','stroop','simon','primeprobe']
SIG=rotation([2,2])
SIDE={'bal':'ArrowLeft','jobb':'ArrowRight','le':'ArrowDown','fel':'ArrowUp',
      'vlevo':'ArrowLeft','vpravo':'ArrowRight','dolů':'ArrowDown','nahoru':'ArrowUp'}
def source():
    tag='Weissman'
    assert (ROOT.parent/f'scratch/drive/jobs/OSF-{tag}-353.reassembled').is_file()
    c=pd.read_csv(ROOT/f'catalog/replication_{tag}.csv')
    assert len(c)==16 and c.verified.all()
    for z in c.itertuples():assert digest(folder(tag)/z.name)==z.sha256
    return folder(tag)
def physical(k,x):
    if k=='flanker':
        a,b=x.stimulus.str[3],x.stimulus.str[0]
        assert (x.stimulus==b*3+a+b*3).all()
    elif k=='simon':
        a,b=x.responseTarget,x.stimLocation.map(SIDE)
        assert b.notna().all()and x.groupby(['id','stimColour']).responseTarget.nunique().eq(1).all()
    elif k=='primeprobe':a,b=x.probe,x.prime
    elif k=='stroop':a,b=x.stimColour,x.stimWord
    else:raise ValueError('task')
    assert (a.eq(b)==x.isCongruent).all()
    return a,b
def frames(k,d):
    whole=pd.read_csv(d/f'{k}_data.tsv',sep='\t',low_memory=False)
    n=97 if k=='primeprobe'else 81
    assert whole.groupby('id').size().eq(24+4*n).all()
    assert not whole.duplicated(['id','trialId']).any()
    assert (whole.isPractice==whole.trialId.lt(24)).all()
    x=whole[whole.isPractice==0].sort_values(['id','trialId']).reset_index(drop=True)
    assert x.groupby('id').participant_id.nunique().eq(1).all()
    assert x.groupby('id').filename.nunique().eq(1).all()
    assert np.all(x.trialId.to_numpy().reshape(-1,4*n)==24+np.arange(4*n))
    assert np.all(x.block.to_numpy().reshape(-1,4*n)==np.repeat(np.arange(1,5),n))
    x['target'],x['irrelevant']=physical(k,x)
    x['sym']=x.typeCode%4
    # Interpret trial codes only after confirming the bijection on each
    # record with independently reconstructed physical targets.
    assert x.groupby(['id','sym']).target.nunique().eq(1).all()
    assert x.groupby(['id','target']).sym.nunique().eq(1).all()
    assert x.groupby('id').target.nunique().eq(4).all()
    assert x.groupby(['id','sym']).responseTarget.nunique().eq(1).all()
    assert x.groupby('id').responseTarget.nunique().eq(4).all()
    dic=x[['id','target','sym']].drop_duplicates().set_index(['id','target']).sym
    z=pd.MultiIndex.from_arrays([x.id,x.irrelevant])
    x['other']=dic.reindex(z).to_numpy()
    assert x.other.notna().all()
    assert np.all(x.other==np.where(x.isCongruent,x.sym,x.sym^1))
    assert np.all(x.isCongruent==(x.typeCode//4)%2)
    group=x.groupby(['id','block'])
    p=group.isCongruent.shift()
    assert np.all(x.typeCode[~p.isna()]//8==p.dropna())
    assert x.isCongruent[p.isna()].eq(1).all()
    assert np.all(group.sym.diff().dropna().ne(0))
    stamp='probeOnset' if k=='primeprobe'else 'stimOnset'
    x['onset']=x[stamp]
    x['latency']=x.responseTime-x.onset
    x['correct']=x.responseContent.eq(x.responseTarget)
    x['clock_issue']=group.onset.diff().le(0)
    idx=x.set_index(['id','trialId']).index
    for tag in ['Rt','Acc','Acc_Exploratory']:
        f=pd.read_csv(d/f'{k}_{tag}_data.tsv',sep='\t',low_memory=False)
        items=['id','trialId','responseTime','responseTarget','participant_id','typeCode',
            'isCongruent','responseContent',stamp]
        assert not f.duplicated(['id','trialId']).any()
        assert len(f.merge(x[items],on=items))==len(f)
        flag=idx.isin(f.set_index(['id','trialId']).index)
        assert flag.sum()==len(f)
        assert (f.isCorrect==f.responseContent.eq(f.responseTarget)).all()
        if tag=='Rt':
            assert (f.rt==f.responseTime-f[stamp]).all()
            assert f.isCorrect.eq(1).all()
        x[tag]=flag
    return x
def panel(g):
    n=len(g)//4
    v=g[['sym','other']].to_numpy(int)
    rows=np.arange(len(v)).reshape(4,n)[:,1:].ravel()
    x=np.c_[v[rows-1],v[rows]]
    assert separated(x).all()
    t=g.isCongruent.to_numpy(int)
    e=2*t[rows-1]+t[rows]
    assert np.all([np.bincount(z,minlength=4)==(n-1)//4 for z in e.reshape(4,-1)])
    ok=g.correct.to_numpy();rt=g.latency.to_numpy()
    valid=ok&(rt>0)
    sel=dict(raw=np.ones(len(rows),bool),both=valid[rows]&valid[rows-1],
       current=valid[rows],**{tag:g[tag].to_numpy()[rows]for tag in ['Rt','Acc','Acc_Exploratory']})
    for tag in ('Rt','Acc','Acc_Exploratory'):
        assert sel[tag].sum()==g[tag].sum()
    return x,rows,sel
def run():
    d=source();out=ROOT/'results/S353';out.mkdir(exist_ok=True)
    res=[];rows=[];rawids=[];published=[];checks=[]
    for k in TASKS:
        t=frames(k,d)
        assert set(t.id[t.Rt])==set(t.id[t.Acc])
        ids=t[['id','participant_id']].drop_duplicates()
        rawids.extend(ids.participant_id.tolist())
        y=ids[ids.id.isin(t.id[t.Rt])]
        published.extend(y.participant_id.tolist())
        res.append(dict(task=k,records=len(ids),labels=ids.participant_id.nunique(),test=len(t),blocks=4*len(ids),
           trial_keys=t[['id','trialId']].drop_duplicates().shape[0],published=len(y),nonpositive=t.latency.le(0).sum(),
           timeouts=t.responseContent.eq('TIMEOUT').sum(),clock_decrease=t.clock_issue.sum(),
           duplicate_scripts=len(ids)-len({tuple(g.sym*4+g.other)for _,g in t.groupby('id')})))
        for h,(_,g)in enumerate(t.groupby('id')):
            x,_,m=panel(g)
            for tag,a in m.items():
                if not a.any():continue
                f=factor(x[a],SIG)
                if f.w is not None:certify(x[a],f.w)
                if h%20==0:
                    w=projection(x[a],3)[0]
                    assert (w is None)==(f.w is None)
                    checks.append(0. if w is None else abs(w-f.w).max())
                rows.append(dict(task=k,mask=tag,possible=f.w is not None,both=f.products==2,loss=f.min_losses,
                           n=a.sum(),eff=16*f.information/a.sum(),usable=f.informative/a.sum()))
    assert len(published)==len(set(published))
    z=pd.DataFrame(res);z.to_csv(out/'design.csv',index=False)
    a=pd.DataFrame(rows).groupby(['task','mask']).agg(records=('n','size'),trials=('n','sum'),identified=('possible','sum'),
           both=('both','sum'),mean_information=('eff','mean'),mean_usable=('usable','mean'),
           min_losses=('loss','min'),median_losses=('loss','median')).reset_index()
    a.to_csv(out/'support.csv',index=False)
    u=dict(raw=len(rawids),raw_tags=len(set(rawids)),published=len(published),published_tags=len(set(published)),
           projection_checks=len(checks),max_projection_error=max(checks))
    pd.DataFrame([u]).to_csv(out/'identity.csv',index=False)
    print(z.to_string(index=False));print(u)
    print(a[a['mask'].isin(['raw','both','Rt','Acc'])].round(4).to_string(index=False))
if __name__=='__main__':run()
