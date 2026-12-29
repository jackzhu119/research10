"""S623/624, S627. Separate evaluation of locked all-candidate scores.
S622 predictions use ONLY other people's raw flash AUC. First pass seals
these forecasts before reading any projected score at the true option.
"""
from functools import lru_cache
from itertools import chain
from pathlib import Path
import sys,json,numpy as np,pandas as pd
from scipy.special import ndtri
from keyboard_predict import (inventory,PRED,DIR,VIEW,PILOT,STUDY,read,material,BASE,ROOT,tab,join,digest)
from keyboard_repair import coverage,key,inventory as repaired,OUT as BOARDS
from layout_expectation import expected
from rest_compare import assess,holm

OUT=BASE/'s623readout'
MODES=('eye','won','step')


def names(s):
    return ('eye',623)if s=='eye'else('won',624)


def files(s):
    study,num=names(s)
    for path in inventory(s):
        i,v=map(int,path[:-4].split('_')[1:])
        stage='later'if study=='eye'and v>1 else 'first'
        split='pilot'if i==PILOT[study]else'held'
        info=dict(key=path,person=i,visit=v,study=study,method=s,phase=stage,group=split)
        yield path,info


@lru_cache(maxsize=48)
def layout(tag):
    if tag=='rectangular':
        from keyboard_windows import GRID
        return np.tile(GRID,(15,1))
    with np.load(BOARDS/(tag+'.npz'))as q:return q['original']


def forecast(s):
    who,n=names(s)
    rows=[]
    for path,details in files(s):
        a=material(VIEW[s],path)
        labels=read(VIEW[s]/'scoring'/path)['answer']
        x=a['design'][~a['train']]
        # Deliberately no projected values or comparisons in the first pass.
        with np.load(PRED[s]/path)as q:auc=q['flash'][:,0,:]
        for j,(k,y)in enumerate(zip(x,labels)):
            board='rectangular'if who=='won'else key(k)
            rows.append(dict(**details,command=j,board=board,raw=auc[j,y]))
    f=pd.DataFrame(rows)
    out=[]
    for phase,u in f[f.group=='held'].groupby('phase'):
        a=u.groupby('person').raw.mean()
        means=(a.sum()-a)/(len(a)-1)
        assert ((means>0)&(means<1)).all()
        lookup={}
        for k in u.board.unique():
            pred=expected(layout(k),np.sqrt(2.)*ndtri(means.to_numpy()))
            np.testing.assert_allclose(pred[:,0],means.values,atol=1e-12)
            units=expected(layout(k),1.)
            for i,b in zip(means.index,pred):
                lookup[i,k]=(b[0],b[1]-b[0],b[2]-b[0],units[2]-units[0])
        for r in u.itertuples():
            raw,pool,pred,base=lookup[r.person,r.board]
            out.append(dict(key=r.key,command=r.command,peer=raw,grouping=pool,predicted=pred,unit=base))
    OUT.mkdir(exist_ok=True)
    dest=OUT/(s+'_forecast.csv')
    pd.DataFrame(out).to_csv(dest,index=False,float_format='%.17g')
    tab(n,s+'_forecast',[digest([dest])])
    print('frozen',s,len(out),flush=True)


def check_forecast(s):
    who,n=names(s)
    dest=OUT/(s+'_forecast.csv')
    assert digest([dest])==pd.read_csv(ROOT/f'results/S{n}/{s}_forecast.csv').iloc[0].to_dict()
    return pd.read_csv(dest)


def records(s):
    who,n=names(s)
    clocks=[];commands=[];prefixes=[];fit=[]
    verify=repaired()if s=='eye'else None
    for path,info in files(s):
        a=material(VIEW[s],path);z=read(PRED[s]/path);role=read(VIEW[s]/'scoring'/path)
        meta=json.loads((VIEW[s]/'meta'/(path+'.json')).read_text())
        assert meta['i']==info['person']and meta['visit']==info['visit']
        clocks.append(dict(**info,**{k:v for k,v in meta.items()if k not in ('i','visit','stamps')}))
        take=~a['train']
        y=role['answer']
        assert len(y)==take.sum()
        hit=role.get('observed')
        if s=='step':fit.append(dict(**info,active=int(z['active']),used=int(z['used']),moves=int(z['moves'])))
        for j,(idx,b,k)in enumerate(zip(a['trial'][take],a['design'][take],y)):
            tag=key(b)if s=='eye'else'rectangular'
            if s=='eye':
                assert tag in verify.index
                np.testing.assert_array_equal(b,layout(tag))
            raw,pool,proj=z['flash'][j,:,k]
            vote=z['credit'][j]
            winner=vote>0
            f=coverage(b)
            # A pure role oracle must make exactly the indicated alias class a tied winner.
            ideal=b[:,k].astype(int)@b
            assert (ideal==ideal.max()).sum()==f[k]
            assert np.array_equal(ideal==ideal.max(),(b==b[:,k,None]).all(0))
            w=vote[k]
            assert not (w>0 and abs(1/w-f[k])>1.e-9 and winner.sum()<f[k])
            orig=z['scores'][j]@b
            np.testing.assert_array_equal(orig>=orig.max()-1.e-10,winner)
            cert=int(z['errors'][j,0,k]<z['raw_bound'][j,k])
            if cert and w!=1:raise AssertionError('numerical tie at a strict certificate')
            row=dict(**info,command=j,trial=int(idx),board=tag,slots=len(b),lower_rank=z['rank'][j],
              unique=z['distinct'][j],pulses=int(b[:,k].sum()),raw=raw,grouped=pool,projected=proj,
              delta=proj-raw,repeat_delta=pool-raw,candidate=z['candidate'][j,k],correct=w,
              ties=int(winner.sum()>1),includes=int(w>0),credit_loss=float((w>0)-float(w)),
              aliased=int(f[k]>1),equivalent=int(f[k]),uniform=float(np.mean(1./f)),
              binary_oracle=1./f[k],distinct=int(len(np.unique(b.T,axis=0))),
              certified=cert,error=z['margin_error'][j],posterior=z['probability_error'][j],
              differences=z['changed'][j],group_error=z['grouped_error'][j],formula_error=z['direct_error'][j])
            if hit is not None:
                row.update(observed=int(hit[j]==k),concordance=vote[hit[j]],
                    recovered=int(hit[j]!=k and w==1),broken=int(hit[j]==k and w==0))
                for p in range(15):
                    a0,a1,a2=z['prefix_flash'][j,p,:,k]
                    prefixes.append(dict(**info,command=j,repetitions=p+1,raw=a0,grouped=a1,
                        projected=a2,delta=a2-a0,correct=z['prefix_credit'][j,p,k],
                        concordance=z['prefix_credit'][j,p,hit[j]],differences=z['prefix_changed'][j,p],
                        error=z['prefix_margin_error'][j,p],posterior=z['prefix_probability_error'][j,p]))
            commands.append(row)
    return tuple(map(pd.DataFrame,[clocks,commands,prefixes,fit]))


def panels(d):
    for label,v in d.groupby(['study','method','group','phase']):
        info=dict(zip(['study','method','group','phase'],label))
        yield info,v
        if label[0]=='eye'and label[3]=='first':
            yield dict(info,phase='through40'),v[v.trial<=40]


def analyze(s):
    who,idx=names(s)
    pred=check_forecast(s)
    clocks,commands,prefix,fit=records(s)
    commands=commands.merge(pred,on=['key','command'],how='left',validate='1:1')
    assert (commands.group.eq('held')==commands.predicted.notna()).all()
    commands.to_csv(OUT/(s+'_private.csv'),index=False)
    clocks.to_csv(OUT/(s+'_clocks.csv'),index=False)
    stat=[];effect=[];observations=[];geometry=[];forecasts=[]
    for b,v in panels(commands):
        # First average within person. Later sessions remain nested.
        u=v.groupby('person').mean(numeric_only=True)
        t=dict(**b,people=len(u),records=v.key.nunique(),commands=len(v))
        row=dict(**t,flashes=v.slots.sum(),votes=len(v)*36,pairs=len(v)*630,raw=u.raw.mean(),
            grouped=u.grouped.mean(),projected=u.projected.mean(),accuracy=u.correct.mean(),
            total_credit=v.correct.sum(),candidate=u.candidate.mean(),certified=v.certified.sum(),
            ties=v.ties.sum(),min_rank=v.lower_rank.min(),max_rank=v.lower_rank.max(),
            min_rows=v.unique.min(),max_rows=v.unique.max(),max_error=v.error.max(),max_prob=v.posterior.max(),
            changed=v.differences.sum(),max_group_error=v.group_error.max(),max_formula_error=v.formula_error.max())
        stat.append(row)
        for metric in ('delta','repeat_delta','raw','projected','correct'):
            effect.append(dict(**t,metric=metric,**assess(u[metric].values,idx)))
        geometry.append(dict(**t,ordered_boards=v.board.nunique()if who=='eye'else np.nan,
            exposed=v.aliased.sum(),doubles=(v.equivalent==2).sum(),triples=(v.equivalent==3).sum(),
            max_group=v.equivalent.max(),uniform_ceiling=u.uniform.mean(),
            expected_binary_credit=u.binary_oracle.mean(),actual_ideal_credit=v.binary_oracle.sum(),
            ties=v.ties.sum(),target_winning_ties=((v.correct>0)&(v.correct<1)).sum(),
            lost_tie_credit=v.credit_loss.sum(),includes=v.includes.sum(),
            correct=v.correct.sum(),aliased_included=((v.includes==1)&(v.aliased==1)).sum(),
            alias_credit_loss=v.loc[v.aliased.eq(1),'credit_loss'].sum()))
        if who=='won':
            observations.append(dict(**t,observed_mean=u.observed.mean(),observed_hits=v.observed.sum(),
                replay=u.correct.mean(),replay_total=v.correct.sum(),matches=v.concordance.sum(),
                repaired=v.recovered.sum(),damaged=v.broken.sum(),**assess((u.correct-u.observed).values,624)))
        if b['group']=='held'and b['phase']!='through40':
            forecasts.append(dict(**t,raw=u.raw.mean(),peer_raw=u.peer.mean(),actual=u.delta.mean(),
                estimated=u.predicted.mean(),estimated_group=u.grouping.mean(),bias=(u.predicted-u.delta).mean(),
                mae=float(abs(u.predicted-u.delta).mean()),mae_group=abs(u.grouping-u.delta).mean(),
                mae_no_gain=abs(u.delta).mean(),mae_unit=abs(u.unit-u.delta).mean()))
    tab(idx,s+'_invariance',stat);tab(idx,s+'_effects',effect);tab(idx,s+'_expectation',forecasts)
    tab(627,s+'_target',geometry)
    if who=='won':
        tab(idx,s+'_observed',observations)
        prefix.to_csv(OUT/(s+'_prefix.csv'),index=False)
        rows=[]
        for (group,r),v in prefix.groupby(['group','repetitions']):
            u=v.groupby('person').mean(numeric_only=True)
            rows.append(dict(study=s,group=group,repetitions=r,people=len(u),commands=len(v),
                raw=u.raw.mean(),grouped=u.grouped.mean(),projected=u.projected.mean(),
                correct=u.correct.mean(),observed_match=u.concordance.mean(),max_error=v.error.max(),
                max_prob=v.posterior.max(),changed=v.differences.sum(),**assess(u.delta,624)))
        tab(idx,s+'_prefix',rows)
    print('readout',s,flush=True)
    print(pd.DataFrame(stat)[['group','phase','people','commands','raw','grouped','projected','accuracy','ties','changed']].round(5).to_string(index=False))
    print(pd.DataFrame(forecasts)[['phase','actual','estimated','bias','mae','mae_no_gain']].round(5).to_string(index=False))


def integrity():
    rows=[]
    for s in ('eye','won'):
        files0=list((VIEW[s]/'meta').glob('*.json'))
        records=pd.DataFrame([{k:v for k,v in json.loads(t.read_text()).items()if k!='stamps'}for t in files0])
        rows.append(dict(source=s,people=records.i.nunique(),records=len(records),commands=records.n.sum(),
             training=records.training.sum(),test=records.n.sum()-records.training.sum(),raw_samples=records.samples.sum(),
             log_markers=records.listed.sum(),triggers=records.triggers.sum(),coincident=records.matched.sum(),
             all_matched=int(((records.listed==records.matched)&(records.triggers==records.matched)).sum()),
             smallest_inter_command=records.min_inter_command.min(),layouts_with_alias=records.aliases.sum()))
    tab(623,'acquisition',rows)


def combined():
    src=[pd.read_csv(ROOT/f'results/S{STUDY[s]}/{s}_effects.csv')for s in ('eye','won')]
    d=pd.concat(src)
    a=d[(d.phase=='first')&(d.group=='held')&(d.metric=='delta')].copy()
    assert len(a)==2
    a['holm']=holm(a.p_sign)
    for i in [623,624]:tab(i,'primary',a)
    print(a[['study','people','commands','mean','lo','hi','better','worse','tied','holm']].to_string(index=False))
    integrity()


if __name__=='__main__':
    for s in sys.argv[1:]:
        if s=='combined':combined()
        elif s.startswith('forecast-'):forecast(s[9:])
        else:analyze(s)
