"""Participant is the inferential unit, including all sites within participant."""
import numpy as np,pandas as pd
from power_lock import (BASE,ROOT,PANELS,HEADS,MOTOR,METHODS,FORECAST,FAULT,tab,save,
                        episodes,inspect,target,STORAGE)
from paired_benefit import utility,ledger,exchange
from impact_value import stats
from personal_quiet import hand_stats,warning
from rest_compare import holm,auc


def family(s,rows):
    adjusted=holm([x['p']for x in rows])
    for row,a in zip(rows,adjusted):row['holm']=a
    tab(s,'primary',rows)


def paired(effect,seed,override=None):
    a=stats(effect,seed)
    p=a.pop('p_sign')
    return dict(**a,p=override if override is not None else p,
             test='matching'if override is not None else 'sign')


def read(panel):
    inspect(panel,665);inspect(panel,666)
    for i,(early,k)in enumerate(episodes(panel)):
        y=target(k)
        with np.load(FORECAST/(k+'.npz'))as a,np.load(FAULT/(k+'.npz'))as b:
            assert list(a['heads'])==list(b['heads'])==list(HEADS)
            assert list(b['methods'])==METHODS and b['sites'].tolist()==MOTOR
            assert a['fields'].tolist()==STORAGE
            assert a['raw'].shape==(2,3,len(y))and b['scores'].shape==(2,7,4,len(y))
            assert not np.any(b['flips'])
            yield i,y,dict(a),dict(b)


def summaries(v,seed):
    u=stats(v,seed)
    return {k:u[k]for k in ['n','mean','lo','hi','better','worse','tied']}


def finding(panel,head):
    entries=[];decoders=[];alarms=[];matrix=[];g=[];events=0
    for i,y,a,b in read(panel):
        scores=a['raw'][head]
        assert np.isfinite(scores).all()
        w=hand_stats(y,scores>0)
        g.append(w['gap'][0])
        raw=auc(y,scores)
        # Constant translation cannot improve within-visit ranking.
        np.testing.assert_allclose(raw[1],raw[0],atol=1.e-12,rtol=0)
        for j,model in enumerate(a['models']):
            decoders.append(dict(person=i,route=model,ba=w['ba'][j],lower=w['lower'][j],
                        left=w['left'][j],right=w['right'][j],rank_auc=raw[j],gap_abs=abs(w['gap'][j]),
                        right_share=(scores[j]>0).mean(),target_right=y.mean()))
        matrix.append(np.sign(a['peer'][head]))
        alarms.append(np.sign(a['alarm'][head]))
        events+=len(y)
        intact=scores[0]>0
        z=utility(y,intact,np.concatenate([np.broadcast_to(intact,(7,1,len(y))),b['scores'][head]>0],axis=1))
        for j,s in enumerate(MOTOR):
            for t,m in enumerate(['intact']+METHODS):
                entries.append(dict(person=i,site=s,method=m,**{k:u[j,t]for k,u in z.items()}))
    h=dict(panel=panel,head=HEADS[head],events=events,people=len(g))
    g=np.array(g);matrix=np.array(matrix)
    u=dict(zip(STORAGE,np.array(alarms).T))
    np.testing.assert_array_equal(u['delta'],np.diag(matrix))
    peer,p=exchange(g,matrix)
    base=warning(g,u['delta'])
    labels={'random':np.zeros_like(g),'peer':peer}
    outcomes=[]
    for k,v in u.items():
        r=warning(g,v)
        labels[k]=r['gain']
        z=summaries(r['gain'],665)
        a=summaries(r['hit'],665)
        outcomes.append(dict(**h,method=k,hit=a['mean'],hit_lo=a['lo'],hit_hi=a['hi'],left_alert=(v==1).sum(),
                    tied_forecast=(v==0).sum(),tied_recall=(g==0).sum(),mean_abs_gap=np.abs(g).mean(),
                    regret=r['regret'].mean(),gain=z['mean'],lo=z['lo'],hi=z['hi']))
    d=pd.DataFrame(decoders)
    entries=pd.DataFrame(entries)
    save(BASE/'s665audit'/(panel+'_'+HEADS[head]+'.npz'),gap=g,donor=matrix,types=STORAGE,
         directions=np.array(alarms),gain=base['gain'],peer=peer)
    values=[];primary=[]
    for k in ['random','earlier','peer','quiet_after','vote_change','vote_now']:
        diff=base['gain']-labels[k]
        row=dict(**h,comparison=k,forecast=base['gain'].mean(),reference=labels[k].mean())
        values.append(dict(**row,**summaries(diff,665)))
        if panel!='Graz2a' and k in ['random','earlier','peer']:
            primary.append(dict(**row,**paired(diff,665,p if k=='peer'else None)))
    levels=[dict(**h,method=m,**t.drop(columns=['person','route']).mean().to_dict())for m,t in d.groupby('route')]
    controls=[]
    for k,r in [('translated','raw'),('aligned','raw'),('translated','aligned')]:
        for field in ['ba','lower','rank_auc','gap_abs']:
            a=d[d.route==k][field].values
            b=d[d.route==r][field].values
            controls.append(dict(**h,method=k,reference=r,metric=field,**summaries(a-b,665)))
    return (primary,values,outcomes,levels,controls),entries,h


def fault(ef,h):
    d=ef.groupby(['person','method']).mean(numeric_only=True).reset_index()
    rows=[];sites=[];diff=[];pri=[];book=[]
    counts=['corrected_count','spoiled_count','flips']
    for k,t in d.groupby('method'):
        a=ef[ef.method==k]
        vals=t.drop(columns=['person','method']+counts).mean().to_dict()
        rows.append(dict(**h,method=k,**vals,**a[counts].sum().to_dict()))
        for j,r in a.groupby('site'):
            sites.append(dict(**h,method=k,site=j,agreement=r.agreement.mean(),ba=r.ba.mean(),
                        lower=r.lower.mean(),**r[counts].sum().to_dict()))
    g=d[d.method=='conditional']
    for k in ['spline','mean','refit','intact']:
        w=d[d.method==k]
        np.testing.assert_array_equal(g.person,w.person)
        def pair(field):return (g[field].values,w[field].values)
        terms=ledger(pair('ba'),pair('aligned_correct'),pair('aligned_wrong'))
        book.append(dict(**h,reference=k,**{m:np.mean(v)for m,v in terms.items()}))
        for f in ['agreement','ba','lower']:
            x,y=pair(f);z=x-y
            r=dict(**h,reference=k,metric=f,conditional=x.mean(),other=y.mean())
            diff.append(dict(**r,**summaries(z,666)))
            if h['panel']!='Graz2a' and (k,f)in [('spline','agreement'),('mean','agreement'),('refit','ba')]:
                pri.append(dict(**r,**paired(z,666)))
    save(BASE/'s666audit'/(h['panel']+'_'+h['head']+'.npz'),person=ef.person,site=np.array(ef.site,dtype=str),
         method=np.array(ef.method,dtype=str),columns=np.array(ef.columns[3:],dtype=str),values=ef.iloc[:,3:].values)
    return pri,rows,sites,diff,book


def main():
    r=[];s=[]
    for panel in PANELS:
        for j in range(2):
            a,b,h=finding(panel,j)
            r.append(a);s.append(fault(b,h))
    for n,raw,keys in [(665,r,'comparisons warning levels adjusted'),(666,s,'levels site comparisons contribution')]:
        out=[[v for row in z for v in row]for z in zip(*raw)]
        assert len(out[0])==12
        family(n,out[0])
        for k,v in zip(keys.split(),out[1:]):tab(n,k,v)


if __name__=='__main__':main()
