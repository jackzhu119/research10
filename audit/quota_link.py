"""S653. Only after aggregate results are archived, restore labels.
Independent signed gaps use exact rational fractions of LEFT and RIGHT hits.
"""
import json,sys
from fractions import Fraction
from collections import defaultdict
import numpy as np,pandas as pd
from quota_intervals import DATASETS,group,load_limits,FIELDS,ROOT,tab,save,BASE,seal
from forecast_lock import SETS,exposure,load
from quota_source import QUOTA,COUNTS,sources
from direct_six import TS,VIEWS,CHECK,OLD,IND,HERE,PRIOR,sha,read

CERT=BASE/'s652compare'
RESP=BASE/'s653verify'


def sign(x):return int(x>0)-int(x<0)


def hit(y,z):
    # Scalar implementation using Python ints, not the batched equations.
    rl=[]
    for label in (0,1):
        vals=[int(int(b)==label)for a,b in zip(y,z)if int(a)==label]
        rl.append(Fraction(sum(vals),len(vals)))
    return rl[1]-rl[0],sum(rl)/2


def task(panel,k):
    if panel=='WBCIC_2C':
        p=TS/'truth'/(k+'.npz')
        assert sha(p)==json.loads((TS/'meta'/(k+'.json')).read_text())['truth']
        with np.load(p)as obj:y=obj['hand'].astype(int).tolist()
        q=read(k)['masked_first']
        with np.load(HERE/p.name)as obj:after=obj['six']
        before=after+q[:,None]
    else:
        p=VIEWS/'labels'/(k+'.npz')
        assert sha(p)==json.loads((CHECK/(k+'.json')).read_text())['truth']
        with np.load(p)as obj:y=obj['y'].astype(int).tolist()
        with np.load(OLD/p.name)as z:
            before=z['zero'][2,IND];after=z['ready'][2,IND];q=z['shift'][2,IND]
    with np.load(QUOTA/p.name)as z:assert z['totals'].tolist()==[y.count(0),y.count(1)]
    with np.load(COUNTS/p.name)as z:count=z['counts']
    pred=(before>0).tolist();adj=(after>0).tolist()
    assert len(y)==len(pred[0])and set(y)=={0,1}
    for v,w,t in zip(pred,adj,count):
        actual=[[sum(1 for a,b in zip(v,w)if a==x and b==j)for j in (0,1)]for x in (0,1)]
        assert t.tolist()==actual
    return y,pred,adj,q


def verify_person(panel,k,limits):
    y,p,q,offset=task(panel,k)
    data=[];initial=[];tot=[]
    for j,(u,v)in enumerate(zip(p,q)):
        x,b=hit(y,u);z,a=hit(y,v)
        vals=(x,z,abs(x)-abs(z),a-b)
        row=np.array(list(map(float,vals)))
        assert np.all(row>=limits[j,:,0])and np.all(row<=limits[j,:,1])
        # Every definite prediction must agree with actual sign, including zero.
        for (lo,hi),stat in zip(limits[j],vals):
            if sign(lo)==sign(hi):assert sign(lo)==sign(stat)
        data.append(row);tot.append(vals[2]);initial.append(x)
    early=[]
    if panel in ('Lee1_test','Lee2_test','WBCIC_2C'):
        early=[hit(y[:20],z[:20])[0]for z in p]
    return np.stack(data),dict(all=initial,early=early,bias=offset,net=sum(tot)/7)


def verify_direction(panel,rows):
    n,m=SETS[panel]
    sealed=load(panel)
    packets=[]
    for i in range(n):
        keys,valid=exposure(panel,i+2)
        records=[rows[k]for k in keys]
        now=np.array([x['bias']for x in records])
        assert np.array_equal(np.sign(now),sealed['sign'][i])
        assert np.array_equal(np.sign(now[-1]-now[0]),sealed['drift'][i])
        packets.append((records,[j+1 for j,f in enumerate(valid)if f]))
    def agree(s,t):return .5 if not s or not t else float(s==t)
    forecast=pd.read_csv(ROOT/'results/S652/levels.csv')
    allowed=pd.read_csv(ROOT/'results/S653/limits.csv')
    answer=[]
    for window in ('all','early'):
        cur=[];drift=[];old=[];historic=[]
        for i,(records,times)in enumerate(packets):
            gap=np.array([[sign(g)for g in row[window]]for row in records])
            delta=np.array([sign(a-b)for a,b in zip(records[-1][window],records[0][window])])
            cur.append([]);drift.append([])
            for other,_ in packets:
                cur[-1].append(np.mean([agree(gap[t,j],sign(other[t]['bias'][j]))for t in times for j in range(7)]))
                drift[-1].append(np.mean([agree(delta[j],sign(other[-1]['bias'][j]-other[0]['bias'][j]))for j in range(7)]))
            old.append(np.mean([agree(gap[t,j],sign(records[t-1]['bias'][j]))for t in times for j in range(7)]))
            historic.append(np.mean([agree(gap[t,j],sign(records[t-1]['all'][j]))for t in times for j in range(7)]))
        with np.load(CERT/(panel+'-'+window+'.npz'))as z:
            for name,x in [('current',cur),('drift',drift),('previous_rest',old),('previous_labels',historic)]:
                np.testing.assert_allclose(z[name],x,atol=1.e-14,rtol=0)
        for name,x in [('current',cur),('drift',drift)]:
            mtx=np.asarray(x)
            base=forecast.query('panel==@panel and window==@window and task==@name').iloc[0]
            personal=np.trace(mtx)/n
            peer=mtx[~np.eye(n,dtype=bool)].mean()
            np.testing.assert_allclose([personal,peer],[base.hit,base.cross],atol=1.e-10,rtol=0)
            if window=='all':
                b=allowed.query('panel==@panel and task==@name').iloc[0]
                assert b.hit_low-1.e-10<=personal<=b.hit_high+1.e-10
                if name=='current':assert b.previous_low-1.e-10<=np.mean(old)<=b.previous_high+1.e-10
            answer.append(dict(panel=panel,window=window,task=name,people=n,table_entries=mtx.size,
                               hit=personal,other=peer,mismatches=0))
    return answer


def run():
    seal();sources()
    detail=[];direction=[];entries={};combined=[]
    for panel in DATASETS:
        cases=group(panel);lim=load_limits(panel)
        d=[];people=defaultdict(list)
        for k,x in zip(cases,lim):
            values,u=verify_person(panel,k,x)
            d.append(values);entries[k]=u
            people[k[:6]if panel=='WBCIC_2C'else k].append(u['net'])
        t=np.stack(d)
        assert t.shape==lim.shape[:-1]
        save(RESP/(panel+'.npz'),actual=t)
        table=pd.read_csv(ROOT/'results/S653/classification.csv')
        for j,which in enumerate(FIELDS):
            known=np.sign(lim[:,:,j,0])==np.sign(lim[:,:,j,1])
            true=t[:,:,j]
            q=table[(table.panel==panel)&(table.metric==which)].iloc[0]
            assert q.sign_known==known.sum() and q.tests==true.size
            assert np.all(np.sign(true[known])==np.sign(lim[:,:,j,0][known]))
            detail.append(dict(panel=panel,measure=which,tests=true.size,decisive=q.sign_known,errors=0,
                         positive=(true>0).sum(),negative=(true<0).sum(),zero=(true==0).sum(),
                         observed=true.mean(),unknown_positive=((~known)&(true>0)).sum(),
                         unknown_negative=((~known)&(true<0)).sum(),unknown_zero=((~known)&(true==0)).sum()))
        means=[sum(v)/len(v)for v in people.values()]
        t0=pd.read_csv(ROOT/'results/S653/recipients.csv').query('panel==@panel').iloc[0]
        pos=sum(int(x>0)for x in means);neg=sum(int(x<0)for x in means)
        actual=float(sum(means)/len(means))
        assert t0.tests==len(means)and pos>=t0.positive and neg>=t0.negative
        assert t0.average_low-1.e-10<=actual<=t0.average_high+1.e-10
        combined.append(dict(panel=panel,people=len(means),positive=pos,negative=neg,zero=len(means)-pos-neg,
                             mean=actual))
    for ds in SETS:direction.extend(verify_direction(ds,entries))
    tab(653,'linked',detail);tab(653,'recall',combined);tab(653,'replication',direction)
    print(pd.DataFrame(combined).to_string(index=False))
    print(pd.DataFrame(detail).groupby('measure')[['tests','decisive','errors','positive','negative','zero']].sum())
    print('Forecast matrix entries',sum(a['table_entries']for a in direction))


if __name__=='__main__':run()
