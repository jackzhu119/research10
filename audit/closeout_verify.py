"""Read-only final audit of reported units, test families and contrasts.

No study is added. Recompute exact two-sided sign probabilities using
integer binomial coefficients and an independent Holm implementation.
"""
import math,csv,hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SERIES=(475,552,675,682,685,687,690,713,715,720,725,726,727,728,739,743,746,748,752,753,
        755,757,759,763,764,769,774,775,776,777,778,779,780,782,784,785,786,787,788,790,792,793)
def rows(n,k='primary'):
    return list(csv.DictReader((ROOT/f'results/S{n}/{k}.csv').open(encoding='utf-8')))

def select(n,k='primary',**q):
    a=[r for r in rows(n,k)if all(r[t]==str(v)for t,v in q.items())]
    if len(a)!=1:raise ValueError((n,k,q,len(a)))
    return a[0]

def close(a,b):
    if not math.isclose(float(a),float(b),abs_tol=1.e-11,rel_tol=1.e-10):raise ValueError(a,b)

def exact(a,b):
    n=a+b
    return min(1,2*sum(math.comb(n,j)for j in range(min(a,b)+1))/(2**n))

def correction(p):
    # Max over all rank positions preceding (or equal to) the index.
    return [min(1.,max(v*(len(p)-i)for i,v in enumerate(sorted(p))if v<=w))for w in p]

def sign(n):
    k='tests'if n==552 else 'primary'
    rs=rows(n,k)
    if n==746:  # reciprocal direction was descriptive only
        assert all(r["subset"]=="primary" or r["p"]==r["holm"]=="" for r in rs)
        rs=[r for r in rs if r["subset"]=="primary"]
    raw=[];after=[];ps=[];nt=0
    for r in rs:
        a,b=next((int(r[l]),int(r[t]))for l,t in [('wins','losses'),('better','worse'),('higher','lower'),
            ('improved','worse'),('pos','neg'),('positive','negative')]if l in r and t in r)
        count=int(r['people' if n==475 else 'n'])
        assert 0<=a+b<=count
        if n!=475:
            u=next((r[y]for y in ['ties','tied','same','tie']if y in r),None)
            if u is not None:assert int(u)+a+b==count
        p=exact(a,b)
        v=float(next(r[j]for j in ('p_sign','p','p_raw')if j in r))
        if not math.isclose(p,v,rel_tol=1.e-8,abs_tol=1.e-25):
            raise ValueError((n,'raw',p,v))
        raw.append(abs(p-v));ps.append(p)
        after.append(float(r['p_holm' if n==552 else 'holm']))
        nt+=1
    calc=correction(ps)
    if any(not math.isclose(a,b,rel_tol=1.e-8,abs_tol=1.e-25)for a,b in zip(after,calc)):
        raise ValueError((n,'family',len(rs),list(zip(after,calc))[:2]))
    return dict(series='S'+str(n),table=k,tests=nt,
         max_raw_error=max(raw),max_holm_error=max(abs(a-b)for a,b in zip(after,calc)),
         sha256=hashlib.sha256((ROOT/f'results/S{n}/{k}.csv').read_bytes()).hexdigest())

def units():
    q=[select(376,'coverage',g=k,phase='Q')for k in ('DL','EL','TV')]
    assert sum(int(v['blocks'])for v in q)==sum(int(v['first_correct'])for v in q)==1796
    h={r['model']:float(r['estimate'])for r in rows(378,'commands')if r['g']=='LCD'and r['passes']=='10'}
    close(h['joint']-h['eeg'],select(378,'paired',g='LCD',passes=10,contrast='joint_minus_eeg')['estimate'])
    close(h['eeg'],h['sym_joint']);assert h['order']==1
    a=rows(752,'isolation')
    assert [sum(int(s[k])for s in a)for k in ('records','commands','grouped_links','forward_links')]==[216,6426,0,0]
    n=[r for r in rows(752,'comparison')if r['start']=='event'and r['end']=='command_cv']
    assert len(n)==6 and [sum(int(r[k])for r in n)for k in ('n','disjoint','opposite','comparisons')]==[164,26,81,1296]
    d=select(746,'online',model='position')
    assert int(d['device'])+int(d['recovered'])-int(d['spoiled'])==int(d['offline'])==1500
    for g,n0,n1 in [('Lee',26,26),('Won',27,14)]:
        r=select(779,'rank',panel=g,fold=0,before='joint',after='fresh_joint',base='current')
        assert int(r['people'])==n0 and int(r['lost'])==n1
        a=select(779,panel=g,left='joint',right='current')
        b=select(779,panel=g,left='fresh_joint',right='current')
        c=select(780,panel=g,left='fresh_refit',right='current')
        for t in (a,b,c):
            close(t['baseline'],a['baseline'])
            close(float(t['estimate'])-float(t['baseline']),t['change'])
    for method in ('none','forward','offline'):
        for comp in ('cut','suffix'):
            r=select('791QA','deadline',comparison=comp,method=method)
            u=[q for q in rows(790 if comp=='cut'else 791,'prefix' if comp=='cut'else 'same_length')
                   if q['method']==method and q['layout']=='all']
            assert sum(int(q['commands'])for q in u)==int(r['tested'])==3972
            assert sum(int(q['changed'])for q in u)==int(r['changed'])==(98 if method=='offline'else 0)
    for u in rows(792):
        close((1 if u['metric']=='brier_gain'else -1)*(float(u['history'])-float(u['expanded'])),u['change'])
    x=rows(793,'loss')
    assert sum(int(k['commands'])for k in x if k['budget']=='full')==6312
    assert sum(int(k['verified_credits'])for k in x)==315264
    for g in ['Lee','GIPSA','BCIAUT']:
        r={k['budget']:float(k['core'])for k in x if k['panel']==g}
        for t in rows(793):
            if t['panel']==g:close(r[t['left']]-r[t['right']],t['change'])
        for mode in ['reuse','refit']:
            ref=(select(719,'transfer',dataset=g,regime=mode)['own']if g!='BCIAUT'else
                 select(734,'controls',layout='frozen'if mode=='reuse'else mode)['credit'])
            close(ref,r['reuse'if mode=='reuse'else'full'])
    for key in ['cell','full','prefix','reload']:
        tot=select(712,'total',mode=key)
        for field in ('episodes','decisions','changed','bytes','frames20','frames244'):
            assert int(tot[field])==sum(int(v[field])for v in rows(712,'datasets')if v['mode']==key)
        assert int(tot['changed'])==0 and int(tot['decisions'])==362658
    print('Verified cohorts, totals, conditional gains, losses, seals and packet accounting')

def main():
    units()
    verified=[sign(n)for n in SERIES]
    dest=ROOT/'catalog/primary_checks.csv'
    with dest.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(verified[0]),lineterminator='\n');w.writeheader();w.writerows(verified)
    print('checked',len(verified),'tables',sum(s['tests']for s in verified),'exact p and Holm pairs')
if __name__=='__main__':main()
