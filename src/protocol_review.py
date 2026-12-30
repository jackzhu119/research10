"""Single-recording P300 audit. Folds are complementary holdouts.

Results with suffix Joint or 'joint' are intentionally exposed stress tests.
Only compare observations from the same fold. The conditional ledger is pooled
by eligible pair, other AUCs use equal fold weight. A held row never enters its
own fold's training totals. No fitting is done here.
"""
from fractions import Fraction
from functools import lru_cache
import re
import numpy as np
from count_ledger import Ledger,pairs,rate
from round_balance import balanced,stable_floor,fixed,intact,assign
from repeated_slots import keys,lookup,order,combined,expected
from temporal_folds import contact
from prior_readout import fold_sizes,fold_law

HEAD="truth,score,fold,cycle,command,slot,run,start"
FLOAT=re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')
INT=re.compile(r'0|[1-9][0-9]*')
MAX=10**12


def parse(text):
    """Strict CSV. The entire score column may be blank."""
    if len(text)>24000000:raise ValueError('Input too large')
    lines=text.lstrip('\uFEFF').strip().splitlines()
    if not 2<=len(lines)<=250001 or ','.join(x.strip()for x in lines[0].split(','))!=HEAD:
        raise ValueError('Need header '+HEAD+', at most 250000 events')
    values=[]
    for j,line in enumerate(lines[1:],2):
        row=[x.strip()for x in line.split(',')]
        if len(row)!=8:raise ValueError(f'Line {j} must have eight fields')
        if any(not INT.fullmatch(v)or int(v)>MAX for i,v in enumerate(row)if i!=1):
            raise ValueError(f'Line {j} has invalid IDs or labels')
        if row[1] and (not FLOAT.fullmatch(row[1])or not np.isfinite(float(row[1]))):
            raise ValueError(f'Invalid score in line {j}')
        values.append(row)
    columns=list(zip(*values))
    raw=columns[1]
    if any(raw)and not all(raw):raise ValueError('Missing scores')
    return {k:(np.asarray(z,float)if any(z)else None)if i==1 else np.asarray(z,np.int64)
            for i,(k,z)in enumerate(zip(HEAD.split(','),columns))}


def encode(data):
    count=len(data['truth'])
    columns=[data[k]if data[k]is not None else ['']*count for k in HEAD.split(',')]
    if any(len(z)!=count for z in columns):raise ValueError('Column size mismatch')
    return HEAD+'\n'+''.join(','.join(map(str,r))+'\n'for r in zip(*columns))


def cut(group,f):
    _,idx=np.unique(group,return_inverse=True)
    lower=np.full(idx.max()+1,f.max())
    upper=np.full(idx.max()+1,f.min())
    np.minimum.at(lower,idx,f);np.maximum.at(upper,idx,f)
    v=lower!=upper
    return int(v.sum()),int(v[idx].sum())


def area(y,z):
    return rate(pairs(y,z,np.zeros(len(y),int)))


def inspect(data,n,k,width):
    if type(width)!=int or not 1<=width<=MAX:raise ValueError('Use a positive window width in samples')
    y,x,f,c,b,s,r,t=(data[h]for h in HEAD.split(','))
    ledger=Ledger(y,f,c,n,k)
    if ledger.f.max()>=30:raise ValueError('At most 30 folds')
    if x is not None and (x.shape!=y.shape or not np.isfinite(x).all()):raise ValueError('Bad scores')
    j=np.lexsort((s,c))
    if not (s[j].reshape(-1,n)==np.arange(n)).all():raise ValueError('Each slot 0..n-1 once per cycle')
    for h in (b,r):
        a=h[j].reshape(-1,n)
        if not (a==a[:,:1]).all():raise ValueError('Cycle crosses a command or run')
    key=keys(b,s)
    support=np.bincount(key);pos=np.bincount(key,weights=y)
    stable=bool(((pos==0)|(pos==support)).all())
    hit,edges=contact(r,t,f,width)
    sc,sr=cut(c,f);sb,br=cut(b,f)
    out=dict(total=len(y),cycles=ledger.cycles,blocks=len(np.unique(b)),folds=len(np.unique(f)),
             splitCycles=sc,cycleRows=sr,splitBlocks=sb,blockRows=br,touch=int((hit>0).sum()),
             edges=edges,forced=int(ledger.certain.sum()),covered=0,conflict=0,wrong=0,stable=int(stable))
    values=[]
    for fold in np.unique(f):
        test=f==fold
        hold=y[test]
        if np.unique(hold).size!=2:raise ValueError('Every fold needs both roles')
        a,d,v=lookup(np.where(test,-1,y),key,n,k)
        visible=v>0;bad=visible&(a>0)&(a<d)
        out['covered']+=int(visible.sum());out['conflict']+=int(bad.sum())
        out['wrong']+=int((visible&~bad&(a!=hold*d)).sum())
        slots=order(a,d);quot=order(ledger.r[test],ledger.r[test]+ledger.s[test])
        row=dict(quota=area(hold,quot),lookup=area(hold,slots))
        if x is not None:
            w=x[test]
            row.update(eeg=area(hold,w),joint=area(hold,combined(slots,w)),quotaJoint=area(hold,combined(quot,w)))
        values.append(row)
    if out['covered']>br or (not sc and out['covered']!=br):raise ArithmeticError('Inconsistent split block count')
    for tag in values[0]:out[tag]=float(np.mean([z[tag]for z in values]))
    if x is not None:
        for tag,v in ledger.evaluate(x).items():
            if tag not in ('status','forced','weighted'):out[tag]=v if np.isfinite(v)else None
    return out


def replace(data,n,folds,seed=0,exact=True):
    """Use structural IDs only after validate-via-inspect. Strip obsolete scores."""
    idx=np.unique(data['cycle'],return_index=True)[1]
    b=data['command'][idx]
    keys0,count=np.unique(b,return_counts=True)
    if len(keys0)<folds:raise ValueError('Fewer commands than folds')
    if exact:
        plan=intact(count,folds,seed)
        z=assign(b,plan)
        labels=dict(zip(b,z))
    else:
        load=[0]*folds;labels={}
        for j in np.argsort(-count,kind='stable'):
            u=int(np.argmin(load));load[u]+=int(count[j])
            labels[keys0[j]]=u
    return dict(data,fold=np.array([labels[k]for k in data['command']]),score=None)


def plan(text,n,k,width,seed=0):
    data=parse(text)
    before=inspect(data,n,k,width)
    F=before['folds']
    if before['blocks']<F:return dict(before=before,after=None),None
    revised=replace(data,n,F,seed)
    after=inspect(revised,n,k,width)
    groups,count=np.unique(data['command'],return_counts=True)
    bound=fixed(count//n,balanced(before['cycles'],F),seed).exposed
    status=dict(before=before,after=after,exact_balanced_exposed_rounds=bound,
        whole_block_rounds=(np.bincount(revised['fold'])//n).tolist())
    return status,encode(revised)


@lru_cache(None)
def strat(C,R,n,k,p,q):
    law,plus,minus=fold_law(C,n,k,p,q)
    between=sum(m*(1 if i is None or i>1 else Fraction(1,2)if i==1 else 0)for i,m in law)
    return ((p*plus+q*minus)/(p+q),(Fraction(1,2)+(C-1)*between)/C,
             *expected(C//R,R,n,k,p,q,'event'))


def means(rows):
    return [float(sum(v)/len(v))for v in zip(*rows)]


def forecast(B,R,n,k,F):
    if (any(type(x)!=int for x in (B,R,n,k,F))or not 2<=F<=min(B,30)
        or not 0<k<n<=64 or B>10**6 or not 1<=R<=10**4 or B*R>10**8):
        raise ValueError('Check design counts')
    C=B*R;h=balanced(C,F);w=tuple(j*R for j in balanced(B,F))
    out={'cap':list(h),'wholeBlock':list(w),'rows':{},'N':C,'exposed':sum(j%R for j in h)}
    for mode,counts in [('event',h),('cycle',h),('block',w)]:
        memo={j:expected(B,R,n,k,j*k,j*(n-k),'round'if mode=='cycle'else mode)for j in set(counts)}
        out['rows'][mode]=means([memo[j]for j in counts])
    out['rows']['minimum']=means([stable_floor(R,j)for j in h])
    out['stratified']=means([strat(C,R,n,k,p,q)for p,q in fold_sizes(C,n,k,F)])
    return out
