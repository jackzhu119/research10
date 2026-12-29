"""S612. Audit actual bar feedback rules from public per-tick traces.
Only the recorded values or a relabelling of the same two settings are used.
A terminal xx2 is treated as a nonhit, not labelled as a timeout from code alone.
"""
import sys,zipfile,io
import numpy as np
import pandas as pd
from tess_features import data,CHECK,BASE,ROOT,Parts,tab
from tess_gdf import log_fields
from rotation_decomposition import save

TRACE=BASE/'s612trace'
SETS=('same','cross')


def million(x,m):
    a=np.rint(x*m)
    if not np.isfinite(a).all() or np.max(abs(a-x*m))>2.e-5:
        raise ValueError('More digits than the text protocol')
    return a.astype('int64')


def parse(blob,raw):
    lines=blob.decode('latin1').splitlines()
    if lines[0].lower().split()!=['time','lh','rh']:raise ValueError('column order')
    z=np.loadtxt(io.StringIO('\n'.join(lines[1:])))
    if z.ndim!=2 or z.shape[1]!=3:raise ValueError('text dimensions')
    ticks=np.flatnonzero((z[:,0]>=7000)&(z[:,0]==z[:,1])&(z[:,0]==z[:,2]))
    cue=(raw['y'].astype(int)+769)*10
    marker=np.stack([cue+1,cue+raw['result']],axis=1).reshape(-1)
    if not np.array_equal(z[ticks,0],marker):raise ValueError('marker mismatch')
    start,stop=ticks[::2],ticks[1::2]
    if not (stop>start+1).all():raise ValueError('empty probability sequence')
    length=stop-start-1
    v=[z[i+1:j]for i,j in zip(start,stop)]
    obs=np.concatenate(v)
    if np.any(obs[:,1:]<0) or np.any(obs[:,1:]>100):raise ValueError('probability domain')
    terminal=z[stop-1]
    delay=abs(terminal[:,0]-(raw['end']-raw['execution'])/512.)
    return dict(p=million(obs[:,1:],10000),time=million(obs[:,0],1000),length=length,
                duration=terminal[:,0],column_error=abs(obs[:,1:].sum(1)-100).max(),
                count=len(obs),timing_error=delay.max(),
                nonmonotone=sum(np.sum(np.diff(a[:,0])<0)for a in v))


def audit(values,theta,y,codes):
    """All probabilities and thresholds use integer millionths. Ties retained."""
    end=np.cumsum(values['length'])-1
    p=values['p']
    eq=p==theta
    on=(p>=theta)
    simultaneous=on.sum(1)>1
    crossed=on.any(1)
    hit=np.where(crossed[end],np.argmax(on[end],axis=1),-1)
    hit[simultaneous[end]]=-2
    prior=crossed.copy();prior[end]=False
    early=np.maximum.reduceat(prior,np.r_[0,end[:-1]+1])
    actual=codes==3
    correct=hit==y
    miss=(hit>=0)&~correct
    a=dict(hits=int(correct.sum()),wrong=int(miss.sum()),expired=int((hit==-1).sum()),
           ties=int(eq[end].any(1).sum()),any_equal=int(eq.any(1).sum()),
           both=int(simultaneous[end].sum()),early=int(early.sum()),
           agree=int((correct==actual).sum()),bad=int((correct!=actual).sum()),
           truth_pos=int(actual.sum()),inverted=int(np.sum(miss&actual)),
           before_timeout=int(np.sum((hit==-1)&(values['duration']<7))),
           fast_ends=int(np.sum((values['duration']<7)&~actual)))
    for k in [0,1]:
        a[f'h{k}']=int(((y==k)&correct).sum())
        a[f'w{k}']=int(((y==k)&miss).sum())
        a[f't{k}']=int(((y==k)&(hit==-1)).sum())
    return a,hit


def lookup(e,names,stem):
    a=stem+'.log';b=stem+'_probabilities_log.txt'
    if a in names and b in names:return a,b,'exact'
    # Some recording clocks differ between the raw run and its text sidecar.
    prefix=stem[:-17]
    left=[n for n in names if n.startswith(prefix)and n.endswith('.gdf')]
    right=[n for n in names if n.startswith(prefix)and n.endswith('.log')]
    if len(left)==len(right)==1 and right[0][:-4]+'_probabilities_log.txt'in names:
        return right[0],right[0][:-4]+'_probabilities_log.txt','same_run'
    # A single participant-ID token can differ at file level. Do not
    # leave the parent subject/session or drop the full run timestamp.
    prefix=stem.rsplit('/',1)[0]+'/'
    token=stem.rsplit('__',1)[-1]
    g=[n for n in names if n.startswith(prefix)and n.endswith(token+'.gdf')]
    nearby=[n for n in names if n.startswith(prefix)and n.endswith(token+'.log')]
    if len(g)==len(nearby)==1 and nearby[0][:-4]+'_probabilities_log.txt'in names:
        return nearby[0],nearby[0][:-4]+'_probabilities_log.txt','same_time'
    return None,None,'no_match'


def record(z,names,row):
    info={k:getattr(row,k) for k in ['d','j','code','person','session','day','aligned','cue','target']}
    if row.aligned!=1:return dict(**info,status='unaligned')
    item=z.infolist()[row.j]
    stem=item.filename[:-4]
    a,b,link=lookup(item,names,stem)
    info['link']=link
    if a is None:return dict(**info,status='missing')
    with np.load(CHECK/f'd{row.d}'/(row.code+'.npz'))as w:raw={k:w[k]for k in w.files}
    cfg=log_fields(z.read(a))
    aliases=0
    for side in ('lh','rh'):
        old=side+'_threhsold_wronghits'
        if old in cfg:
            new=side+'_wronghits'
            if new in cfg and cfg[new]!=cfg[old]:return dict(**info,status='inconsistent wrong counts')
            cfg[new]=cfg[old]
            aliases+=1
    info['legacy_spelling']=int(aliases!=0)
    fields=['lh_threhsold_hits','rh_threhsold_hits','lh_wronghits','rh_wronghits',
            'detectionthresholdlh','detectionthresholdrh','timeout']
    if not all(k in cfg for k in fields):return dict(**info,status='fields')
    try:values=parse(z.read(b),raw)
    except (ValueError,IndexError)as exc:return dict(**info,status=str(exc)[:64])
    y=raw['y'].astype(int)
    codes=raw['result']
    obs=np.array([np.sum((y==i)&(codes==3))for i in [0,1]])
    loghit=np.array([cfg[k]for k in fields[:2]])
    logmiss=np.array([cfg[k]for k in fields[2:4]])
    theta=million(np.array([cfg[k]for k in fields[4:6]]),1e6)
    info.update({k:v for k,v in values.items()if np.ndim(v)==0})
    info.update(n=len(y),hit=obs.sum(),end2=int((codes==2).sum()),end4=int((codes==4).sum()),
             wrong=logmiss.sum(),timeout_s=cfg['timeout'],
             unequal_criteria=int(theta[0]!=theta[1]),unequal_hits=int(obs[0]!=obs[1]),
             unequal_wrong=int(logmiss[0]!=logmiss[1]),hits_match=int(np.array_equal(loghit,obs)),
             hits_cross=int(np.array_equal(loghit[::-1],obs)),latency_min=values['duration'].min())
    outputs={}
    for label,t in zip(SETS,[theta,theta[::-1]]):
        s,resp=audit(values,t,y,codes)
        outputs[label]=resp
        wrong=np.array([s['w0'],s['w1']])
        s['match_wrong']=int(np.array_equal(wrong,logmiss))
        s['cross_wrong']=int(np.array_equal(wrong,logmiss[::-1]))
        s['ok']=int(s['bad']==0 and s['both']==0)
        s['first']=int(s['ok'] and s['early']==0)
        info.update({f'{label}_{k}':v for k,v in s.items()})
    save(TRACE/f'd{row.d}'/(row.code+'.npz'),**outputs,**values,criteria=theta)
    return dict(**info,status='available')


def summary(r):
    q=r[r.status=='available']
    print(r.status.value_counts().to_dict(),flush=True)
    if q.empty:return
    print('runs',len(q),'criteria unequal',q.unequal_criteria.sum(),'different hits',q.unequal_hits.sum(),
          'opposite hit totals',q.hits_cross.sum(),'same hit totals',q.hits_match.sum(),flush=True)
    for name in SETS:
        print(name,{k:int(q[name+'_'+k].sum())for k in ['bad','early','ties','both','ok','wrong','expired','cross_wrong']},flush=True)
    print('max errors',q.timing_error.max(),q.column_error.max(),'nonmonotone',q.nonmonotone.sum(),flush=True)


def run(d):
    w=data(d)
    with zipfile.ZipFile(Parts(d))as z:
        names=set(z.namelist())
        r=pd.DataFrame([record(z,names,row)for row in w[w.kind=='online'].itertuples()])
    TRACE.mkdir(exist_ok=True)
    r.to_csv(TRACE/f'summary{d}.csv',index=False)
    summary(r)


if __name__=='__main__':
    for d in sys.argv[1:]:run(int(d))
