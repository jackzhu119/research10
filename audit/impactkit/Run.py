"""Offline entry points. Examples in Guide.txt. No downloader or network service."""
import argparse,sys,io,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'Tools'))
import numpy as np


def read(p):
    return Path(p).read_text(encoding='utf-8-sig')


def output(p,b):
    with Path(p).open('xb')as f:f.write(b)


def jsonable(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,(np.integer,np.floating,np.bool_)):return o.item()
    raise TypeError(type(o))


def audit(path,n,k,width,compare=None,save=None):
    import protocol_review as review
    from count_selection import compare as paired
    text=read(path);z=review.parse(text)
    result,revision=review.plan(text,n,k,width)
    if compare:
        b=review.parse(read(compare))
        for key in z:
            if key!='score'and not np.array_equal(z[key],b[key]):raise ValueError('Unmatched '+key)
        if b['score']is None or z['score']is None:raise ValueError('Two complete score streams required')
        result['selection']=paired(z['truth'],z['fold'],z['cycle'],n,k,z['score'],b['score'])
    if save:
        if revision is None:raise ValueError('Too few complete commands for this fold count')
        output(save,revision.encode('utf-8'))
    return result


def command(path,K,reverse=False):
    from command_gain import learn,predict,credit,contrast,NAMES,validate
    if not 2<=K<=256:raise ValueError('Use 2 to 256 candidates')
    rows=list(csv.reader(io.StringIO(read(path))))
    if not rows or rows.pop(0)!=['person','phase','position','target','first','eeg']:
        raise ValueError('Invalid column names')
    if not rows or any(len(r)!=6 for r in rows):raise ValueError('Six columns required')
    u,h,t,y=[np.array([int(r[k])for r in rows])for k in range(4)]
    f=np.zeros((len(u),K),int)
    for i,r in enumerate(rows):
        q=[int(k)for k in r[4].split()]
        if not q or min(q)<0 or max(q)>=K or len(set(q))<len(q):raise ValueError('Invalid first set')
        f[i,q]=1
    validate(u,h,t,f)
    ref=np.unique(u)[int(reverse)::2];b=np.isin(u,ref)
    if b.all():raise ValueError('No test subjects')
    c,v=learn(u[b],h[b],t[b],y[b],f[b])
    z,s=predict(u[b],h[b],t[b],y[b],u[~b],h[~b],t[~b],f[~b])
    a=credit(z,y[~b])
    def avg(x):return np.mean([x[u[~b]==i].mean(0)for i in np.unique(u[~b])],0)
    out=dict(reference_people=len(ref),test_people=len(np.unique(u[~b])),test_commands=len(a),
             rule=NAMES[c],internal=dict(zip(NAMES,v)),held=dict(zip(NAMES,avg(a))),
             coverage=avg(s),remaining=1-avg(a[:,c]))
    if any(r[5].strip()for r in rows):
        e=np.array([float(r[5])for r in rows])
        if not np.isfinite(e).all()or np.any((e<0)|(e>1)):raise ValueError('Invalid credit')
        out.update(dict(zip(('eeg','baseline','room','net','positive','negative'),
                     contrast(u[~b],e[~b],a[:,c]).mean(0))))
    return out



def layout(path,save=None):
    from fold_counterbalance import allocate,forecast,assess
    import re
    rows=list(csv.reader(io.StringIO(read(path).strip())))
    if len(rows)<3:raise ValueError('At least two complete participants required')
    h=[v.strip()for v in rows[0]]
    if h[:2]!=['person','fold']or len(h)<3 or not h[2]:
        raise ValueError('Expected person,fold,q0,q1,... or person,fold,t0,t1,...')
    kind=h[2][0]
    if kind not in 'qt'or h[2:]!=[f'{kind}{j}'for j in range(len(h)-2)]:
        raise ValueError('Use consecutive fields starting at 0')
    a=rows[1:]
    if any(len(r)!=len(h)or any(not re.fullmatch(r'0|[1-9]\d{0,9}',s.strip())or int(s)>10**9 for s in r)for r in a):
        raise ValueError('Use a complete table of nonnegative integers')
    v=np.array(a,dtype=np.int64)
    u=v[:,0];f=v[:,1];z=v[:,2:]
    if len(np.unique(u))!=len(u):raise ValueError('One row per person')
    if kind=='t':
        if save:raise ValueError('Observed data are read-only')
        return assess(z,f)
    L=z.sum(1)
    if np.ptp(L)or L[0]<=0:raise ValueError('Each person must have the same positive total')
    if L.sum()>2500000:raise ValueError('Use fold_counterbalance directly for large matrices')
    x=np.stack([np.repeat(np.arange(len(t)),t)for t in z])
    answer=forecast(x,f)
    if save:
        plan=allocate(x,f)
        b=io.StringIO();c=csv.writer(b,lineterminator='\n')
        c.writerow(['person','fold']+[f't{i}'for i in range(x.shape[1])])
        c.writerows(np.column_stack([u,f,plan]))
        output(save,b.getvalue().encode('ascii'))
    return answer


def quiet(bits):
    from quiet_risk import disagreement
    v=np.array([int(c)for c in ''.join(bits.split())])
    p=disagreement(v)
    return dict(outputs=len(v),left=int((v==0).sum()),right=int(v.sum()),
          first_to_check=('left'if p[0]>p[1]else'right'if p[1]>p[0]else'none'),
          cue_disagreement=p)


def bipolar(p):
    from reserve_site import select,METHODS
    from bipolar_choice import choose
    with np.load(p,allow_pickle=False)as d:
        x=d['x'];y=d['y'];c=d['command'];names=list(map(str,d['sites']))
        if (len(set(names))!=len(names)or len(names)!=x.shape[1]or not 3<=len(names)<=64):
            raise ValueError('Expect 3 to 64 unique measured sites')
        run=d['run']if 'run'in d else None
    e,v,w=choose(x,y,c,seed=725,run=run)
    t,idx,policy=select(x,y,c,seed=725,run=run)
    return dict(criterion='calibration only',pairs=len(e),calibration_auc=v.mean(0).max(),
            core=[[names[k]for k in z]for z in e[w>0]],
            options={m:[dict(sites=[names[k]for k in t[j]],weight=q[j])for j in np.flatnonzero(q)]
                     for m,q in policy.items()})


def scatter(x):
    from scipy.linalg import helmert
    from rest_mdm import normalize
    x=np.asarray(x)
    if (x.ndim!=3 or x.dtype.kind not in 'fiu'or min(x.shape)<1 or
          not np.isfinite(x).all()or x.shape[1]<5 or x.shape[2]<2):
        raise ValueError('Expected trial by site by time arrays of finite prefiltered samples')
    a=x.astype(float)
    z=helmert(a.shape[1])@(a-a.mean(-1,keepdims=True))
    c=z@z.swapaxes(-1,-2)
    if (np.trace(c,axis1=1,axis2=2)<=0).any():raise ValueError('No usable contrasts')
    return normalize(c)


def compile_mask(path,save,kind):
    from portable_masks import MaskBank
    with np.load(path,allow_pickle=False)as d:
        names=tuple(map(str,d['sites']));x=d['x'];y=d['y'];a=d['masks']
        if (a.ndim!=2 or a.shape[1]!=len(names)or x.shape[1]!=len(names)
                or not np.isin(a,[0,1]).all()):raise ValueError('Invalid retained-site masks')
        arms=[tuple(n for n,z in zip(names,row)if z)for row in a]
    bank=MaskBank.fit(scatter(x),y,names,arms,kind)
    blob=bank.serialize()
    np.testing.assert_array_equal(MaskBank.restore(blob).packed,bank.packed)
    output(save,blob)
    return dict(masks=len(arms),kind=kind,parameters=len(bank.packed),bytes=len(blob))


def score(path,model):
    from portable_masks import MaskBank
    from precision_cache import PrecisionCache,rounded_provider
    from refinement import packets,read as unpack
    bank=MaskBank.restore(Path(model).read_bytes())
    with np.load(path,allow_pickle=False)as d:
        s=tuple(map(str,d['sites']));x=scatter(d['x'])
    gold=bank.score(x,s)
    service=PrecisionCache(bank.sites,s,bank.kind,rounded_provider(bank))
    responses=[service.step(a,s)for a in x]
    np.testing.assert_array_equal([v.positive for v in responses],gold>0)
    first,patch=packets(bank,s)
    actual=unpack(first,patch)
    np.testing.assert_array_equal(actual.view('u4'),bank.coefficients(s).astype(np.float32).view('u4'))
    return dict(positive=(gold>0).astype(int),checked=len(x),bits=[v.bits for v in responses],
                prefix_octets=len(first),patch_octets=len(patch or b''))


def replay(path):
    from deadline_review import analyze
    return analyze(read(path))


def main():
    from protocol_review import forecast
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='action',required=True)
    a=s.add_parser('replay');a.add_argument('path')
    a=s.add_parser('layout');a.add_argument('path');a.add_argument('--save')
    a=s.add_parser('forecast')
    for k in ['B','R','n','k','F']:a.add_argument(k,type=int)
    a=s.add_parser('audit')
    a.add_argument('path')
    for k in ['n','k','width']:a.add_argument(k,type=int)
    a.add_argument('--compare');a.add_argument('--save')
    a=s.add_parser('command');a.add_argument('path');a.add_argument('K',type=int)
    a.add_argument('--reverse',action='store_true')
    a=s.add_parser('quiet');a.add_argument('bits')
    a=s.add_parser('bipolar');a.add_argument('p')
    a=s.add_parser('compile');a.add_argument('path');a.add_argument('save')
    a.add_argument('--kind',choices=['csp','tangent'],default='tangent')
    a=s.add_parser('score');a.add_argument('path');a.add_argument('model')
    d=vars(p.parse_args());name=d.pop('action')
    funcs=dict(replay=replay,layout=layout,forecast=forecast,audit=audit,command=command,quiet=quiet,bipolar=bipolar,compile=compile_mask,score=score)
    try:print(json.dumps(funcs[name](**d),allow_nan=False,default=jsonable,indent=2))
    except (OSError,KeyError,ValueError,ArithmeticError)as error:p.error(str(error))


if __name__=='__main__':main()
