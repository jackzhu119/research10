"""S347. Timeline, equality, menu and estimability checks without performance."""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr
from itertools import combinations
import pandas as pd
from conflict_sources import ROOT,BASE,pin,out as SOURCE
from clean_support import target,codes,clean
def reads():
    assert (ROOT.parent/'scratch/drive/jobs/Conflict-Source-345.reassembled').exists()
    for name in ['plos','sro']:
        catalog=pd.read_csv(ROOT/f'catalog/behavior_{name}.csv',index_col='file')
        for file,log in catalog.iterrows():
            p=SOURCE/file
            assert p.is_file()and pin(p)==log.sha256
            if name=='plos':
                j=int(file.split('.')[-2][1:])
                label=['colour','picture','letter1','letter2A','letter2B'][j-1]
                t=pd.read_csv(p,skipinitialspace=True,encoding='cp1252')
                b=t.columns.get_loc('PreviousCongruency')
                t=t.rename(columns={t.columns[b-1]:'rel',t.columns[b-2]:'irr',
                   'Participant':'id','Block':'block','Trial':'time'})
                t=t.sort_values(['id','block','time']).reset_index(drop=True)
                assert len(t)==5760 and t.id.nunique()==24
                assert np.all(t.time.to_numpy().reshape(-1,48)==np.arange(1,49))
                assert (t.rel.eq(t.irr)==t.Congruency.eq('con')).all()
                prev=t.groupby(['id','block']).Congruency.shift()
                assert t.PreviousCongruency[prev.notna()].eq(prev.dropna()).all()
                assert t.groupby(['id','block']).size().eq(48).all()
                assert set(t.Correctness).issubset([0,1,2,3])
                t['flag']=t.Correctness.eq(1)&~t.ExpectedResponse.eq(t.Response)
            else:
                label='sro_retest'if 'Retest'in file else 'sro'
                t=pd.read_csv(p,low_memory=False)
                t=t[t.exp_stage=='test'].rename(columns=dict(stim_color='rel',stim_word='irr',
                           worker_id='id',time_elapsed='time')).sort_values(['id','time']).reset_index(drop=True)
                t['block']=1
                assert (t.rel.eq(t.irr)==t.condition.eq('congruent')).all()
                assert t.groupby('id').size().eq(96).all()
                assert t.groupby('id').condition.apply(lambda x:x.eq('congruent').sum()).eq(48).all()
                t['flag']=False
            assert not t[['rel','irr','time','id','block']].isna().any().any()
            assert not t.duplicated(['id','block','time']).any()
            assert set(t.rel)==set(t.irr)
            yield label,t

def transitions(t,lag):
    n=96 if len(set(t.block))==1 else 48
    p=pd.factorize(t.id)[0]
    groups=t.groupby(['id','block']).ngroup().to_numpy()
    assert np.all(np.ptp(groups.reshape(-1,n),axis=1)==0)
    alphabet={w:j for j,w in enumerate(sorted(set(t.rel)))}
    z=t[['rel','irr']].apply(lambda s:s.map(alphabet)).to_numpy()
    i=np.arange(len(p)).reshape(-1,n)
    j=i[:,lag:].ravel();a=j-lag
    assert np.all(groups[j]==groups[a])
    return np.c_[z[a],z[j]],p[j],j

def matrix(x,d,p=None):
    blocks=[];n=len(x)
    for cols in combinations(range(4),d):
        blocks.append(np.unique(x[:,cols],axis=0,return_inverse=True)[1].ravel())
    if p is not None:blocks.append(np.unique(p,return_inverse=True)[1])
    offset=0;col=[]
    for z in blocks:
        col.extend(z+offset);offset+=max(z)+1
    return coo_matrix((np.ones(len(col)),(np.tile(np.arange(n),len(blocks)),col)),shape=(n,offset)).tocsr()

def projection(x,d,p=None):
    if len(x)==0 or len(set(codes(x)))<4:return None,0.,0.
    A=matrix(x,d,p);y=target(x)
    # Regression on indicators including every margin. Repetitions are
    # retained as rows. This corresponds to mass proportional to frequency.
    r=lsmr(A,y,atol=2.e-14,btol=2.e-14,maxiter=10*max(A.shape))
    if r[1]not in [1,2,4,5]:raise ArithmeticError(r[1])
    u=y-A@r[0];norm=np.linalg.norm(u)
    if norm<1.e-7:
        assert np.max(abs(u))<1.e-8
        return None,norm,np.max(abs(u))
    assert norm>1.e-5
    w=u/(u@y)
    err=np.max(abs(A.T@w))
    assert err<1.e-7 and abs(w@y-1)<1.e-9
    return w,norm,err

def structure(label,t,lag):
    x,p,j=transitions(t,lag);good=clean(x)
    n=len(np.unique(p));obs=x[good];pid=p[good]
    c=np.bincount(codes(obs),minlength=4)
    desc=dict(study=label,people=n,lag=lag,letters=t.rel.nunique(),
      menus=t[['rel','irr']].drop_duplicates().shape[0],total=len(x),usable=good.sum(),
      transitions=len(np.unique(obs,axis=0)),flags=t.flag.sum(),
      II=c[0],IC=c[1],CI=c[2],CC=c[3])
    rows=[]
    for d in [3,2]:
        individual=[]
        for person in range(n):
            h=obs[pid==person]
            if not len(h):continue
            a,b,q=projection(h,d)
            if a is not None:individual.append((len(h)*(a@a),np.sum(abs(a))))
        for shift in [False,True]:
            a,norm,err=projection(obs,d,pid if shift else None)
            rows.append(dict(study=label,lag=lag,degree=d,participant_offsets=shift,people=n,
                      individual=len(individual),median_cost=np.median([v[0] for v in individual])if individual else np.nan,
                      pooled=a is not None,residual_norm=norm,certificate_error=err,
                      pooled_cost=len(obs)*(a@a)if a is not None else np.nan,
                      pooled_absolute_weights=np.sum(abs(a))if a is not None else np.nan))
    return desc,rows
def run():
    out=ROOT/'results/S347';out.mkdir(exist_ok=True)
    a=[];b=[]
    for label,t in reads():
        for lag in [1,2]:
            u,v=structure(label,t,lag);a.append(u);b.extend(v)
    a=pd.DataFrame(a);b=pd.DataFrame(b)
    a.to_csv(out/'structure.csv',index=False);b.to_csv(out/'identification.csv',index=False)
    print(a.to_string(index=False))
    print(b[b.participant_offsets][['study','lag','degree','individual','pooled','pooled_cost']].round(4).to_string(index=False))
if __name__=='__main__':run()
