"""S460 and S461. Locked Cattan heads, independent BI2015a EEG readout.
Cattan midranks use the clocks of OTHER pairs, without any role filter.
Gap likelihood lookup receives neither adaptation nor a target timing reference.
"""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab
from marker_inference import physical_scores,metrics
from terminal_observers import density
from interval_ranks import timing
from relative_times import OFFSETS,MIN_ROWS
from frozen_schedule import rotate
from paired_exposure import (routed,OUT as COEF,GROUPS,loadfile,exposures,subset,
        by_pair,compare,corrected)
from rotation_decomposition import save

OUT=BASE/'s460out'

def rates(a):
    lag=a.lag
    first=a.D[:,:11]
    front=np.where(first<=len(OFFSETS)-1-MIN_ROWS,first,0)
    ideal=np.column_stack([front,np.zeros(len(first),int)])
    rows=[]
    for j,name in enumerate(('first','second','clock','disjoint')):
        s=lag[:,j]
        target=ideal if j!=3 else np.zeros_like(ideal)
        rows.append(dict(dataset=a.g,mode=name,groups=len(first),events=s.size,observed=(s!=0).sum(),
                 expected=(target!=0).sum(),agreement=(s==target).sum(),
                 false_positive=((s!=0)&(s!=target)).sum(),missed=((s==0)&(target!=0)).sum()))
    return rows

def contrast(s,session,solo,partner=False):
    """Choose the designated stream in solo; equally weight both elsewhere."""
    if s.shape[1]!=2:raise ValueError('need two streams')
    if (solo & ~np.isin(session,[1,2])).any():raise ValueError('undocumented orientation')
    v=s.mean(1)
    q=np.flatnonzero(solo)
    v[q]=s[q,2-session[q] if partner else session[q]-1]
    return v

def marginalize(B,clean):
    # Preserve all chronological scores. Group only the post-fit contrast by
    # *physical routing ID*, with exact parity for already ordered sessions.
    if B.shape!=clean.shape or not np.all(np.sort(clean)==np.arange(12)):
        raise ValueError('cannot identify both families')
    h=clean//6
    avg=np.column_stack([B[h==j].reshape(-1,6).mean(1)for j in range(2)])
    return np.take_along_axis(avg,h,axis=1)

def infer_hidden(a,W,M):
    # No test role or group ID is read here. Session selects a documented
    # stream; all 12 scores are produced, independently of the target label.
    e=a.post@W['post']
    t=density(M['T'],M['Y'],a.lag)
    b=M['w']
    solo=(a.session!=0)&(a.g==GROUPS[0])
    f=contrast(e,a.session,solo);g=contrast(t[:,:2],a.session,solo)
    p=contrast(e,a.session,solo,True);h=contrast(t[:,:2],a.session,solo,True)
    A=f*b[0]
    B=g*b[1]
    clock=t[:,2]*b[1];disjoint=t[:,3]*b[1]
    # Marginalize the common time context over all assignments within
    # each family, yielding constant evidence within each six-way problem.
    neutral=marginalize(B,a.clean)
    common=(t[:,:2].mean(1)*b[1])[:,None]
    diff=b[0]*(e[:,0]-e[:,1])
    check=b[0]*e+common
    np.testing.assert_allclose(check[:,0]-check[:,1],diff,rtol=0,atol=1e-10)
    H=dict(uniform=np.zeros_like(f),eeg=f,timing=g,joint=A+B,clock=t[:,2],disjoint=t[:,3],
        joint_clock=A+clock,joint_disjoint=A+disjoint,marginalized=A+neutral,
        partner=p,partner_clock=h,partner_joint=p*b[0]+h*b[1],
        first_erp=e[:,0],first_time=t[:,0],second_erp=e[:,1],second_time=t[:,1],
        first_joint=b[0]*e[:,0]+b[1]*t[:,0],second_joint=b[0]*e[:,1]+b[1]*t[:,1])
    return H,float(abs(check[:,0]-check[:,1]-diff).max())

def relative(a,E,M):
    """No class outcomes or score-based selection in the timing reference."""
    u=np.empty(a.D.shape+(2,))
    reference=[]
    for q in np.unique(a.pair):
        J=a.pair==q
        v=(a.owner!=q)&(a.owner!=1)
        assert not np.any(np.isin(a.owner[v],a.pair[J]))
        u[J]=timing(a.ref[v],a.D[J])
        reference.append(v.sum())
    allpilot=a.owner==1
    pilot=timing(a.ref[allpilot],a.D)
    t=M['timing'];b=M['joint'];j=M['hybrid11']
    ix=rotate(a.source)
    assert np.all(a.pair[ix]==a.pair)
    Z=dict(uniform=np.zeros_like(E),eeg=E,timing=u@t,unweighted=u.sum(2),
             joint=b[0]*E+u@b[1:],interior=u[:,:,:1]@M['interior'],joint11=j[0]*E+u[:,:,0]*j[1],
             shifted=u[ix]@t,joint_shifted=b[0]*E+u[ix]@b[1:],pilot=pilot@t,pilot_joint=b[0]*E+pilot@b[1:])
    return Z,dict(min_reference=min(reference),max_reference=max(reference),pilot=allpilot.sum(),
                   paired_reference=len(a.ref),fixed_shifts=(ix==np.arange(len(ix))).sum())

def summarize(a,S,timing_type):
    c={k:physical_scores(*routed(a,q,a.role==1))['pair']for k,q in S.items()}
    if a.g==GROUPS[0]:
        for k,q in S.items():np.testing.assert_array_equal(physical_scores(q,a.role==1)['pair'],c[k])
    if timing_type=='wave':
        if np.max(abs(c['eeg']-c['marginalized']))>1.e-10:raise AssertionError('neutral changed choice')
        comparisons=[('timing','uniform','timing'),('joint','eeg','gain'),
                     ('joint_clock','joint_disjoint','replay'),('joint','joint_clock','actual_minus_clock'),
                     ('partner_joint','partner','partner_gain'),('marginalized','eeg','neutral')]
        public=['timing','gain','replay']
    else:
        comparisons=[('timing','uniform','timing'),('unweighted','uniform','label_free'),
                    ('joint','eeg','gain'),('joint11','eeg','gain11'),('joint','joint_shifted','agreement'),
                    ('pilot_joint','eeg','pilot_gain')]
        public=['timing','label_free','gain']
    out=[];effects=[]
    include=a.pair!=1
    options=[('nonpilot',include),('all',np.ones(len(a.pair),bool))]
    if a.g==GROUPS[0]:
        options+=[('solo',include&(a.session>0)),('cooperative',include&(a.session==0))]
    options+=[('matched',include&a.match),('clean',include&a.cleanfile),('chronological',include&a.chronological)]
    for name,mask in options:
        if not mask.any()or (name in ('matched','clean')and np.array_equal(mask,include)):continue
        info=dict(dataset=a.g,sample=name,groups=mask.sum(),files=len(set(a.source[mask])))
        b=by_pair(a,c,mask)
        r,d=compare(info,b,comparisons,460 if timing_type=='wave'else 461)
        out+=r;effects+=d
    pid=[v for v in effects if v['sample']=='nonpilot'and v['contrast']in public]
    assert len(pid)==3
    main=corrected(pid)
    return out,effects,main

def run(g):
    d=exposures(g)
    z=subset(d,d.good&(d.kind==1))
    W=loadfile(COEF/'erp.npz')
    M=loadfile(COEF/'timing.npz')
    K=loadfile(BASE/'s461out/Cattan_model.npz')
    H,err=infer_hidden(z,W,M)
    # Every exposure is retained for waveform-only inference regardless of stop.
    I=z.has_stop
    r=subset(z,I)
    J,diag=relative(r,H['eeg'][I],K)
    tab(460,g+'_lags',rates(subset(z,z.pair!=1)))
    tab(460,g+'_audit',[dict(dataset=g,eligible=len(z.pair),nonpilot=(z.pair!=1).sum(),nonpilot_pairs=len(set(z.pair)-{1}),
              ordinal_coverage=len(set(z.source)),explicit_supported=I.sum(),max_common_error=err,
              physical_scope='single',**diag)])
    for stage,name,a,S in [(460,'wave',z,H),(461,'ranks',r,J)]:
        assert all(np.isfinite(v).all()for v in S.values())
        save(OUT/(g+'_'+name+'.npz'),**S,pair=a.pair,session=a.session,ix=a.ix,role=a.role,clean=a.clean)
        results=summarize(a,S,name)
        for k,v in zip(['scores','effects','primary'],results):tab(stage,g+'_'+k,v)
        print(g,stage,pd.DataFrame(results[-1])[['contrast','pairs','groups','estimate','ci025','ci975','holm']].round(5).to_string(index=False))
        print({v['method']:round(v['estimate'],5)for v in results[0]if v['sample']=='nonpilot'})

if __name__=='__main__':
    for arg in sys.argv[1:]:run(arg)
