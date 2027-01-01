"""Does knowledge of the actual end identify the device's likely selection?
All probabilities were fixed without accessing prompts or recorded outputs.
"""
from terminal_clock import (BASE,ROOT,tab,panel,kb,digest,save,np,pd,PANELS,CAP,
                           VIEWS,OUT,jobs,name,source,snapshot)
from layout_readout import paired,correct

MEASURED=BASE/'s760evaluation'
FOCUS=[('J','PB'),('J','RC'),('H','CBGazeNo'),('M','CB')]


def answers(r):
    if r['panel']in 'JHI':
        t=panel.frame(r);y,b=panel.truth(r)
        if r['phase']=='Test':
            assert t.valid.all()and not t.coordinate_mismatch.any()and t.coordinate_known.all()
        return y,b,t.code.to_numpy(int)
    x=kb.read(r['record'],True)
    return x['cue'],x['y'],x['action']


def inspect(r):
    with np.load(name(r))as f:
        z=f['member'];v=f['vote'];k=f['k'];n=f['length'];width=f['width']
        assert f['views'].tolist()==list(VIEWS)
    y,b,o=answers(r)
    assert len(y)==len(k)
    g=r['panel'];c=r['condition'];live=r['phase']=='Test'
    offset=0
    for j,(m,t,stop)in enumerate(source(r)):
        assert len(m)==n[j]and k[j]>=0
        h=int(k[j]);L=m.shape[1]
        assert t[h]+205<=stop and t[h]+208<=stop
        assert h+1==len(m)or t[h+1]+205>stop
        np.testing.assert_array_equal(z[j,0],m[h])
        np.testing.assert_array_equal(b[offset:offset+len(m)],m[:,y[j]])
        mm=m.sum(1)
        offset+=len(m)
        data=dict(panel=g,phase=r['phase'],condition=c,person=r['person'],session=r['session'],
            file=r['index'],action=j,choices=L,flashes=len(m),width=width[j],
            cap=int(len(m)==CAP[g])if g in CAP and live else -1,
            wrong=int(y[j]!=o[j])if live else np.nan)
        for u,a in [('cue',y[j])]+([('issued',o[j])]if live else []):
            flag=m[:,a];vote=flag/mm
            np.testing.assert_allclose(z[j,:,a],[flag[h],flag.mean(),flag[-1],flag[0],1],atol=1.e-13,rtol=0)
            np.testing.assert_allclose(v[j,:,a],[vote[h],vote.mean(),vote[-1],vote[0],1/L],atol=1.e-13,rtol=0)
            for i,label in enumerate(VIEWS):
                data[u+'_hit_'+label]=z[j,i,a]
                data[u+'_top_'+label]=v[j,i,a]
        if live:
            for i in VIEWS[:2]:
                data['output_minus_target_'+i]=data['issued_hit_'+i]-data['cue_hit_'+i]
        yield data
    assert offset==len(b)


def aggregate(groups,num=760,focus=FOCUS,out=MEASURED):
    seals=pd.read_csv(ROOT/f'results/S{num}/seal.csv').set_index('panel')
    for g in groups:assert snapshot(g)==seals.loc[g].to_dict()
    d=pd.DataFrame([z for g in groups for a in jobs(g)for z in inspect(a)])
    out.mkdir(exist_ok=True)
    f=out/'actions.csv';d.to_csv(f,index=False)
    t=d[d.phase=='Test']
    if num==760:assert len(t)==5478 and t.wrong.sum()==(1926-1694)+(1812-1275)+343
    tests=[];diagnostics=[];mistakes=[];capped=[]
    for (g,c,ph),a in d.groupby(['panel','condition','phase']):
        b=a.groupby('person').mean(numeric_only=True)
        meta=dict(panel=g,condition=c,phase=ph,people=len(b),actions=len(a),
            positions=a.choices.iloc[0],mean_width=b.width.mean())
        for u in ['cue']+(['issued']if ph=='Test'else []):
            for h in ['hit','top']:
                q=b[[u+'_'+h+'_'+k for k in VIEWS]].copy()
                q.columns=VIEWS
                diff=q['available']-q['same_run']
                r=dict(**meta,outcome=u,metric=h,**q.mean().to_dict(),**paired(diff,760))
                if ph=='Test'and (g,c)in focus and (u,h)in [('issued','hit'),('cue','top')]:
                    tests.append(r.copy())
                r.pop('p');diagnostics.append(r)
        if ph=='Test':
            w=a[a.wrong==1]
            z=w.groupby('person').mean(numeric_only=True)
            count=w.output_minus_target_available
            mistakes.append(dict(**meta,errors=len(w),people_with_errors=len(z),
               issued_option_in_mask=int(w.issued_hit_available.sum()),
               target_in_mask=int(w.cue_hit_available.sum()),
               issued_only=int((count>0).sum()),target_only=int((count<0).sum()),
               both_or_neither=int((count==0).sum()),output=z.issued_hit_available.mean(),
               target=z.cue_hit_available.mean(),difference=z.output_minus_target_available.mean(),
               random_difference=z.output_minus_target_same_run.mean(),
               contribution=b.output_minus_target_available.mean()))
            if g in CAP:
                for level,h in a.groupby('cap'):
                    q=h.groupby('person').mean(numeric_only=True)
                    capped.append(dict(panel=g,condition=c,at_max=level,actions=len(h),n=len(q),
                        output=q.issued_hit_available.mean(),expected_output=q.issued_hit_same_run.mean(),
                        intended=q.cue_hit_available.mean(),expected_intended=q.cue_hit_same_run.mean(),
                        wrong=q.wrong.mean()))
    assert len(tests)==2*len(focus)
    correct(tests)
    for k,a in [('primary',tests),('controls',diagnostics),('errors',mistakes),('cap',capped),
                ('readout',[digest([f])])]:
        if a:tab(num,('clock_'if num==762 else '')+k,a)
    print(pd.DataFrame(tests)[['panel','condition','outcome','metric','available','same_run','last',
            'first','n','change','lo','hi','wins','losses','ties','holm']].round(6).to_string(index=False))
    print(pd.DataFrame(mistakes)[['panel','condition','errors','issued_only','target_only','output',
           'target','difference','random_difference']].round(4).to_string(index=False))


if __name__=='__main__':aggregate(PANELS)
