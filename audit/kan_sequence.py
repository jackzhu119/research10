"""S358. Assignment and coding support, without any response comparisons.

A match of a color word to the displayed ink is a physical definition
here. A match to a study label can be a different variable and is never
replaced in the author's files. If ink match is a function solely of
word on observed support, its product with any previous condition is a
function missing the present ink. Its coefficient cannot be separated
from an unrestricted nuisance missing a single feature. This statement
does not require a response model for the published analyses.
"""
import hashlib,re,pandas as pd,numpy as np
from kan_materials import OUT
from replication_files import ROOT,BASE,folder,digest
DICT={'sárga':'yellow','kék':'blue','zöld':'green','barna':'brown','narancs':'orange',
      'piros':'red','lila':'purple','#cccc00':'yellow'}
def norm(s):
    z=str(s)
    if 'Ã'in z:z=z.encode('latin1').decode('utf8')
    return DICT.get(z,z)
def scripts(j):
    p=OUT/f"kan-repl-exp-{j}{'-hun' if j>1 else ''}.txt"
    c=pd.read_csv(ROOT/'catalog/replication_KanMaterials.csv').set_index('name')
    row=c.loc[p.with_suffix('.osexp').name]
    assert digest(p.with_suffix('.osexp'))==row.sha256
    s=p.read_text()
    assert 'color="[stim_color]"'in s and 'text="[stimulus]"'in s
    for name,body in re.findall(r'^define loop (.+)$([\s\S]+?)(?=^define |\Z)',s,re.M):
        if not name.startswith('trial_loop'):continue
        assert re.search(r'set order sequential\b',body)
        q={}
        for a,k,v in re.findall(r'setcycle (\d+) (\w+) "?([^"\n]+)"?',body):
            q.setdefault(int(a),{})[k]=v.strip()
        assert sorted(q)==list(range(len(q)))
        h=[];pos=[]
        for i,x in sorted(q.items()):
            if x.get('procedure','').lower()in ['stroop','procstroop']:
                h.append((norm(x['stim_color']),norm(x['stimulus']),x['stim_type'].lower()))
                pos.append(i)
        yield name,tuple(h),np.array(pos)

def table(j):
    tag='KanRaw'
    f=folder(tag)/f'Kan_Raw_Exp{j}_data.tsv'
    assert digest(f)==pd.read_csv(ROOT/'catalog/replication_KanRaw.csv').set_index('name').at[f.name,'sha256']
    fields=['lab','filename','subject_nr','procedure','stim_color','stimulus','stim_type',
            'count_stroop_sequence','time_Stimulus']+(['experiment_part']if j>1 else [])
    x=pd.read_csv(f,sep='\t',usecols=fields,low_memory=False)
    if j==1:y=x[x.procedure=='ProcStroop'].copy()
    else:y=x[(x.experiment_part=='test')&(x.procedure=='stroop')].copy()
    for c in ['stim_color','stimulus']:y[c]=y[c].map(norm)
    y['nominal']=y.stim_type.str.lower()
    return x,y
def check_table(u):
    a=u.stim_color.map(norm);b=u.stimulus.map(norm)
    f=a==b
    h=u.stim_type.str.lower().eq('congruent')
    assert set(u.stim_type.str.lower())=={'congruent','incongruent'}
    assert f.groupby(b).nunique().max()==1
    assert set(a)=={'yellow','blue','green'}and f.eq(b.isin(set(a))).all()
    return dict(trials=len(u),ink=a.nunique(),word=b.nunique(),combinations=len(set(zip(a,b))),
       nominal_disagree=int((h!=f).sum()),word_match_levels=f.groupby(b).nunique().max(),
       physical_residuals=int((f!=b.isin(set(a))).sum()),nominal_levels=h.groupby(b).nunique().max())
def run():
    for tag in ['KanRaw','KanProcessed']:
        assert (ROOT.parent/f'scratch/drive/jobs/OSF-{tag}-353.reassembled').is_file()
    log=[];outcomes=[];data=[];v={}
    for j in [1,2,3]:
        x,t=table(j);ref={u:(s,p)for s,u,p in scripts(j)}
        assert len(ref)==(1 if j==1 else 6)
        v[j]=set(ref)
        seen=[];adj=0;gap=0;correct=0
        for _,g in t.groupby('filename'):
            assert g.lab.nunique()==1 and g.subject_nr.nunique()==1
            assert g.count_stroop_sequence.is_unique and g.time_Stimulus.is_unique
            a=g.sort_values('count_stroop_sequence')
            assert a.time_Stimulus.is_monotonic_increasing
            seq=tuple(zip(a.stim_color,a.stimulus,a.nominal))
            seen.append(seq)
            if seq not in ref:continue
            name,pos=ref[seq]
            q=np.diff(a.count_stroop_sequence.to_numpy())
            if j>1:assert np.array_equal(q,np.diff(pos))
            # In experiment 1 intervening sentence words increment the
            # event counter. Adjacency, not elapsed word count, is tested.
            assert np.array_equal(q==1,np.diff(pos)==1)
            adj+=int((q==1).sum());gap+=int((q>1).sum());correct+=1
        log.append(dict(experiment=j,files=len(seen),lab_numbers=len(x[['lab','subject_nr']].drop_duplicates()),
           raw_rows=len(x),stimuli=len(t),variants=len(set(seen)),scripts=len(ref),
           matched=correct,adjacent=adj,nonadjacent=gap,**check_table(t)))
        for key in ['Rt','Acc']:
            f=folder('KanProcessed')/f'Kan_Processed_Exp{j}_Main_{key}_data.tsv'
            assert digest(f)==pd.read_csv(ROOT/'catalog/replication_KanProcessed.csv').set_index('name').at[f.name,'sha256']
            b=pd.read_csv(f,sep='\t',usecols=['participant_id','stim_color','stimulus','stim_type','is_congruent'])
            assert (b.is_congruent==b.stim_type.str.lower().eq('congruent')).all()
            outcomes.append(dict(experiment=j,mask=key,labels=b.participant_id.nunique(),**check_table(b)))
        data.extend(dict(experiment=j,script=name,displays=len(r),adjacent=int((np.diff(p)==1).sum()),
                disagreements=sum((x==y)!=(z=='congruent')for x,y,z in r))for r,(name,p)in ref.items())
    out=ROOT/'results/S358';out.mkdir(exist_ok=True)
    for name,items in [('support',log),('published',outcomes),('materials',data)]:
        a=pd.DataFrame(items);a.to_csv(out/(name+'.csv'),index=False)
        if name!='materials':print(a.to_string(index=False))
    print('identical physical and nominal scripts in 2 and 3',len(v[2]&v[3]))
if __name__=='__main__':run()
