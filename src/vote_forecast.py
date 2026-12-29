"""S621. Verify invariance for every possible target, before readout."""
from hashlib import sha256
from likelihood_inputs import SAMPLES,signature as direct
from likelihood_forecast import ROOT,BASE,OUT as S605,panels,save,digest,tab,np,pd
from flash_forecast import source_check
from vote_audit import audit
from negative_likelihood import winner

OUT=BASE/'s621blind'
HEADS=['legacy','local']
FORMS=['native','grouped','minimal']


def fingerprint():
    return digest([OUT/'checks.csv',*(OUT/'keys').glob('*.npz')])


def one(meta,z,old):
    key=meta['key']
    with np.load(SAMPLES/(key+'.npz'))as u:new=u['scores']
    with np.load(S605/'decisions'/(key+'.npz'))as u:prev=u['credits'][:,-1,::-1,0]
    vals=[];log=[]
    for j,layout in enumerate(z['table']):
        x=np.stack([old[j],new[j]])
        q=audit(layout,x)
        denom=(x*x).sum(1)
        assert (denom>0).all()
        np.testing.assert_allclose(q.energy.sum(0),denom,atol=1.e-10,rtol=1.e-10)
        np.testing.assert_array_equal(q.winners[0],prev[j])
        np.testing.assert_array_equal(q.winners,np.broadcast_to(q.winners[0],q.winners.shape))
        np.testing.assert_array_equal(q.candidate,np.broadcast_to(q.candidate[0],q.candidate.shape))
        assert q.max_margin_error<1.e-9 and q.max_posterior_error<1.e-10 and q.ties_changed==0
        assert q.max_group_error<1.e-9 and q.direct_error<1.e-9
        frac=q.energy/denom
        assert (np.ptp(layout.sum(0))==0)
        log.append(dict(**meta,j=j,slots=len(layout),masks=q.unique_masks,rank=q.rank,rectangle=int(q.rectangular),
               digest=sha256(layout.astype('u1').tobytes()).hexdigest(),gaps=q.max_margin_error,
               probs=q.max_posterior_error,order_changes=q.ties_changed,mean_error=q.max_group_error,
               formula=q.direct_error,**{f'{k}_{h}':frac[i,l]for i,k in enumerate(('within','other','kept'))for l,h in enumerate(HEADS)}))
        vals.append(dict(auc=q.flash,choice=q.winners[0],candidate=q.candidate[0],
            safe=(q.twice_inversions<q.radius2),rank_selection=winner(-q.twice_inversions)))
    save(OUT/'keys'/(key+'.npz'),**{k:np.stack([a[k]for a in vals])for k in vals[0]})
    return log


def run():
    source_check()
    assert direct()==pd.read_csv(ROOT/'results/S605/direct.csv').iloc[0].to_dict()
    out=[]
    for m,z,x in panels():out.extend(one(m,z,x))
    g=pd.DataFrame(out)
    assert len(g)==5324
    g.to_csv(OUT/'checks.csv',index=False)
    ecols=[f'{s}_{h}'for s in ('within','other','kept')for h in HEADS]
    z=g.groupby('panel').agg(people=('person','nunique'),commands=('key','count'),layouts=('digest','nunique'),
       smallest=('slots','min'),largest=('slots','max'),min_unique=('masks','min'),max_unique=('masks','max'),
       min_rank=('rank','min'),max_rank=('rank','max'),rectangular=('rectangle','sum'),gap_error=('gaps','max'),
       probability_error=('probs','max'),order_changes=('order_changes','sum'),group_error=('mean_error','max'),
       direct_error=('formula','max'),**{s:(s,'mean')for s in ecols}).reset_index()
    tab(621,'audit',z)
    tab(621,'seal',[fingerprint()])
    print(z.iloc[:,:13].to_string(index=False))


if __name__=='__main__':run()
