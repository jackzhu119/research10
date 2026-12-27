"""S477 precision audit. Preserve the original floating intervention unchanged."""
import json
import sys
from collections import Counter
import numpy as np
from whole_input import folder,dest
from frozen_input import coefficients, neural, hidden_head, explicit_head, top
from waveform_inputs import plans,held_sample,graph,average,down
from paired_waveform import reflect
from exact_reflection import exact
from neural_folds import setup
from rotation_decomposition import save


def changes(a,b):
    return int(np.any(top(a)!=top(b),axis=1).sum())


def as_steps(positive):
    """The detector sees only adjacent strict comparisons, represented losslessly."""
    start=np.zeros_like(positive[:,:1])
    steps=np.cumsum(np.concatenate((start,positive),axis=1),axis=1,dtype=np.int16)
    assert np.array_equal(steps[:,1:]>steps[:,:-1],positive)
    return steps


def audit(tag):
    assert tag in ('PC','VR')
    schedule=plans(tag)
    n=len(schedule)
    with np.load(dest(tag,None),allow_pickle=False) as z:
        ref=dict(z)
    a,pars,ex,_=coefficients(tag)
    np.testing.assert_array_equal(a.fold,ref['fold'])
    np.testing.assert_array_equal(a.y,ref['y'])
    info=Counter()
    outputs={}
    methods=('exact','inverse')
    def matrix():
        return np.empty((n,12,16,103),'f')
    def nodes():
        return np.empty_like(ref['real_nodes'])
    tensor={k:matrix() for k in methods}
    states={k:nodes() for k in methods}
    whole={k:nodes()for k in methods}
    for i,plan in enumerate(schedule):
        raw,ids,p=held_sample(tag,i,plan)
        np.testing.assert_array_equal(ids,ref['real_code'][i])
        orig=raw[:,1:]>raw[:,:-1]
        ties=raw[:,1:]==raw[:,:-1]
        float_once=reflect(raw,ids)
        float_restored=reflect(float_once,ids)
        drift=(float_restored[:,1:]>float_restored[:,:-1])!=orig
        positive,rendered,recovered,width=exact(raw,ids)
        # Include sign bits of zero in a byte-for-byte round-trip check.
        info['signed_zero_changes']+=int(np.count_nonzero(np.signbit(raw)!=np.signbit(recovered)))
        np.testing.assert_array_equal(raw,recovered)
        info['max_limbs']=max(info['max_limbs'],width)
        info['samples']+=raw.size
        info['comparisons']+=orig.size
        info['orig_ties']+=int(ties.sum())
        info['float_inverse_changed_bits']+=int(drift.sum())
        info['float_inverse_changed_nonties']+=int((drift&~ties).sum())
        info['exact_inverse_changed_samples']+=int(np.count_nonzero(raw!=recovered))
        info['float_forward_changed_bits']+=int(np.count_nonzero((float_once[:,1:]>float_once[:,:-1])!=positive))
        info['rounded_forward_changed_bits']+=int(np.count_nonzero((rendered[:,1:]>rendered[:,:-1])!=positive))
        # Reconstruct signs of the twice-reflected inputs from the integer result.
        for label,signal,sign in [('exact',rendered,positive),('inverse',recovered,recovered[:,1:]>recovered[:,:-1])]:
            strict=as_steps(sign)
            v,edges=graph(strict,True,p//12)
            w,total=graph(strict,True)
            states[label][i]=v
            whole[label][i]=w
            if label=='inverse':
                np.testing.assert_array_equal(v,ref['real_nodes'][i])
                np.testing.assert_array_equal(w,ref['real_whole_nodes'][i])
            info[label+'_edges']+=int(edges)
            info[label+'_whole_edges']+=int(total)
            tensor[label][i]=down(average(signal,ids,True),512)
        if (i+1)%60==0:print(tag,i+1,'verified commands',flush=True)
    for label in methods:
        e=neural(tag,tensor[label],a.fold)
        out=dict(neural=e,explicit=explicit_head(e,a.fold,ex),
                 hidden=hidden_head(e,states[label],ref['real_code'],a.fold,pars),
                 whole=hidden_head(e,whole[label],ref['real_code'],a.fold,pars))
        for key,x in out.items():
            before=ref['real_'+key]
            partner=ref[('restored_' if label=='inverse' else 'reflected_')+key]
            outputs[label+'_'+key]=x
            info[label+'_'+key+'_vs_real']=changes(x,before)
            info[label+'_'+key+'_vs_float']=changes(x,partner)
            if label=='inverse':np.testing.assert_array_equal(x,before)
    print(tag,dict(info),flush=True)
    save(folder(True)/(tag+'_precision.npz'),qa=np.asarray(json.dumps(dict(info))),
         **outputs,exact_nodes=states['exact'],inverse_nodes=states['inverse'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    setup()
    for t in sys.argv[1:]:audit(t)
