"""OpenBMI mapping from native MAT to BDF. No inference from raw marker number alone."""
from pathlib import Path
from hashlib import sha256
import json, gc
import numpy as np
import pandas as pd
from scipy.io import loadmat
from matrix_sources import META, STAGE, CHECK, COMMON, LEE, source, ident, checked, objects
from first_order import tab


def match(row, mat, presort=False):
    import pyedflib as ed
    ds, f = row['dataset'], row['file']
    p, v, phase = ident(row)
    name = 'EEG_ERP_'+phase
    a = loadmat(mat, variable_names=[name], simplify_cells=True)[name]
    t = a['t'].astype(int)
    y = a['y_dec'] == 1
    assert np.array_equal(y, a['y_class']=='target')
    assert np.array_equal(y, a['y_logic'][0].astype(bool))
    assert a['class'].tolist() == [['1','target'],['2','nontarget']]
    ix = np.argsort(t, kind='stable')
    bids = pd.read_csv(META/ds/f.replace('_eeg.bdf','_events.tsv'), sep='\t')
    t1 = bids['sample'].to_numpy()
    y1 = bids['trial_type'].eq('Target').to_numpy()
    assert np.array_equal(y1, bids.value==2)
    print('timing', phase, len(t), np.max(abs(t[ix]-t1)), np.sum(t[ix]!=t1), np.sum(y!=y1),
          np.sum(y[ix]!=y1), np.flatnonzero(np.diff(t)<0)[:10], flush=True)
    assert np.array_equal(t[ix], t1)
    assert np.array_equal(y[ix], y1)
    assert np.array_equal(a['ival'], np.arange(1,801))
    bdf = STAGE/ds/f
    assert 'sha256:'+checked(bdf,row) == row['identity']
    differences = []
    aliases = []
    limits = []
    with ed.EdfReader(str(bdf)) as b:
        k = b.getNSamples()[0]
        t2, _, desc = b.readAnnotations()
        np.testing.assert_allclose(t1, t2*1000, rtol=0, atol=1.e-5)
        np.testing.assert_array_equal(desc, bids.trial_type)
        np.testing.assert_array_equal(a['chan'], b.getSignalLabels()[:62])
        for ch in COMMON:
            j, = np.where(a['chan']==ch)[0]
            src = a['x'][:,j]
            dest = b.readSignal(int(j))
            step = (b.getPhysicalMaximum(int(j))-b.getPhysicalMinimum(int(j)))/(b.getDigitalMaximum(int(j))-b.getDigitalMinimum(int(j)))
            err = abs(dest-src[:k])
            crop = a['smt'][:,:,j].T
            samples = t[:,None]+np.arange(800)
            assert samples.max()+1 < len(src)
            hits = np.array([(src[samples+d] == crop).mean() for d in [-1,0,1]])
            aliases.append(hits)
            print('map',phase,ch,src.min(),src.max(),err.max(),step,err.max()/step,int((err>step).sum()),
                  np.round(hits,7),flush=True)
            limits.append((err>step).sum())
            differences.append(err.max()/step)
    aliases = np.array(aliases)
    rec = dict(phase=phase, samples=int(k), tail=int(len(a['x'])-k), n=len(t), channels=len(COMMON),
               source_bins=len(t)*800*len(COMMON), out_of_order=int(np.sum(np.diff(t)<0)),
               sorted_moves=int((ix!=np.arange(len(t))).sum()), changes=int((y!=y1).sum()),
               role_error=int((y[ix]!=y1).sum()), clock_error=int(np.max(abs(t[ix]-t1))),
               smt_minus1=float(aliases[:,0].mean()), smt_exact=float(aliases[:,1].mean()),
               smt_plus1=float(aliases[:,2].mean()), max_lsb=float(max(differences)),
               more_than_lsb=int(sum(limits)), mat_target=1, bdf_target=2)
    return rec


def pilot():
    rows = [u for u in source(LEE) if ident(u)[:2]==(1,1)]
    obj, = [r for r in objects(LEE) if r['file'].endswith('sess01_subj01_EEG_ERP.mat')]
    mat = STAGE/LEE/obj['file']
    assert 'sha256:'+checked(mat, obj)==obj['identity']
    forms = []
    for row in rows:
        forms.append(match(row, mat))
        gc.collect()
    tab(565,'pilot',forms)


if __name__ == '__main__':
    pilot()
