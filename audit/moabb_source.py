"""Source registration for the native package audit; use installed MOABB 1.7.2."""
from pathlib import Path
from importlib.metadata import version
import numpy as np
from panel_native import catalog,sha
from first_order import BASE,ROOT,tab

CACHE=BASE/'s686cache'
SOURCE=BASE/'s686source'
NATIVE=BASE/'s686epochs'
PLAN=BASE/'s686plans'
HOME=BASE/'s687official'
FIT=BASE/'s687replicate'
ARMS=['event','command']
KINDS=['RG+LDA','Xdw+LDA']
SETS={'008-2014':8,'009-2014':10,'003-2015':10}
BLOB='b69847552c4c68a90e5fe601ae9ce6abde764a5f'


def path(folder,g,i,s):
    return folder/f'{g}_{i:02}_{int(s)}.npz'


def location(g,i):
    return {'008-2014':f'A{i:02d}.mat','009-2014':f'A{i:02d}S.mat','003-2015':f's{i}.mat'}[g]


def dataset(g,people=None):
    from moabb.datasets import BNCI2014_008,BNCI2014_009,BNCI2015_003
    cls={'008-2014':BNCI2014_008,'009-2014':BNCI2014_009,'003-2015':BNCI2015_003}
    d=cls[g](subjects=people)
    assert len(d.subject_list)==(SETS[g]if people is None else len(people))
    return d


def source(g,i):
    return next(BASE.glob('panel-'+g+'-*'))/location(g,i)


def register():
    from moabb.datasets.download import _normalize_destination,_sanitize_path,get_dataset_path
    from moabb.datasets.bnci.base import BNCI_URL
    assert version('moabb')=='1.7.2'
    assert Path(get_dataset_path('BNCI',None)).resolve()==CACHE
    root=CACHE/'MNE-bnci-data'
    q=catalog(BASE).set_index(['cohort','name'])
    cache=[]
    for g,n in SETS.items():
        for i in range(1,n+1):
            p=source(g,i)
            url=BNCI_URL+g+'/'+p.name
            r=Path(_sanitize_path(_normalize_destination(url,root)))
            assert r.is_relative_to(root)and r.name==p.name and p.is_file()
            r.parent.mkdir(exist_ok=True,parents=True)
            if not r.exists():r.hardlink_to(p)
            assert r.samefile(p)and sha(r)==q.loc[(g,p.name),'sha256']
            cache.append(r)
    return cache



def sessions():
    for g,n in SETS.items():
        for i in range(1,n+1):
            for s in range(3 if g=='009-2014'else 1):yield g,i,s


def speaker(meta):
    """Group callback for the release splitter. Assumes a verified row order.

    Folds are computed within subject and session. In this experiment all
    sessions have a known, distinct native length and complete repetitions.
    """
    if meta.subject.nunique()!=1 or meta.session.nunique()!=1:raise ValueError('Session required')
    width={4200:120,576:96,5400:540,1800:180}.get(len(meta))
    if width is None:raise ValueError('Unregistered or incomplete native command inventory')
    return np.arange(len(meta))//width


def ids(g,i):
    return range(3 if g=='009-2014'else 1)


def config():
    import moabb
    from moabb.utils import get_download_provider
    assert get_download_provider()=='upstream'
    moabb.set_log_level('error')
    return register()


def spec():
    import hashlib
    f=SOURCE/'plot_within_session_p300.py'
    b=f.read_bytes()
    assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==BLOB
    return sha(f)


def make_cv(d,arm,suffix):
    from moabb.evaluations import WithinSessionEvaluation
    from moabb.paradigms import P300
    from sklearn.model_selection import GroupKFold
    assert arm in ARMS
    more={}if arm=='event'else dict(cv_class=GroupKFold,groups=speaker)
    dpath=HOME/suffix
    dpath.mkdir(parents=True,exist_ok=True)
    return WithinSessionEvaluation(paradigm=P300(resample=128),datasets=[d],random_state=670,
            n_jobs=1,suffix=suffix,overwrite=True,hdf5_path=str(dpath),**more)
