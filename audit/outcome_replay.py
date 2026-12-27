"""Recompute the 19 published comparisons from the original held arrays.
The private bundle includes no target, candidate ID, logit, timing or trace.
Do not commit count tables. No model or scoring implementation is imported.
"""
import csv
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

from decision_replay import check, run

ROOT=Path(__file__).resolve().parents[1]
BASE=Path(os.environ.get('SHM','/dev/shm/r10tmp'))
TABLE=ROOT/'results/S475/decisions.csv'


def classify(scores, answer):
    n, k=scores.shape
    check(np.all(np.isfinite(scores)) and answer.shape==(n,), 'score array')
    check(answer.dtype.kind in 'iu' and np.all((answer>=0)&(answer<k)), 'class range')
    top=(np.max(scores, axis=1)[:,None]-scores)<=1.e-10
    return np.column_stack((top[np.arange(n),answer],top.sum(axis=1)))


def concordance(score, truth):
    # Compute in presentation order. AUC is invariant under roster sorting.
    check(score.shape==truth.shape==(len(truth),12) and np.isfinite(score).all(),'pair data')
    check(np.isin(truth,[0,1]).all() and np.all(truth.sum(axis=1)==2), 'event labels')
    a=score[truth==1].reshape(-1,2)
    b=score[truth==0].reshape(-1,10)
    wins=np.zeros(len(a),dtype=np.int64)
    for i in range(2):
        for j in range(10):
            d=a[:,i]-b[:,j]
            wins+=(d>1.e-10).astype(int)+(d>=-1.e-10).astype(int)
    return np.column_stack((wins,np.full_like(wins,40)))


def pack(person,visit,stratum,columns):
    person,visit,stratum=(np.unique(x,return_inverse=True)[1].reshape(-1) for x in
                          (person,visit,stratum))
    items,counts=np.unique(np.column_stack([person,visit,stratum,*columns]),axis=0,return_counts=True)
    data=np.column_stack((items,counts))
    check(data.shape[1]==10 and data.min()>=0 and data.max()<=65535,'count range')
    return data.astype('<u2')


def collect(row):
    stage,mechanism=int(row['stage']),row['auxiliary']
    tag=row['task'].split('_')[-1]
    source=BASE/f's{stage}out'
    if stage==378:
        pooled=[]
        for kind in ('DL','EL','TV'):
            for f in sorted((source/kind).glob('*.npz')):
                with np.load(f,allow_pickle=False) as src:
                    y=src['answer']
                    pooled.append(([kind+f.stem]*len(y),[kind]*len(y),
                         np.hstack([classify(src[m+'_10'],y) for m in ('order','eeg','joint')])))
        who, group, values=map(np.concatenate,zip(*pooled))
        return pack(who, np.zeros(len(who)),group,[values])
    if stage==469:
        with np.load(source/'predictions.npz',allow_pickle=False) as src:
            methods=(mechanism+'_only','erp',mechanism+'_joint')
            return pack(src['pair'],src['session'],np.zeros(len(src['pair'])),
                       [concordance(src[m][:,1,:],src['Y']) for m in methods])
    if stage==462:
        methods=('schedule_real','eeg','joint_real')
    elif stage==466:
        methods=('hidden','svm','joint_hidden') if mechanism=='overlap' else ('clock12','svm','joint12')
    elif stage==475:
        arm='hidden' if mechanism=='overlap' else 'explicit'
        methods=(arm,'eeg','joint_'+arm)
    else:
        raise ValueError(stage)
    with np.load(source/(tag+('_stack' if stage==475 else '')+'.npz'),allow_pickle=False) as src:
        who=src['person']
        if 'fold' in src:
            check(len(set(zip(who,src['fold'])))==len(set(who)), 'participant crosses outer folds')
        group=[str(k)[:2] for k in who] if tag=='LCD' else np.zeros(len(who))
        check(all(src[m].shape==(len(who),int(row['candidates'])) for m in methods),'candidate count')
        return pack(who,np.zeros(len(who)),group,[classify(src[m],src['y']) for m in methods])


def check_signs(r):
    stage=int(r['stage'])
    key=r['task'].split('_')[-1]
    aux=r['auxiliary']
    if stage==378:
        filt=dict(g='LCD',passes='10',contrast='joint_minus_eeg')
    elif stage==462:
        filt=dict(tag=key,contrast='gain')
    elif stage==466:
        filt=dict(device=key,left='joint_hidden' if aux=='overlap' else 'joint12')
    elif stage==469:
        filt=dict(observer='partner',metric='auc',contrast=aux)
    elif stage==475:
        filt=dict(tag=key,left='joint_hidden' if aux=='overlap' else 'joint_explicit')
    name='paired' if stage==378 else 'primary'
    with (ROOT/f'results/S{stage}/{name}.csv').open() as f:
        q,=[e for e in csv.DictReader(f) if all(e[k]==v for k,v in filt.items())]
    check(int(q.get('pos',q.get('win')))==r['positive'] and
          int(q.get('neg',q.get('lose')))==r['negative'],'unit signs')
    if 'p' in q:
        check(abs(float(q['p'])-r['sign_p'])<=1.e-10*r['sign_p'],'paired p')


def build(path):
    with TABLE.open() as f:
        counts={f'c{i:02d}':collect(r) for i,r in enumerate(csv.DictReader(f))}
    buf=io.BytesIO()
    np.savez_compressed(buf,**counts)
    items={'Decisions.csv':TABLE.read_bytes(),'Counts.npz':buf.getvalue(),
           'replay.py':Path(__file__).with_name('decision_replay.py').read_bytes()}
    items['SHA256.txt']=''.join(f'{hashlib.sha256(v).hexdigest()}  {k}\n' for k,v in items.items()).encode()
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in items.items():
            info=zipfile.ZipInfo(k)
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,v)


def verify(path):
    with tempfile.TemporaryDirectory(dir=BASE) as temp,zipfile.ZipFile(path) as z:
        check(z.testzip() is None and sorted(z.namelist())==['Counts.npz','Decisions.csv','SHA256.txt','replay.py'],
              'bundle members')
        check(z.read('Decisions.csv')==TABLE.read_bytes() and
              z.read('replay.py')==Path(__file__).with_name('decision_replay.py').read_bytes(),'bundle version')
        z.extractall(temp)
        receipts=run(Path(temp))
        for x in receipts:
            check_signs(x)
        subprocess.run([sys.executable,'-E','-s','-B','replay.py'],cwd=temp,check=True)
    return receipts


if __name__=='__main__':
    mode, path=sys.argv[1:]
    check(mode in ('build','verify'),'mode')
    if mode=='build':
        build(path)
    rows=verify(path)
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    out=TABLE.with_name('outcome_replay.csv')
    if mode=='build':
        out.write_text(buf.getvalue())
    else:
        check(out.read_text()==buf.getvalue(),'receipt mismatch')
