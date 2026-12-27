"""Offline integrity checks for the audit kit. Python standard library only.

Run python verify.py in the extracted folder. Checks the file manifest, exact
two-sided sign probabilities, family corrections and published aggregates.
These checks do not reconstruct private participants or rerun model training.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

def equal(a,b):
    if not math.isclose(float(a),float(b),abs_tol=1.e-18,rel_tol=2.e-9):
        raise ValueError('unequal values %s and %s'%(a,b))

def records(path):
    with path.open(encoding='utf-8',newline='')as f:return list(csv.DictReader(f))

def signed(rows):
    # Exact two-sided sign probabilities. Ties excluded separately in each row.
    pv=[]
    for row in rows:
        a,b=int(row['pos']),int(row['neg'])
        n=a+b
        p=min(1.,2*sum(math.comb(n,i)for i in range(min(a,b)+1))/2**n)
        equal(p,row['p'])
        pv.append(p)
    return pv

def holm(rows,pv):
    prev=0.
    for k,j in enumerate(sorted(range(len(rows)),key=pv.__getitem__)):
        prev=min(1.,max(prev,(len(rows)-k)*pv[j]))
        equal(rows[j]['holm'],prev)

def check(root):
    entries=[s.split('  ',1)for s in (root/'SHA256.txt').read_text(encoding='utf-8').splitlines()]
    if len(entries)!=len({n for _,n in entries}):raise ValueError('duplicate path')
    for h,path in entries:
        p=root/path
        if not p.is_file()or p.is_symlink()or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError('invalid path')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise ValueError('checksum mismatch for '+path)
    if not (root/'Decisions.csv').exists():return dict(files=len(entries),synthetic_kit=True)
    three=records(root/'Decisions.csv')
    if len(three)!=19:raise ValueError('expected 19 matched comparisons')
    for row in three:
        a,b,c=[float(row[k])for k in ['eeg_only','auxiliary_only','combined']]
        if not min(a,b,c)>=0 or max(a,b,c)>1:raise ValueError('invalid rate')
        if abs((c-a)-float(row['combined_minus_eeg']))>1.e-9:raise ValueError('incorrect difference')
    sign_rows=0
    def read(n,t):return records(root/('Order'if n in (376,378,394,446,451,454,460,461,468,473)else 'Overlap')/('S%d'%n)/(t+'.csv'))
    for stage in [454,462,466,469,472,473,475]:
        r=read(stage,'primary')
        holm(r,signed(r));sign_rows+=len(r)
    r=read(474,'primary')
    pv=[(int(m['ge'])+1)/(int(m['rotations'])+1)for m in r]
    for m,p in zip(r,pv):
        equal(m['p'],p)
        if int(m['ge'])==0 and float(m['rotated_max'])>=float(m['gain']):
            raise ValueError('rotation maximum')
    holm(r,pv)
    integrity=read(475,'held_integrity')
    for k in ['changed_labels','decisions']:equal(sum(int(t[k])for t in integrity),2696)
    for k in ['perturbed_score_differences','clock_changed_top','neutral_explicit_changed_top',
              'neutral_hidden_changed_top','disjoint_changed_top']:
        equal(sum(int(t[k])for t in integrity),0)
    u,v=read(472,'replay'),read(475,'replay')
    equal(max(float(t['max_absolute_error'])for t in u),0)
    equal(max(float(t['max_error'])for t in v),0)
    logits=sum(int(t['replayed_candidates'])for t in u)+sum(int(t['replayed_logits'])for t in v)
    equal(logits,417528)
    a=read(471,'technical')
    s,=read(471,'verification')
    equal(sum(int(t['groups'])for t in a),s['all_groups'])
    equal(sum(int(t['groups'])for t in read(471,'held')),s['evaluated_groups'])
    return dict(files=len(entries),matched_rows=len(three),sign_probabilities=sign_rows,
         rotations_per_arm=int(r[0]['rotations']),neural_logits=logits,
         technical_groups=int(s['all_groups']),evaluated_groups=int(s['evaluated_groups']))
if __name__=='__main__':print(json.dumps(check(Path(__file__).resolve().parent),indent=2))
