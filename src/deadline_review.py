"""Paired decision audit. The caller must freeze allowed inputs and the model.

The program sees candidate distributions only. It cannot prove how a
prefix was obtained. Provide tied argmax distributions for top-key credit.
The display stratification check is independent of the paired audit.
"""
import re
import numpy as np
from prefix_symmetry import group
from suffix_replay import compare

HEADER='case,display,original,alternative,intent,issued'
EPS=1.e-12
NUM=re.compile(r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')

def vec(s):
    a=s.split('|')
    if not 2<=len(a)<=256 or any(not NUM.fullmatch(z)for z in a):
        raise ValueError('2 to 256 probabilities required with a vertical bar between values')
    q=np.array([float(z)for z in a])
    if not np.isfinite(q).all()or q.min()<0 or q.max()>1 or abs(sum(q.tolist())-1)>1.e-11:
        raise ValueError('Probabilities must be in [0,1] with unit sum')
    return q

def index(s,k):
    if s=='-':return None
    if not re.fullmatch('[1-9][0-9]{0,2}',s)or int(s)>k:
        raise ValueError('Use one-based indices, or - for unknown')
    return int(s)-1

def row(t):
    i,m,a,b,y,u=t
    if not re.fullmatch('[1-9][0-9]{0,8}',i):raise ValueError('Expected a unique positive case number')
    p=vec(a);k=len(p)
    masks=[]if m=='-'else m.split('/')
    if len(masks)>4096 or any(len(r)!=k or not re.fullmatch('[01]+',r)or '1'not in r for r in masks):
        raise ValueError('Bad binary display or wrong width')
    d=np.array([list(z)for z in masks],dtype=int).reshape(-1,k)
    q=vec(b)if b!='-'else None
    if q is not None and len(q)!=k:raise ValueError('Candidate order and count must match')
    j=index(y,k);v=index(u,k)
    one=group(d,p)
    test=compare(p,np.empty((0,k))if q is None else q[None])
    r=dict(case=int(i),options=k,displays=len(masks),classes=one['classes'],
           role_tv=float(one['tv']),extra=bool(one['max_single']>EPS),
           testable=test['testable'],witness=test['witness']if test['testable']else None,
           change_tv=test['max_tv'],intent_gain=None,within_gain=None,between_gain=None,
           issued_gain=None)
    if q is not None:
        other=group(d,q)
        if j is not None:
            r.update(intent_gain=float(p[j]-q[j]),
                     within_gain=float(one['residual'][j]-other['residual'][j]),
                     between_gain=float(one['projected'][j]-other['projected'][j]))
        if v is not None:r['issued_gain']=float(p[v]-q[v])
    return r

def analyze(s):
    if not isinstance(s,str)or len(s)>24000000:raise ValueError('Limit 24 MB')
    lines=s.removeprefix('\ufeff').strip().splitlines()
    if not lines or lines[0].strip()!=HEADER or not 2<=len(lines)<=50001:
        raise ValueError('Header '+HEADER+' and 1-50000 cases required')
    z=[];seen=set()
    for k,line in enumerate(lines[1:],start=2):
        t=[v.strip()for v in line.split(',')]
        try:
            if len(t)!=6:raise ValueError('Need six columns')
            r=row(t)
            if r['case']in seen:raise ValueError('Duplicate case')
            seen.add(r['case']);z.append(r)
        except ValueError as exc:raise ValueError('Line '+str(k)+' '+str(exc))from exc
    summary=dict(cases=len(z),paired=sum(t['testable']for t in z),
            changes=sum(bool(t['witness'])for t in z),asymmetry=sum(t['extra']for t in z),
            hidden=sum(bool(t['witness'])and not t['extra']for t in z))
    for key in ['intent_gain','issued_gain','within_gain','between_gain','change_tv']:
        values=[v[key]for v in z if v[key]is not None]
        summary[key]=sum(values)/len(values)if values else None
        summary[key+'_n']=len(values)
    return dict(summary=summary,rows=z)
