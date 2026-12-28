"""Independent source and direct decision checks for S585, including paper Table 4."""
from hashlib import sha256
import csv,re,xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE, ROOT, tab

# Compare the integer panel totals, not equality to values rounded in prose.
def publication():
    f=BASE/'s580meta/PMC6501944.xml'
    p=pd.read_csv(ROOT/'catalog/rest_checks.csv').set_index('dataset').loc['Lee']
    assert sha256(f.read_bytes()).hexdigest()==p.fulltext_sha256
    article=ET.parse(f)
    t=article.find('.//table-wrap[@id="tbl4"]')
    a=[[''.join(x.itertext()).strip()for x in row]for row in t.findall('.//tr')]
    assert a[0][2]=='ERP'and a[1][6]=='MA-acc.'and a[2][11:13]==['Se1','Se2']
    assert [int(re.match(r's([0-9]+)',row[0])[1])for row in a[3:57]]==list(range(1,55))
    assert all(len(row)==17 for row in a[3:57])
    v=np.array([r[11:13] for r in a[3:57]],float)
    n=np.rint(.36*v).astype(int)
    assert abs(n*100/36-v).max()<.0500001
    return v,n,np.array(a[57][11:13],float)


def verification():
    s=BASE/'s585score'
    yr='PATTERN_RECOGNITION_MACHINE_LEARNING'
    alpha='ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789_'
    y=np.array(list(map(alpha.index,yr)))
    code=loadmat(BASE/'s584official/random_cell_order.mat')['rc_order'].ravel()
    rows=np.vstack(code[:5]).astype(int)-1
    indices=np.stack([np.where(rows==i)[0]for i in range(36)])
    assert indices.shape==(36,10)
    d=pd.read_csv(s/'command.csv')
    source=BASE/'s566views/mapping'
    found=np.zeros((54,2),int);results=[]
    for p in range(1,55):
        for v in [1,2]:
            key=f'open-{p:02d}-{v}-test.npz'
            other=key.replace('test','train')
            r=np.load(source/other)['source_order'].reshape(33,60)
            counts=r.sum(0).astype(float)+.5
            off=np.log(counts/(34-counts))
            np.testing.assert_array_equal(np.isin(rows,y[0]).any(1),np.load(source/key)['source_order'][:60])
            with np.load(BASE/'s585out'/key)as z:
                features=np.load(BASE/'s585views'/key)['x']
                alt=(features@z['w']).reshape(36,60)
                np.testing.assert_allclose(alt,z['shrink32'],rtol=1.e-11,atol=1.e-10)
                np.testing.assert_allclose(off,z['personal'],atol=1.e-12)
                for head in ['shrink32','oas4']:
                    b=z[head]
                    role=(rows[None,:,:]==y[:,None,None]).any(2)
                    np.testing.assert_array_equal(role.ravel(),np.load(source/key)['source_order'])
                    def direct(x):
                        pos=x[role].reshape(36,10)
                        neg=x[~role].reshape(36,50)
                        a=pos[:,:,None]-neg[:,None,:]
                        return np.mean((a>0)+.5*(a==0))
                    row=d[(d.p==p)&(d.v==v)&(d.seq==5)&(d.model=='personal')&(d['head']==head)].iloc[0]
                    np.testing.assert_allclose([row.flash,row.flash_joint],[direct(b),direct(b+off)],atol=1.e-13)
                    x=b[:,indices].mean(-1)
                    h=(b+off)[:,indices].mean(-1)
                    ok=x.argmax(1)==y;adj=h.argmax(1)==y
                    assert ((x==x.max(1,keepdims=True)).sum(1)==1).all()
                    assert ((h==h.max(1,keepdims=True)).sum(1)==1).all()
                    np.testing.assert_allclose([ok.mean(),adj.mean()],[row.EEG,row.joint])
                    assert row.corrected==np.sum(~ok&adj)and row.damaged==np.sum(ok&~adj)
                    if head=='shrink32':found[p-1,v-1]=ok.sum()
    v,n,official=publication()
    table=pd.DataFrame(dict(person=np.repeat(np.arange(1,55),2),visit=np.tile([1,2],54),
                       printed=v.ravel(),paper=n.ravel(),replay=found.ravel()))
    table.to_csv(s/'published_check.csv',index=False)
    for j in range(2):
        err=abs(n[:,j]-found[:,j])
        results.append(dict(visit=j+1,participants=54,commands=54*36,printed_mean=official[j],
             printed_rounded_people_mean=v[:,j].mean(),implied_paper_correct=n[:,j].sum(),
             replay_correct=found[:,j].sum(),participant_totals_equal=(err==0).sum(),max_mismatch=err.max(),
             independent_flash_receivers=54*2,independent_choice_receivers=54*2))
    tab(585,'table4',results)
    print(pd.DataFrame(results).to_string(index=False))


if __name__=='__main__':verification()
