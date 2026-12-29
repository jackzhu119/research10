"""S604. Exchange only the fixed S602 directions in pairs with identical clocks."""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from board_records import LOW,signature as inputs
from board_predict import signature as weights,OUT as MODELS
from unlit_windows import paired
from typing_packets import digest
from rotation_decomposition import save

OUT=BASE/'s604out'
ARMS={'M':'matrix','G':'geo'}


def key(h,p):
    return f'{ARMS[h]}-{p:02}-02'


def signature():
    return digest(list(OUT.glob('*.npz')))


def run():
    for source,name in [(inputs,'inputs'),(weights,'seal')]:
        assert source()==pd.read_csv(ROOT/f'results/S602/{name}.csv').iloc[0].to_dict()
    rows=[]
    for p in range(1,11):
        sample={};head={}
        for h in ARMS:
            f=key(h,p)+'.npz'
            with np.load(LOW/f)as x:sample[h]=dict(x)
            with np.load(MODELS/f)as w:head[h]=dict(w)
            assert sample[h]['training']==0 and head[h]['active']
        for z in ['tick','table','code','side','far']:
            np.testing.assert_array_equal(sample['M'][z],sample['G'][z])
        for h,w in head.items():
            for j,u in sample.items():
                x=u['regular']
                s=(x.reshape(-1,x.shape[-1])@w['word_weight']).reshape(x.shape[:2])
                a,b,n=paired(u['raw'],w['negative_weight'],u['side'],u['far'])
                np.testing.assert_array_equal(n,w['number'])
                if h==j:
                    np.testing.assert_array_equal(s,w['regular'])
                    np.testing.assert_array_equal(b,w['margin'])
                save(OUT/f'{p}-{h}{j}.npz',regular=s,scores=a,margin=b,number=n,active=True)
                rows.append(dict(arm=h+j,people=1,commands=len(s),events=s.size,pairs=b.size))
    tab(604,'aligned',pd.DataFrame(rows).groupby('arm').sum().reset_index())
    tab(604,'seal',[signature()])
    print(signature())


if __name__=='__main__':run()
