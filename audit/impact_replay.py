"""Recreate the non-public S731, S733, S734 and S735 intermediate arrays.

Use original local data for these studies. Checks test exact equality to
committed CSV bytes and digests. No archived table is overwritten.
"""
import pandas as pd
from first_order import ROOT
import conditional_schedule as plans
import longitudinal_design as protocol
import longitudinal_fit as fit
import longitudinal_score as score


def compare(n,key,rows):
    f=ROOT/'results'/('S'+str(n))/(key+'.csv')
    s=pd.DataFrame(rows).to_csv(index=False,float_format='%.12g')
    if f.read_bytes()!=s.encode():
        raise ValueError('Recheck aggregate differences: '+str(n)+' '+key)
    print('Equal',n,key,len(rows),flush=True)


def main():
    for m in (plans,protocol,fit,score):m.tab=compare
    plans.seal()
    protocol.lock()
    protocol.verify()
    fit.main()
    score.main()
    print('All intermediate receipts and tables reproduced')


if __name__=='__main__':main()
