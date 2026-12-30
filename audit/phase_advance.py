"""S660 sealed without any prediction/response files."""
from first_order import tab
from fixed_fold import balanced
from cycle_bias import forecast

CONFIG={'eye':(6,1,3,30),'won':(12,2,15,7),'Lee':(12,2,5,36),
        'rc':(12,2,10,10),'cb':(18,2,10,10),'comb':(11,2,10,10)}


if __name__=='__main__':
    out=[]
    for s,params in CONFIG.items():
        x=balanced(*params);a=forecast(*params[:3])
        out.append(dict(panel=s,**x,iid_auc=a['command_auc'],iid_force=a['fraction_forced'],
                        iid_gain=a['cross_loss_fraction']))
    tab(660,'advance',out)
