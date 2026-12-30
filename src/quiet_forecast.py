"""Fixed six-channel baseline forecast from personal state only (S652).

No task scores, targets or outcome labels in the forecast. The output
describes an unadjusted decoder's error asymmetry. It is not a medical
assessment, confidence value, live control signal or adaptation trigger.
"""
import json,argparse
import numpy as np
from rest_state import Model,State


def forecast(current,previous=None):
    """Target signed gap is right recall minus left recall at fixed zero."""
    if not isinstance(current,State)or current.model.d!=5 or current.missing is None:
        raise ValueError('Use the six-site refit, missing site known before quiet')
    v=current.values.item()
    result=dict(site=current.missing,forecast_sign=int(np.sign(v)),
                lower_recall='left'if v>0 else 'right'if v<0 else 'tie')
    if previous is not None:
        if (not isinstance(previous,State)or previous.model.sha!=current.model.sha or
            previous.missing!=current.missing or previous.fs!=current.fs):
            raise ValueError('Need matching weights, sensor set and sample rate')
        b=previous.values.item()
        result.update(change_sign=int(v>b)-int(v<b),
                      gap_change='increases'if v>b else 'decreases'if v<b else 'tie')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('current')
    p.add_argument('--previous',help='Earlier six-site quiet state from the same participant')
    args=p.parse_args()
    h=Model(args.model)
    print(json.dumps(forecast(State.load(h,args.current),
              None if args.previous is None else State.load(h,args.previous))))


if __name__=='__main__':main()
