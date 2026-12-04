"""Registered numerical endpoints. A censored return is kept in every restricted mean."""
import numpy as np
from design_r3 import HORIZON

def crossing(curve, target):
    if curve[0] >= target:
        return 0
    streak = 0
    for i,value in enumerate(curve[1:],1):
        streak = streak+1 if value >= target else 0
        if streak == 3:
            return i
    return None

def restricted(time):
    return HORIZON if time is None else time

def interval_ratio(numerator, denominator, boot):
    numerator,denominator = np.asarray(numerator,float),np.asarray(denominator,float)
    if denominator.sum() == 0:
        return None
    sampled_den=denominator[boot].sum(axis=1)
    good=sampled_den>0
    means=numerator[boot].sum(axis=1)[good]/sampled_den[good]
    low,high=np.quantile(means,[.025,.975])
    return [float(numerator.sum()/denominator.sum()),float(low),float(high)]
