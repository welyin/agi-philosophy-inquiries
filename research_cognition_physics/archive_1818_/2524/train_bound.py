"""Uniform bounds from lossless transfer matrices, including multiple returns."""
import math
from fractions import Fraction
from rearranged_stock import analyze_stock


def wave_bounds(n, ratios):
    k0 = math.pi*math.sqrt((n**2+(n+1)**2)/2)
    g = math.pi**2*(2*n+1)/2
    lo, hi = [x*k0 for x in ratios]
    gamma = g/lo**2
    s = math.sqrt(1-gamma)
    e = gamma/(2*s) + gamma**2/(2*s*(1+s)**2)
    def drift(k):
        return 2*g/(math.sqrt(k*k+g)+math.sqrt(k*k-g))
    deviation = max(abs(drift(k)-math.pi/2) for k in (lo,hi))
    return e,deviation**2/2


def train_report(n,ratios,pi,pf,b_conditional,stock_size):
    e, phase_error = wave_bounds(n,ratios)
    # All inequalities have ample slack from machine roundoff. Widen the inputs.
    e += 1e-12
    phase_error += 1e-12
    a = float(pi+pf)
    contrast = float(pi-pf)/(2*math.sqrt(float(pi*pf)))
    gain = (1+e)**2
    def iid_lower(count):
        return contrast*(2-phase_error-gain*math.exp((count-1)*math.log1p(a*(gain-1))))
    allowed = math.log((2-phase_error-7/contrast)/gain)/math.log1p(a*(gain-1))
    last = 1+math.floor(allowed)
    assert iid_lower(last)>7>iid_lower(last+1)
    mean_others = (stock_size-1)*float(Fraction(b_conditional))
    def marked(h):
        eta_h = 2-phase_error-math.exp(2*h*math.log1p(e))
        if eta_h <= -1:
            return -1.
        return (1+eta_h)*max(0,1-mean_others/h)-1
    choice = max(range(1,100), key=marked)
    fixed = (float(pi)*marked(choice)-float(pf))/(2*math.sqrt(float(pi*pf)))
    assert fixed > 7
    return {"per_slab_transfer_norm_error":round(e,11),
            "phase_error_allowance":round(phase_error,12),
            "largest_iid_size_by_transfer_bound":last,
            "R_at_largest_iid_size":round(iid_lower(last),10),
            "R_at_next_iid_size":round(iid_lower(last+1),10),
            "R_at_iid_stock_size":round(iid_lower(stock_size),9),
            "mean_other_active_given_i_entire_stock":round(mean_others,9),
            "stock_active_cutoff":choice, "R_entire_fixed_stock_lower":round(fixed,9),
            "rearranged_same_stock":analyze_stock(e,phase_error)}
