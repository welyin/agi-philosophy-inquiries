"""Unfitted ordering bound for the allowed scaling dimensions; no institutional data downloads."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiment_check import E_CHARGE, fano

HERE = Path(__file__).resolve().parent


def trigamma_re(a, y):
    # Sum psi'(z)=sum_{k>=0}(z+k)^(-2), with Euler--Maclaurin tail.
    z = a + 1j * y
    n = 2400
    tail_point = n + z
    tail = 1/tail_point + 1/(2*tail_point**2) + 1/(6*tail_point**3) - 1/(30*tail_point**5)
    return (np.sum((np.arange(n) + z)**-2) + tail).real


def poisson_re(a, y):
    t = np.linspace(-16, 16, 16001)
    boundary = np.pi**2 / (2 * np.cosh(np.pi*t)**2)
    d = a - .5
    density = boundary * (d / np.pi) / (d*d+(t-y)**2)
    return float((density[1:].sum()+density[:-1].sum()) * (t[1]-t[0]) / 2)


def run():
    data = json.loads((HERE/"experiment_inputs.json").read_text(encoding="utf8"))
    ref, f, ib, *_ = np.array(data["measured"]["rows"]).T
    x, folded = abs(ref), np.sign(ref)*f
    middle = (x>.25*x.max()) & (x<.65*x.max())
    high = x>=.65*x.max()
    uncertainty = 1e-31/(2*E_CHARGE*np.abs(ib))
    middle_mean = float(folded[middle].mean())
    high_mean = float(folded[high].mean())
    middle_error = float(np.mean(uncertainty[middle]))
    gap = middle_mean-high_mean
    bound = gap-middle_error-float(np.mean(uncertainty[high]))
    assert gap > bound > 0.
    check_y = np.array([0.,.15,.5,1.,2.,4.])
    at_boundary = [abs(trigamma_re(.5,v)-np.pi**2/(2*np.cosh(np.pi*v)**2)) for v in check_y]
    assert max(at_boundary) < 2.e-13
    extension = []
    for a in (.56,.75,1.,2.,4.):
        for y in (0.,.1,.8,2.,3.5,6.):
            reference = trigamma_re(a,y)
            check = poisson_re(a,y)
            assert check > 0. and abs(reference-check) < 1.e-10
            extension.append(abs(reference-check))
    charge, df, ds = .5, .25, 2.
    fast = fano(x,charge,df)
    slow = fano(x,charge,ds)
    np.testing.assert_allclose(fast, charge*np.tanh(charge*x/2),atol=1.e-13)
    weights = []
    for mask,obs in [(middle,middle_mean),(high,high_mean)]:
        slow_mean = float(np.mean(slow[mask]))
        fast_mean = float(np.mean(fast[mask]))
        w = (obs-slow_mean)/(fast_mean-slow_mean)
        assert 0 < w < 1
        weights.append(w)
    inner, outer = x[middle].max(), x[high].min()
    u = np.clip((x-inner)/(outer-inner),0,1)
    smooth = u*u*(3-2*u)
    fraction = weights[0]+(weights[1]-weights[0])*smooth
    mixed = fraction*fast+(1-fraction)*slow
    for mask,observed in [(middle,middle_mean),(high,high_mean)]:
        assert abs(mixed[mask].mean()-observed) < 1.e-13
    return {"observed_ordering_gap":gap,"ordering_gap_after_noise_box":bound,
            "single_or_fixed_positive_mixture_at_least_one_delta_strictly_below":.25,
            "g_upper_if_two_identical_edges":.5,
            "conditional_max_channel_q_lower_bound_from_middle_noise_box":middle_mean-middle_error,
            "conditional_excess_over_charge_cap_one_third_after_box":middle_mean-middle_error-1/3,
            "boundary_trigamma_numerical_max_abs_error_below":2e-13,
            "poisson_trigamma_numerical_max_abs_error_below":1e-10,
            "variable_weight_example":{"common_q":charge,"common_normalized_temperature_scale":1.0,
            "fast_delta":df,"slow_delta":ds,"fast_fractions_middle_and_high":weights,
            "interpolation_endpoints_x":[float(inner),float(outer)],
            "reproduced_middle_and_high":[float(mixed[middle].mean()),float(mixed[high].mean())]}}


def tidy(v):
    if isinstance(v,dict):
        return {k:tidy(i) for k,i in v.items()}
    if isinstance(v,list):
        return [tidy(i) for i in v]
    if isinstance(v,(float,np.floating)):
        return float(format(v,".12g"))
    return v


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(run())
    path=HERE/"shape_results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf8"))
        print("3782: boundary trigamma, positive Poisson extension, ordering and mixture verified.")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
