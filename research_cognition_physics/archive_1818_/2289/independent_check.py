"""Two electromagnetic contacts, singlet recovery, and comparison of flavour mixtures."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPECTRA = {"scalar": ((F(2,3),)*3, (F(-1,3),)*3),
           "integer": ((1,1,0), (0,0,-1))}


def epsilon():
    state = np.zeros((3,3,3))
    for p in permutations(range(3)):
        n = sum(x > y for i,x in enumerate(p) for y in p[i+1:])
        state[p] = (-1)**n / sqrt(6)
    return state


def contacts(spectrum, angle):
    q = np.array(spectrum, dtype=float)
    state = epsilon()
    # Difference of two real opposite potential pulses, with a measured dark arm.
    success = (np.exp(1j*angle*q)-np.exp(-1j*angle*q))/(2j)
    one = success[:,None,None]*state
    two = success[:,None,None]*one
    amplitude = lambda s: np.vdot(state,s)
    p1 = abs(amplitude(one))**2
    p2 = abs(amplitude(two))**2
    inclusive = float(np.vdot(two,two).real)
    if_middle = abs(amplitude(one)**2)**2
    np.testing.assert_allclose([p2, inclusive, if_middle],
                               [np.mean(np.sin(angle*q)**2)**2,
                                np.mean(np.sin(angle*q)**4),p1**2],atol=1e-14)
    assert p2 <= inclusive+1e-14 and if_middle <= p2+1e-14
    return [p1,p2,inclusive,if_middle]


def mix(up, down, share):
    return share*up+(1-share)*down


def weak(spectra):
    mean_sq = [sum(F(x)**2 for x in q)/3 for q in spectra]
    pair = [v*v for v in mean_sq]
    rates = [mix(*pair, share) for share in (F(2,3),F(1,3))]
    return mean_sq, pair, rates


def calculate():
    profile = {}
    finite = {}
    for name, spec in SPECTRA.items():
        means, pair, rates = weak(spec)
        profile[name] = {"isovector_trace": str(3*(means[0]-means[1])),
                         "singlet_two_contact_flavour_weights": list(map(str,pair)),
                         "mirror_ensemble_yield_ratio": str(rates[0]/rates[1])}
        finite[name] = {}
        for angle in (.25,.125):
            rows = [contacts(q,angle) for q in spec]
            p2 = [r[1] for r in rows]
            fraction = mix(*p2,2/3)/mix(*p2,1/3)
            for q,r in zip(spec,rows, strict=True):
                mean_sq = np.mean(np.asarray(q,dtype=float)**2)
                assert abs(r[1]/angle**4-mean_sq**2) <= 2*angle**2/3+1e-13
            finite[name][str(angle)] = {
                "one_then_two_end_selected_inclusive_and_double_selected":
                    np.round(rows,12).tolist(), "mirror_ratio": round(fraction,12)}
    _, s_pair, _ = weak(SPECTRA["scalar"])
    _, i_pair, _ = weak(SPECTRA["integer"])
    # All source mixtures become identical if a common pedestal and gain may vary freely.
    gain = (i_pair[0]-i_pair[1])/(s_pair[0]-s_pair[1])
    pedestal = i_pair[1]-gain*s_pair[1]
    for x,y in zip(s_pair,i_pair, strict=True):
        assert gain*x+pedestal == y
    ratio = F(17,10)
    r = (2*ratio-1)/(2-ratio)
    upper = (4-sqrt(r))/(9*(sqrt(r)-1))
    return {"weak_limits":profile, "finite_same_source_pulse_tests":finite,
            "positive_pedestal_alias_scalar_to_integer": [str(gain),str(pedestal)],
            "upper_common_charge_variance_if_measured_ratio_at_least_1p7": round(upper,12),
            "four_equal_flavour_singlet_projection_enhancement":
                str(sum(i_pair)/sum(s_pair))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(calculate(), indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        if data != path.read_bytes():
            raise SystemExit("Two-contact conditional yields changed")
    else:
        path.write_bytes(data)
    print("2289 independent", sha256(data).hexdigest()[:12])
