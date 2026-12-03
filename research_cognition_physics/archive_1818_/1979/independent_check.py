"""Separate a measured hard photon from the threshold on one extra soft photon."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def integrated_soft_factor(v, alpha):
    # Integrate with log(1-v cos(theta)) as variable to resolve the electron cone.
    x, weights = np.polynomial.legendre.leggauss(48)
    left, right = math.log1p(-v), math.log1p(v)
    t = (left+right)/2 + x*(right-left)/2
    y = np.exp(t)
    cos_theta = -np.expm1(t)/v
    integrand = v*(1-cos_theta)*(1+cos_theta)/y
    value = alpha/(2*math.pi)*(right-left)/2*(weights @ integrand)
    expected = alpha/math.pi*((right-left)/v-2)
    assert math.isclose(value, expected, rel_tol=2e-12)
    return expected


def calculate():
    # Totals in 1e-6 relative to inclusive K_mu2, not absolute branching fractions.
    published = dict(no_extra_photon_correction=(18.6,1.4), inclusive=(16.9,1.3),
                     uniform_veto=(16.1,1.3), kloe=(14.83,.67), e36=(19.8,1.1))
    def difference_in_quoted_widths(a,b):
        m,s = published[a]
        n,t = published[b]
        return (m-n)/math.hypot(s,t)
    kaon, mass, energy, hard = 493.677, .51099895, 210., 80.
    v = math.sqrt(1-(mass/energy)**2)
    p = energy*v
    cos_opening = ((kaon-energy-hard)**2 - p**2 - hard**2)/(2*p*hard)
    assert abs(cos_opening) < 1 and p > 200
    alpha = 1/137.035999
    rate = integrated_soft_factor(v,alpha)
    # Two equal-log intervals defined in the lab give equal relative probabilities
    # direction by direction in the source frame, independent of a common boost.
    gam = math.hypot(kaon, 100.)/kaon
    boost = 100./(kaon*gam)
    for c in [-1., -.65, 0., .59, 1.]:
        doppler = gam*(1+boost*c)
        edges = np.array([.5,1.,2.])/doppler
        np.testing.assert_allclose(np.diff(np.log(edges)),math.log(2),atol=1e-13)
    # A 20 MeV rest-frame photon subject to a 20 MeV lab veto illustrates
    # the angular effect; isotropy assumes an unpolarized, uncut global orientation.
    transition = ((1/gam)-1)/boost
    frac = (1-transition)/2
    margin = .75
    # .75 is the independently known efficiency mean at this fixed rest energy,
    # over frame-matched directions; valid even when acceptance and boost align.
    interval = [max(0.,margin+frac-1),min(margin,frac)]
    az = (np.arange(20000)+.5)/10000-1
    hard_veto = az > transition
    for cover, edge in [(az < .5,interval[0]),(az > -.5,interval[1])]:
        assert abs(np.mean(cover & hard_veto)-edge) <= 1/20000
    return {
        "lattice_totals_normalized_to_Kmu_in_1e-6": published,
        "marginal_width_offset_uncorrected_to_KLOE": difference_in_quoted_widths("no_extra_photon_correction","kloe"),
        "marginal_width_offset_cut_to_KLOE": difference_in_quoted_widths("uniform_veto","kloe"),
        "marginal_width_offset_inclusive_to_E36": difference_in_quoted_widths("inclusive","e36"),
        "data_gap_minus_resolution_shift_in_1e-6": (19.8-14.83)-(16.9-16.1),
        "primary_positron_photon_opening_cosine": cos_opening,
        "one_extra_photon_fraction_per_log_two_at_registered_Born_point": rate*math.log(2),
        "20MeV_rest_photon_uniform_lab_veto_probability": frac,
        "veto_and_extra_efficiency_sharp_interval": interval,
        "rest_energy_bounds_for_20MeV_lab_cut": [20/(gam*(1+boost)),20/(gam*(1-boost))]}


def stable(v):
    if isinstance(v,dict):
        return {k:stable(w) for k,w in v.items()}
    if isinstance(v,(tuple,list)):
        return [stable(w) for w in v]
    return round(float(v),10)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    results=stable(calculate())
    wire=(json.dumps(results,indent=2)+"\n").encode()
    target=HERE/"independent_results.json"
    if verify:
        if json.loads(target.read_bytes()) != results:
            raise ValueError("1979 independent data changed")
    else:
        target.write_bytes(wire)
    print("1979 independent",hashlib.sha256(wire).hexdigest()[:12])
