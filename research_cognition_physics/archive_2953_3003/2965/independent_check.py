"""Zero-flux cone moment sensitivity to radial weight and orbital-spin calibration."""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path

import numpy as np


def spectral_aperture_check():
    # Radial densities of angular orbitals of the complete second Landau level.
    # The guiding-center occupation m fixes the measured angular harmonic m-2.
    abscissae, weights = np.polynomial.legendre.leggauss(96)
    cutoff = 13 * math.pi / (3 * math.sqrt(3))
    x = cutoff * (abscissae + 1) / 2
    density = [np.zeros_like(x) for _ in range(3)]
    for m in range(80):
        j, k = min(2, m), max(2, m)
        laguerre = sum((-1)**i * math.comb(k, j-i) * x**i / math.factorial(i)
                       for i in range(j+1))
        radial = np.exp(-x) * x**(k-j) * laguerre**2 * math.exp(math.lgamma(j+1)-math.lgamma(k+1))
        density[(m-2) % 3] += radial
    integral = float(cutoff/2 * (weights @ ((x-5)*(density[2]-2*density[1]+density[0]))))
    assert 2.67188677 < integral < 2.67188679
    published_lower = 0.212 + 2*0.876 + 0.868 - (0.002 + 2*0.001 + 0.005)
    return integral, published_lower - integral

BASE = Path(__file__).resolve().parent


def calculate():
    # Equations (25)--(29), (38)--(41) of the authors' preprint with q=0, s=3.
    offset = [0, 3, 9]
    spin = [F(1,2),F(3,2),F(5,2)]
    ideal = [(1-12*j*j)/9+shift for j,shift in zip(spin,offset)]
    assert ideal == [-F(2,9),F(1,9),F(7,9)]
    dr2_over_two = F(8**2-6**2,2)
    mass_for_half = F(1,2)/(9*dr2_over_two)
    assert mass_for_half == F(1,252)
    # Construct explicit normalized nonnegative three-annulus mean intensity data.
    low = [F(1,2),F(1,2),F(0)]
    high = [low[0], low[1]-mass_for_half, mass_for_half]
    energy_radius = [F(4), F(36), F(64)]
    diffs=[]
    for n in range(3):
        kernel = [r/2-(2*n+1) for r in energy_radius]
        change = sum(w*(b-a) for w,a,b in zip(kernel,low,high))
        assert sum(low)==sum(high) and low[0]==high[0] and 9*change==F(1,2)
        diffs.append(float(change))
    max_s = F(5,2)
    spin_error, moment_error, tail_mass = F(1,1000), F(4,1000), F(6,10000)
    total = 12*(2*max_s*spin_error+spin_error**2) + 9*(moment_error+dr2_over_two*tail_mass)
    assert 2*total < F(1,2)
    moment, separation = spectral_aperture_check()
    return {"sampled_peak_from_80_guiding_center_orbitals":moment,
            "lower_measured_second_difference_minus_peak":separation,
            "ideal_zero_flux_moments_n0_n1_n2":list(map(float,ideal)),
            "moment_changes_one_radial_redistribution":diffs,
            "single_state_weight_that_mimics_half_central_charge":float(mass_for_half),
            "proposed_conditional_max_halfwidth_on_c":float(total),
            "quoted_support_mean_r_squared_over_lB2":[36,64]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check",action="store_true")
    modes.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=BASE/"independent_results.json"
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        saved=json.loads(path.read_bytes())
        assert result.keys()==saved.keys()
        for k,v in result.items():
            if isinstance(v,list):
                assert len(saved[k])==len(v) and all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(v,saved[k]))
            else:
                assert math.isclose(v,saved[k],abs_tol=1e-12)
        print("2965 zero-flux cone moments and finite-tail identification checked.")
