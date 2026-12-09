"""Reproduce Fluehmann et al. Fig. 3 nominal displacement bounds; no fitted scale."""
from __future__ import annotations

import argparse
import cmath
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def seed_characteristic(z, basis, r):
    modulus2 = abs(z)**2
    if basis == "squeezed":
        return math.exp(-0.5*((z.real*math.exp(r))**2+(z.imag*math.exp(-r))**2))
    vacuum = math.exp(-0.5*modulus2)
    return vacuum if basis == "ground" else (1-modulus2)*vacuum


def cat_characteristic(b, d, basis, r):
    def unnormalized(probe):
        total = 0j
        for left in (-d,d):
            for right in (-d,d):
                phase = (-left*probe.conjugate() + (probe-left)*right.conjugate()).imag
                total += cmath.exp(1j*phase)*seed_characteristic(probe-left+right,basis,r)
        return total
    return unnormalized(b)/unnormalized(0j)


def position_quadrature(b, d, basis, r):
    # Integration in dimensionless position x; no excitation truncation.
    x = np.linspace(-25.,25.,5001)
    def shifted(z):
        q = x-math.sqrt(2)*z.real
        width = math.exp(-r) if basis == "squeezed" else 1.
        base = np.exp(-0.5*(q/width)**2)
        if basis=="one_phonon":
            base *= math.sqrt(2)*q
        return base*np.exp(1j*math.sqrt(2)*z.imag*(x-z.real/math.sqrt(2)))
    w = abs(shifted(d)+shifted(-d))**2
    return (w*np.exp(1j*math.sqrt(2)*b.imag*x)).sum()/w.sum()


def calculate(config):
    b = 1j*math.pi
    a = config["alpha_A_real"]
    a_ref = config["reference_A_real"]
    factor = (1-math.cos(a*b.imag))/2
    factor_ref = (1-math.cos(a_ref*b.imag))/2
    grids = {}
    for option in config["angle_grid_options"]:
        endpoint = option.startswith("include")
        maxima = {}
        for seed in config["bases"]:
            angles = np.linspace(0.,2*math.pi,config["angles"],endpoint=endpoint)
            values = []
            for f in angles:
                d = config["cat_displacement_abs_over_B"]*abs(b)*cmath.exp(1j*f)
                exact = cat_characteristic(b,d,seed,config["squeeze_r"])
                by_position = position_quadrature(b,d,seed,config["squeeze_r"])
                assert abs(exact-by_position)<1e-11
                values.append(abs(exact.real))
            maxima[seed]=max(values)
        grids[option]={"max_abs_Re_chi_by_seed":maxima,
                       "max_abs_S_at_actual_setting":factor*max(maxima.values()),
                       "max_abs_S_at_A3":factor_ref*max(maxima.values())}
    observed = config["measured_max_abs_S"]
    quanta=a*a/4
    return {"nominal_geometric_phase_mod_2pi_rad":math.remainder(a*b.imag,2*math.pi),
            "cosine_transfer_gain":math.cos(a*b.imag),"state_independent_abs_S_bound":factor,
            "state_specific":grids,
            "measured_central_max_minus_state_independent_bound":observed-factor,
            "read_port_equal_half_allowance_to_cover_central_gap":(observed-factor)/2,
            "minimum_extra_phase_rad_if_only_phase_is_changed":
                2*math.asin(math.sqrt(observed))-abs(math.remainder(a*b.imag,2*math.pi)),
            "unconditioned_added_motional_quanta":quanta,
            "added_motional_energy_J":config["h_Js"]*config["f_Hz"]*quanta}


def compare(first,second):
    if isinstance(first,dict):
        assert first.keys()==second.keys()
        for key in first:
            compare(first[key],second[key])
    else:
        assert math.isclose(first,second,rel_tol=1e-11,abs_tol=1e-13),(first,second)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    results=calculate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8")))
    target=HERE/"independent_results.json"
    if args.check:
        compare(results,json.loads(target.read_text(encoding="utf8")))
        print("3914 independent: two displacement calculations and marginal test passed")
    else:
        target.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
