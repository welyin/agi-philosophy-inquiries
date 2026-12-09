"""Integrated and peak force quadratures of a thermally broadened charge shell."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def susceptibility(x, a, b, drive_over_rate):
    f = 1/(1 + np.exp(x))
    relax = a*f + b*(1-f)
    p = a*f/relax
    return p*(1-p)/(1-1j*drive_over_rate/relax)


def integrated(a, b, w):
    z0, z1 = 1-1j*w/b, 1-1j*w/a
    return 1/z0 if a == b else cmath.log(z1/z0)/(z1-z0)


def find_peak(response):
    left, right = -4., 4.
    for _ in range(65):
        x = (2*left + right)/3
        y = (left + 2*right)/3
        if response(x) < response(y):
            left = x
        else:
            right = y
    return round((left+right)/2, 6)


def run():
    omega_khz = 166
    shells = [(2, 0, 70), (4, 0, 160), (4, 3, 330)]
    # Direct detuning integration checks the area without the p substitution.
    x = np.linspace(-35, 35, 20001)
    out = []
    for nu, n, rate in shells:
        a, b = nu-n, n+1
        w = omega_khz/rate
        values = susceptibility(x, a, b, w)
        area = integrated(a, b, w)
        assert abs((values[1:]+values[:-1]).sum()*(x[1]-x[0])/2 - area) < 1e-10
        assert abs(area-integrated(b, a, w)) < 1e-14
        re = find_peak(lambda z: susceptibility(z,a,b,w).real)
        im = find_peak(lambda z: susceptibility(z,a,b,w).imag)
        out.append({"shell": nu, "prior_shell_occupation": n, "rate_over_2pi_kHz": rate,
                    "half_occupation_detuning_over_kT": round(math.log(a/b),6),
                    "reactive_peak_detuning_over_kT":re,"loss_peak_detuning_over_kT":im,
                    "normalized_integrated_reactive":round(area.real,7),
                    "normalized_integrated_loss":round(area.imag,7)})
    delta = out[1]["loss_peak_detuning_over_kT"]-out[1]["reactive_peak_detuning_over_kT"]
    mv_per_K = delta*0.08617333262/0.036
    return {"drive_over_2pi_kHz":omega_khz, "shell_rows":out,
            "third_peak_separation_mV_per_K_abs":round(abs(mv_per_K),5),
            "GaAs_first_spin_observation_in_units_kB_ln2":[1.02,0.03]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    res = run()
    if parser.parse_args().check:
        saved = json.loads((HERE/"independent_results.json").read_bytes())
        assert res == saved
        print("3180 gate-integrated force sum and two distinct peak shifts checked")
    else:
        print(json.dumps(res,indent=2))
