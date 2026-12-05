"""Three finite temperatures: independent isothermal work and actual equal-speed impulse samples."""
import argparse
import hashlib
import json
from math import acos, ceil, cos, exp, log, sin, sqrt
from pathlib import Path

import numpy as np


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=2e-12, atol=2e-12)


def spectrum(left, right):
    u, v = left.reshape(-1)/sqrt(3), right.reshape(-1)/sqrt(3)
    hop = -.5*np.eye(9)
    h = np.block([[-np.outer(u, u.conj()), hop], [hop, -np.outer(v, v.conj())]])
    values = np.linalg.eigvalsh(h)
    s = 1.0 if np.allclose(left, right, atol=1e-14, rtol=0) else abs(np.vdot(u, v))
    r = np.sqrt(np.array([1+s, 1-s])/2)
    predicted = np.r_[-.5-r, -.5+r, [-.5]*7, [.5]*7]
    same(values, np.sort(predicted))
    return values


def thermal(energy, beta):
    weights = np.exp(-beta*(energy-min(energy)))
    return weights/weights.sum(), min(energy)-log(weights.sum())/beta


def read(energies, offsets):
    transforms, rival, free, example = [], [], [], {}
    for n, (spectrum_e, offset) in enumerate(zip(energies, offsets)):
        mass = 20 + spectrum_e + offset
        shift = 20
        speed_over_c = .2
        gamma = 1/sqrt(1-speed_over_c**2)
        signed_impulse_times_c = gamma*speed_over_c*mass
        same(mass, signed_impulse_times_c/(gamma*speed_over_c))
        interval = [thermal(spectrum_e, beta) for beta in [1., 2., 3.]]
        f = np.array([x[1] for x in interval])
        m = np.array([w@np.exp(-(mass-shift)) for w, _ in interval[:2]])
        constant_mass = shift-log(m[0])
        competing = np.array([w@np.exp(-np.full_like(mass, constant_mass-shift))
                              for w, _ in interval[:2]])
        same(competing[0], m[0])
        derivative = log(m[1]/m[0])
        same(derivative, -(3*f[2]-4*f[1]+f[0]))
        transforms.append(derivative)
        rival.append(log(competing[1]/competing[0]))
        free.append(f)
        if n == 3:
            probs = interval[1][0]
            q = 4.
            k = q*q/(np.hypot(mass, q)+mass)
            mean = probs@k
            mass_from_mean = .5*(q*q/mean-mean)
            gap = probs@mass - mass_from_mean
            same(gap, q*q/(2*mean*mean)*(probs@((k-mean)**2/k)))
            example = {"true_mean_inertia": float(probs@mass),
                       "apparent_inertia_from_mean_fixed_impulse_work": float(mass_from_mean),
                       "difference": float(gap)}
    signs = np.array([1., -1., -1., 1.])
    return signs@np.array(free), signs@transforms, signs@rival, example


def rounded(x):
    return round(float(x), 10) + 0.


def calculate():
    cfg = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
    assert float(cfg["hopping_over_gap"]) == .5 and float(cfg["singlet_gap"]) == 1
    assert float(cfg["rest_energy_offset_over_gap"]) == 20 and float(cfg["impulse_times_c_over_gap"]) == 4
    u = np.diag(np.exp(2j*np.pi*np.arange(3)/3))
    theta = acos(2**(-.25))
    r = np.array([[cos(theta),-sin(theta),0], [sin(theta),cos(theta),0], [0,0,1]])
    spectra = [spectrum(a, b) for a in [np.eye(3), u] for b in [np.eye(3), r@u@r.T]]
    free, signal, rival, example = read(spectra, [0]*4)
    same(read(spectra, [.6, -.4, .23, .18])[1], signal)
    inferred = (4*free[1] - free[0] - signal)/3
    same(inferred, free[2])
    same(rival, 0)
    lo, hi = exp(-.5), exp(1.5)
    budget = ceil((hi-lo)**2*log(16/.01)/(2*(lo*(1-exp(-.005)))**2))
    return {"mixed_reversible_free_energy_over_g_at_beta_g_1_2_3": list(map(rounded,free)),
            "impulse_score_four_log_ratios": rounded(signal),
            "same_first_temperature_calibrated_flat_inertia_score": rounded(rival),
            "third_temperature_predicted_from_first_two_works_and_impulses": rounded(inferred),
            "if_flat_inertia_were_used_to_predict_third_work": rounded((4*free[1]-free[0])/3),
            "at_11_beta_g_2": {k:rounded(v) for k,v in example.items()},
            "conservative_independent_samples_per_all_eight_cells_for_0.005_log_accuracy": budget}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    data = (json.dumps(calculate(), indent=2)+"\n").encode("utf-8")
    out = Path(__file__).with_name("independent_results.json")
    if args.check:
        if out.read_bytes() != data:
            raise SystemExit("three-temperature work/impulse results differ")
    else:
        out.write_bytes(data)
    print("2082 finite-temperature impulse and mechanical work test", hashlib.sha256(data).hexdigest()[:12])
