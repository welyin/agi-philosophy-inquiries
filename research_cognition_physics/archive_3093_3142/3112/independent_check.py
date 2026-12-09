"""Independent hypercubic spectral and finite-time readout, in lattice units."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def m_squared(rest):
    return 4*math.sinh(rest/2)**2


def tuned(rest):
    return (math.sinh(rest)/rest-1)/m_squared(rest)


def spectrum(rest, s, momenta):
    x = [4*math.sin(p/2)**2 for p in momenta]
    temporal_coefficient = math.prod(1-s*z for z in x)
    spatial_kernel = (1-temporal_coefficient)/s
    energy = math.acosh(1+(m_squared(rest)+spatial_kernel)/(2*temporal_coefficient))
    residue = 1/(2*temporal_coefficient*math.sinh(energy))
    return energy, residue


def evaluate():
    masses = [0.8, 1.7]
    s = tuned(masses[0])
    assert 0 < s < 0.25
    windows = []
    for mass in masses:
        slope = mass/math.sinh(mass)*(1+s*m_squared(mass))
        axis_results = []
        for n in [16, 32, 64, 128]:
            k = 2*math.pi/n
            energy, _ = spectrum(mass, s, [k, 0, 0])
            axis_results.append({"N": n, "secant": (energy**2-mass**2)/k**2})
        assert abs(axis_results[-1]["secant"]-slope) < 0.0002
        windows.append({"aM": mass, "unit_slope_tuning": tuned(mass),
                        "c_squared_at_pole": slope, "axis_secants": axis_results})
    momentum = [2*math.pi/16, 2*math.pi/16, 0]
    energies, residues = map(np.array, zip(*(spectrum(m, s, momentum) for m in masses)))
    overlaps = np.array([[1., .9], [.4, -1.]])

    def correlator(t):
        return (overlaps*(residues*np.exp(-t*energies)))@overlaps.T

    two, three = correlator(2), correlator(3)
    whitening = np.linalg.inv(np.linalg.cholesky(two))
    recovered = np.sort(-np.log(np.linalg.eigvalsh(whitening @ three @ whitening.T)))
    assert np.allclose(recovered, energies, rtol=1e-12)
    effective = [math.log(correlator(t)[0, 0]/correlator(t+1)[0, 0]) for t in (1, 2, 5)]
    assert effective[0] > effective[1] > effective[2] > energies[0]
    real_time = .85
    # +i * [O_1(t),O_2(0)], two positive poles, in this convention.
    retarded = 2*sum(overlaps[0]*overlaps[1]*residues*np.sin(real_time*energies))
    return {"chosen_cross_coefficient": s, "minimum_B_over_brillouin_zone": (1-4*s)**3,
            "masses": windows, "diagonal_16_two_pole_energies": energies.tolist(),
            "gevp_t2_t3": recovered.tolist(), "single_probe_effective_E_t1_t2_t5": effective,
            "retarded_cross_at_t_0p85": float(retarded)}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(format(value, ".9g")) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = rounded(evaluate())
    path = ROOT/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == values
        print("3112 independent positive spectrum, finite windows and GEVP verified")
    else:
        path.write_text(json.dumps(values, indent=2)+"\n", encoding="utf-8")
