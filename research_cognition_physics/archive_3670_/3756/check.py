"""Same-device crosschecks of a charge-sensitive mechanical oscillator."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def quadrature(order):
    return np.polynomial.hermite.hermgauss(order)


def hermite_normalized(n, x):
    prev = np.ones_like(x)
    if n == 0:
        return prev
    curr = math.sqrt(2) * x
    for k in range(1, n):
        prev, curr = curr, math.sqrt(2/(k+1))*x*curr - math.sqrt(k/(k+1))*prev
    return curr


def same_n_amplitude(n, widths, centers, order):
    # Integrate two harmonicoscillator wavefunctions analytically in their
    # Gaussian factor and by exact-order Gaussian quadrature in the polynomial.
    wa, wb = widths
    a, b = centers
    k = (1/wa**2 + 1/wb**2) / 4
    mean = (a/wa**2 + b/wb**2)/(4*k)
    log_overlap_factor = -(a-b)**2/(4*(wa**2+wb**2))
    nodes, weights = quadrature(order)
    q = nodes/math.sqrt(k) + mean
    v = hermite_normalized(n, (q-a)/(math.sqrt(2)*wa))
    u = hermite_normalized(n, (q-b)/(math.sqrt(2)*wb))
    return float(np.dot(weights, u*v))*math.exp(log_overlap_factor)/math.sqrt(2*math.pi*wa*wb*k)


def retention(d, noise_order, use_noise, tabulated_g=False):
    n = d["population_for_central_peak"]
    fm, ej, ec = d["mechanical_MHz"], d["Josephson_MHz"], d["charging_MHz"]
    shift = d["Stark_per_phonon_MHz"]
    g = d["tabulated_coupling_MHz"] if tabulated_g else math.sqrt(shift*ej)/2
    nodes, weights = quadrature(noise_order)
    sigma = d["zero_V_bare_spectrum_charge_sigma_in_pairs"] if use_noise else 0
    result = 0.0
    for y, weight in zip(nodes, weights):
        detuning = 8 * ec * math.sqrt(2) * sigma * y
        split = math.hypot(ej, detuning)
        linear = g * detuning/split
        curvature4 = 4*g*g*ej**2/split**3
        stiffness = [fm-curvature4, fm+curvature4]
        widths = [(fm/s)**0.25 for s in stiffness]
        centers = [2*linear/stiffness[0], -2*linear/stiffness[1]]
        amp = same_n_amplitude(n, widths, centers, n+4)
        result += weight * amp*amp/math.sqrt(math.pi)
    return float(result)


def amplitude_law(d):
    volt = np.array(d["disp_drive_mV"])
    x = (volt*1e-3)**2
    n = np.array(d["displaced_occupation"])
    # Endpoints only; each fit-derived occupation has equal nominal weight.
    train = [0, len(x)-1]
    a = np.dot(x[train],n[train])/np.dot(x[train],x[train])
    low_high = [float(n[i]/x[i]) for i in train]
    predictions = (a*x).tolist()
    # Optimal hard uniform output error for all five at exactly registered V:
    # intervals [(n_i-e)/x_i,(n_i+e)/x_i] must intersect.
    errors = [(abs(n[i]*x[j] - n[j]*x[i])/(x[i]+x[j]), i,j)
              for i in range(len(x)) for j in range(i)]
    eps, i, j = max(errors)
    return {"fit_phonons_per_V2": float(a), "endpoint_specific_phonons_per_V2": low_high,
            "predicted_all": predictions, "held_out_residual_obs_minus_pred":
            (n[1:-1]-predictions[1:-1]).tolist(),
            "best_case_uniform_halfwidth_all_phonons": float(eps),
            "limiting_pair_V_mV": [float(volt[j]),float(volt[i])]}


def rounded(v):
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [rounded(x) for x in v]
    return round(v, 9) if isinstance(v, float) else v


def compute(data):
    older, d = data["original_2009"], data["calibration_Ma"]
    cold = older["warm_gate_period_mV"]/2
    lo, hi = older["cold_reported_gate_period_interval_mV"]
    q0 = retention(d, 16, False)
    qn = retention(d, 48, True)
    assert abs(qn-retention(d, 80, True)) < 1e-9
    assert abs(same_n_amplitude(43,[1,1],[0,0],50)-1) < 1e-11
    assert lo <= cold <= hi
    return rounded({
        "LaHaye_2009": {"cold_period_predicted_mV": cold, "cold_observation_mV": [lo,hi],
                        "cold_period_if_even_only_mV": older["warm_gate_period_mV"],
                        "even_only_distance_from_reported_range_mV": older["warm_gate_period_mV"]-hi},
        "Ma_drive": amplitude_law(d),
        "Ma_quench": {"g_from_stark_MHz": math.sqrt(d["Stark_per_phonon_MHz"]*d["Josephson_MHz"])/2,
            "probability_same_n_exact_center": q0, "probability_same_n_bare_noise_transfer": qn,
            "probability_if_rounded_g_22_MHz": retention(d,48,True,True),
            "observed_minus_model_no_noise": d["reported_spectral_central_fraction"]-q0,
            "observed_minus_model_with_noise": d["reported_spectral_central_fraction"]-qn},
        "post_wait_residual_excess_mean_bound_markov":
            math.exp(-2*math.pi*d["mechanical_damping_over_2pi_Hz"]*d["thermalize_wait_ms_lower"]*1e-3)
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--lahaye-supplement", type=Path)
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    if args.lahaye_supplement:
        assert hashlib.md5(args.lahaye_supplement.read_bytes()).hexdigest() == data["original_2009"]["supplement_md5"]
    results = compute(data)
    if args.check:
        assert results == json.loads((HERE/"results.json").read_text(encoding="utf-8-sig"))
        print("3756 check passed")
    else:
        print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
