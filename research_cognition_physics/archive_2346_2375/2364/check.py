"""Predict a held-out TES peak without normalizing by it, audit thermal accounting."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def peak_prediction(h0, h1, b0, b1, b2):
    same = h0 / b0
    shifted = (h1 - same * b1) / b0
    return same * b2 + shifted * b1, shifted / (same + shifted)


def calculate(p):
    h = np.array(p["heralded_peaks_0_1_2"], dtype=float)
    b = np.array(p["companion_window_peaks_0_1_2"], dtype=float)
    dh = np.array(p["heralded_standard_uncertainties"], dtype=float)
    db = np.array(p["companion_standard_uncertainties"], dtype=float)
    inputs = np.concatenate((h[:2], b))
    uncertainties = np.concatenate((dh[:2], db))
    predicted, q = peak_prediction(*inputs)
    assert q > 0 and predicted > 0
    boxes = []
    for scale in [1, 2]:
        lo, hi = inputs - scale * uncertainties, inputs + scale * uncertainties
        # Verify all derivative signs throughout the rectangle before using its corners.
        assert hi[2] * hi[4] - lo[3]**2 < 0       # decreasing in h0
        assert lo[1] * lo[2] - 2*hi[0]*hi[3] > 0  # increasing in b1
        assert 2*hi[0]*hi[3]**2 < lo[2]*(lo[0]*lo[4] + lo[1]*lo[3])  # b0 decreasing
        bounds = [peak_prediction(*(inputs + scale * uncertainties * s))[0]
                  for s in itertools.product([-1, 1], repeat=5)]
        measured = (h[2] - scale*dh[2], h[2] + scale*dh[2])
        boxes.append({"scale": scale, "predicted_peak": [min(bounds), max(bounds)],
                      "held_out_peak": list(measured),
                      "ranges_overlap": bool(min(bounds) <= measured[1] and max(bounds) >= measured[0])})
    ep = p["h_J_s"] * p["c_m_s"] / (p["photon_nm"] * 1e-9)
    # Two genuine simultaneous-pairing alternatives for the same window marginals.
    positive = np.array([h[1:].sum() / h.sum(), b[1:].sum() / b.sum()])
    lower = max(0.0, positive.sum() - 1)
    upper = min(positive)
    for both in [lower, upper]:
        joint = np.array([[1 - positive.sum() + both, positive[1] - both],
                          [positive[0] - both, both]])
        assert joint.min() >= -1e-13 and np.allclose([joint[1].sum(), joint[:, 1].sum()], positive)
    # Impulse: C theta(0+) = E. The two equal time constants and temperature readouts
    # give different time integrals of bath power and electrical-bias power.
    tau = p["response_time_us"] * 1e-6
    control = []
    for f in p["illustrative_bath_fractions"]:
        g_per_c = f / tau
        k_per_c = (1 - f) / tau
        tau_model = 1 / (g_per_c + k_per_c)
        bath = g_per_c * tau_model * ep
        work = -k_per_c * tau_model * ep
        assert abs((bath - work) / ep - 1) < 1e-12
        control.append({"bath_fraction": f, "identical_effective_decay_us": tau_model * 1e6,
                        "excess_bath_J_per_full_deposition": bath,
                        "excess_electrical_bias_work_J_per_full_deposition": work})
    def clean(o):
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, float):
            return float(format(o, ".12g"))
        return o
    return clean({"round": p["round"], "predicted_two_peak": predicted,
        "reported_two_peak": h[2], "predicted_minus_reported": predicted - h[2],
        "effective_extra_quantum_per_herald": q,
        "path_total_given_true_herald_percent": 100*q/p["true_herald_fraction_table"],
        "error_rectangles_not_probability_intervals": boxes,
        "heralded_and_next_window_positive_given_three_reported_classes": positive.tolist(),
        "positive_in_both_windows_frechet_range": [lower, upper],
        "positive_both_if_independent": np.prod(positive),
        "J_per_812nm_photon": ep, "eV_per_812nm_photon": ep/p["eV_J"],
        "received_extra_optical_energy_equivalent_J_per_herald": q*ep,
        "one_photon_peak_spacing_in_reported_FWHM_units": (ep/p["eV_J"])/p["TES_FWHM_eV"],
        "pump_period_us": 1000/p["pump_frequency_kHz"],
        "thermal_countermodels": control})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    data = (json.dumps(calculate(inputs), indent=2, allow_nan=False) + "\n").encode("utf8")
    target = HERE / "results.json"
    if args.check:
        if target.read_bytes() != data:
            raise SystemExit("2364 result mismatch")
    else:
        with target.open("xb") as output:
            output.write(data)
    print("2364", hashlib.sha256(data).hexdigest()[:12])
