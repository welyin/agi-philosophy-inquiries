"""Real and dissipative force calibration on one single-electron box."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def response(rates, weights, drive):
    rates = np.asarray(rates, dtype=float)
    weights = np.asarray(weights, dtype=float)
    divisor = rates**2 + drive**2
    return np.array([weights @ (rates**2 / divisor), weights @ (drive*rates / divisor)])


def spin_modes(up, down):
    # Reversible three-state star for an empty dot and its two spin states.
    fermi = 1/3
    matrix = np.zeros((3, 3))
    for i, rate in enumerate((up, down), 1):
        matrix[0, i] = rate * fermi
        matrix[i, 0] = rate * (1 - fermi)
    matrix -= np.diag(matrix.sum(axis=1))
    stationary = np.array([0.5, 0.25, 0.25])
    assert np.linalg.norm(stationary @ matrix) < 1e-12
    root = np.sqrt(stationary)
    symmetric = -root[:, None] * matrix / root[None, :]
    assert np.allclose(symmetric, symmetric.T)
    rates, vectors = np.linalg.eigh(symmetric)
    visible = root * np.array([-1., 1., 1.])
    weights = (vectors.T @ visible)**2
    assert weights[0] < 1e-23 and abs(sum(weights) - 1.) < 1e-10
    return rates[1:], weights[1:]


def diagnostics(rates, weights):
    x, y = response(rates, weights, 1)
    mean = y / x
    variance = sum(weights) / x - 1 - mean**2
    scale = np.asarray(rates)**2 / (1 + np.asarray(rates)**2)
    variance_from_rates = (np.asarray(weights)*scale/x) @ ((1/np.asarray(rates)-mean)**2)
    assert abs(variance-variance_from_rates) < 1e-8 * (1 + variance_from_rates)
    r2 = response(rates, weights, 2) / x
    predicted = np.array([(1+mean**2)/(1+4*mean**2),
                          2*mean*(1+mean**2)/(1+4*mean**2)])
    assert np.max(abs(r2-predicted)) <= 3*max(variance, 0.) + 1e-10
    return mean, max(variance, 0.)


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    source, design = cfg["published"], cfg["prospective"]
    f0 = source["cantilever_kHz_approx"]
    gamma = source["per_state_Gamma_over_2pi_kHz_at_six_loss_peaks"][0]
    nu = source["initial_s_shell_multiplicity"]
    p = design["independent_occupancy"]
    fermi = p/(nu*(1-p)+p)
    total = gamma*(nu*fermi + 1-fermi)
    rate = total/f0
    at_base = response([rate], [1.], 1)
    eq_modes, eq_weights = spin_modes(gamma/f0, gamma/f0)
    assert np.allclose(response(eq_modes, eq_weights, 1), at_base)
    frequencies = design["drive_frequency_factors"]

    two_rates = np.asarray(design["illustrative_free_spectrum_rate_factors"]) * rate
    columns = np.column_stack([response([v], [1.], 1) for v in two_rates])
    two_weights = np.linalg.solve(columns, at_base)
    assert min(two_weights) > 0

    # Second competitor holds the genuine one-electron, two-spin equilibrium
    # fixed. Only the two barriers and the one-electron vertical force change.
    ratio = design["alternative_spin_rate_ratio"]
    low, high = 0., 5.
    for _ in range(60):
        middle = (low+high)/2
        rr, ww = spin_modes(middle, ratio*middle)
        xx, yy = response(rr, ww, 1.)
        if xx/yy < rate:
            low = middle
        else:
            high = middle
    sr, sw = spin_modes(high, ratio*high)
    s_gain = at_base[0]/response(sr, sw, 1.)[0]
    cases = {}
    for key, rates, weights in (("single", [rate], [1.]),
            ("two_independent_passive_modes", two_rates, two_weights),
            ("same_dot_unequal_spin_channels", sr, s_gain*sw)):
        assert np.allclose(response(rates, weights, 1), at_base, rtol=0., atol=1e-10)
        mean, var = diagnostics(rates, weights)
        values = [response(rates, weights, f) for f in frequencies]
        ratios = [v/at_base for v in values]
        cases[key] = dict(rates_over_drive=np.asarray(rates).tolist(),
                          static_weights_in_single_static_units=np.asarray(weights).tolist(),
                          total_static_in_single_static_units=float(sum(weights)),
                          weighted_inverse_rate=mean, variance=var,
                          ordered_frequencies_kHz=[f*f0 for f in frequencies],
                          ordered_real_loss=[v.tolist() for v in values],
                          ordered_ratios_to_corresponding_166_kHz_quadrature=[v.tolist() for v in ratios],
                          double_frequency_mean_dissipated_power_ratio=2*ratios[-1][1])
    # Stress-test the analytic finite-budget bound on seeded finite spectra.
    rng = np.random.default_rng(2470)
    for _ in range(128):
        diagnostics(np.exp(rng.uniform(-3, 3, 7)), rng.uniform(0.01, 1, 7))
    return dict(round=2470, at_half_occupancy_fermi=fermi,
                conditional_lambda_over_2pi_kHz=total, cases=cases,
                alternate_spin_Gamma_over_2pi_kHz=[high*f0,ratio*high*f0],
                requisite_one_electron_force_gain=math.sqrt(s_gain),
                double_quadrature_halfwidth_over_original_real=3*design["variance_budget"])


def tidy(x):
    if isinstance(x, dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    return round(float(x), 10) if isinstance(x,(float,np.floating)) else x


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    encoded = json.dumps(tidy(run()), ensure_ascii=False, indent=2) + "\n"
    target = HERE / "results.json"
    if args.check:
        if target.read_text(encoding="utf8") != encoded:
            raise SystemExit("different from saved results")
    else:
        target.write_text(encoded, encoding="utf8")
    print("2470 OK", hashlib.sha256(encoded.encode()).hexdigest()[:12])
