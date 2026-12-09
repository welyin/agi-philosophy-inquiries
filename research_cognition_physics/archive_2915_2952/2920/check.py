"""Reproduce the two-site shell/cargo experiment from the local input cards."""
from pathlib import Path
import argparse
import json
import math
import numpy as np


ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def shell_spectrum(clock, shell, r):
    # Rationalized normal frequency changes in the oscillator ground band.
    gm = shell["G"] * shell["shell_mass"]
    h = shell["radial_fractional_half_thickness"]
    i1 = math.log((1 + h) / (1 - h)) / (2 * h)
    i3 = ((1 - h) ** -2 - (1 + h) ** -2) / (4 * h)
    n = 1 - gm * i1 / r
    t = gm * i3 / (5 * r**3)
    def correction(w):
        return sum(e / (math.sqrt(w*w + e) + w) for e in [t, t, -2*t]) / 2
    w0, w1 = clock["omega"]
    return n, n * (correction(w1) - correction(w0))


def heat_table(p, c, eta, coherent=True):
    # A and B may even have a stationary 01/10 coherence.
    diag = [1 - 2*p+c, p-c, p-c, c]
    rho = np.diag(diag).astype(complex)
    if coherent:
        rho[1, 2] = 0.8j * (p-c)
        rho[2, 1] = rho[1, 2].conjugate()
    assert min(np.linalg.eigvalsh(rho)) >= -1e-14
    s = np.eye(4, dtype=complex)
    s[1:3, 1:3] = [[math.sqrt(1-eta), -1j*math.sqrt(eta)],
                     [-1j*math.sqrt(eta), math.sqrt(1-eta)]]
    u = np.kron(np.eye(2), s)
    energies = np.diag([i.bit_count() for i in range(8)])
    assert np.allclose(energies @ u, u @ energies)
    table = np.zeros((2, 3))
    for k, weight in enumerate([1-p, p]):
        pk = np.diag([int(k == 0), int(k == 1)])
        after = u @ np.kron(rho, weight*pk) @ u.conjugate().T
        for state, prob in enumerate(after.diagonal().real):
            i, k_final = state // 4, state % 2
            table[i, 1+k_final-k] += prob
    return table


def measurements(p, c, eta, ordinary, d, calibration):
    tab = heat_table(p, c, eta)
    assert np.allclose(tab, heat_table(p, c, eta, False))
    h = eta*p*(1-p)
    marg = tab.sum(axis=0)
    assert np.allclose(marg, [h, 1-2*h, h])
    post = tab[1] / marg
    assert np.allclose(post[[0, 2]], [(p-c)/(1-p), c/p])
    assert np.isclose(post[1], (p-eta*((1-p)*c + p*(p-c)))/(1-2*h))
    assert np.allclose(tab.sum(axis=1), [1-p, p])
    work = np.array([[calibration[0], calibration[0]+ordinary],
                     [calibration[1], calibration[1]+ordinary+d]])
    conditional = work @ tab / marg
    shell_contrast = (conditional[1, 2] - conditional[1, 0]
                      - conditional[0, 2] + conditional[0, 0])
    trits = np.array([-1, 0, 1])
    covariance = float((work[1] - work[0]) @ tab @ (trits - marg @ trits))
    rho = (c - p*p) / (p*(1-p))
    assert abs(shell_contrast-d*rho) < 1e-17
    assert abs(covariance-eta*d*(c-p*p)) < 1e-17
    return {"joint_11": c, "source_slope": rho, "energy_label_and_trit": tab.tolist(),
            "hot_label_given_minus_zero_plus": post.tolist(),
            "mean_residual_per_layout": (work @ tab.sum(axis=1)).tolist(),
            "heat_work_covariance_difference": covariance,
            "heat_energy_work_covariance_difference": 2*covariance,
            "signed_conditional_work_contrast": shell_contrast}


def calculate(inputs):
    clock, shell, old = [read_json(ROOT / inputs[k]) for k in ["clock", "shell", "old_work"]]
    p = inputs["p"]
    r0 = shell["radii"][0]
    n0, g0 = shell_spectrum(clock, shell, r0)
    refc = inputs["prepared_joint_11"]
    out = {}
    for name in ["training", "holdout"]:
        r, eta = (inputs[name][k] for k in ["radius", "eta"])
        n, g = shell_spectrum(clock, shell, r)
        d = g0 - g
        if name == "training":
            assert abs(d-old["positive_recovered_work_difference"]) < 1e-16
        ordinary = clock["flat_carrier"]*(n0-n)
        rows = [measurements(p, c, eta, ordinary, d, inputs["training_zero_label_residual"])
                for c in inputs["source_control_menu_joint_11"]]
        means = [row["mean_residual_per_layout"] for row in rows]
        assert np.max(np.ptp(means, axis=0)) < 1e-16
        assert abs(inputs["gap"] - clock["flat_carrier"]) < 1e-14
        binary_excited_when = (p-eta*((1-p)*refc + p*(p-refc))) / (1-2*eta*p*(1-p))
        out[name] = {"radius": r, "eta": eta, "D": d,
                     "spin_redshift_term": ordinary, "trit_plus_or_minus_rate": eta*p*(1-p),
                     "sharp_contrast_interval": [-d*p/(1-p), d],
                     "reference_zero_conditional_excited": binary_excited_when,
                     "rows": rows}
    rho = (refc - p*p)/(p*(1-p))
    e_source = 2*inputs["conditional_source_frequency_error"]
    family = inputs["family_risk"]
    l = inputs["residual_work_halfspan"]
    mgrid = inputs["threshold_grid_levels"]
    s = inputs["conditional_sampling_halfwidth"]
    min_prob = inputs["minimum_sign_probability"]
    # Allocate risk alpha/3 to each of sign counts, conditional work statistics, and source calibration.
    m = math.ceil(2*l*l*math.log(48/family)/s**2)
    launches = math.ceil(2*m/min_prob)
    assert launches * min_prob / 8 > math.log(24/family)
    cond_err = inputs["conditional_instrument_bias"] + l/mgrid + s
    source_err = inputs["conditional_source_frequency_error"]
    msource = math.ceil(math.log(24/family)/(2*source_err**2))
    # Source calibration uses the first msource in BOTH B=0 and B=1 bins.
    nsource = math.ceil(2*msource/.30)
    assert nsource*.30/8 > math.log(12/family)
    assert min(out[k]["trit_plus_or_minus_rate"] for k in ["training","holdout"]) > min_prob
    eps_shell = inputs["geometry_work_calibration_halfwidth_short"]
    dmid = out["holdout"]["D"]
    rad = max(inputs["training"]["radius"], inputs["holdout"]["radius"])
    dremote = inputs["remote_distance_min"]
    rmax = (1+shell["radial_fractional_half_thickness"])*rad
    # Fixed remote energies in a static Newtonian field of a centered inversion-even shell.
    remote_one_layout_one_leg = (2*shell["G"]*shell["shell_mass"]
            *inputs["remote_absolute_energy_variation_max"]*rmax**2
            /(dremote**3*(1-rmax/dremote)))
    work_err = 4*cond_err
    pred_err = (abs(rho)+e_source)*eps_shell + dmid*e_source
    out["finite_budget"] = {
        "m_per_signed_group": m, "launches_each_layout_radius": launches,
        "m_per_remote_calibration_group": msource, "launches_sacrificed_source": nsource,
        "family_failure_upper": family,
        "one_bit_expectation_quantization_error": l/mgrid, "H_observed_halfwidth": work_err,
        "rho_calibration_halfwidth": e_source, "holdout_prediction_halfwidth_at_reference": pred_err,
        "holdout_predicted_vs_measured_halfwidth": pred_err+work_err,
        "holdout_reference_positive_with_budget": rho*dmid > pred_err+work_err,
        "remote_one_layout_leg_bias_bound": remote_one_layout_one_leg,
        "remote_four_conditional_means_bound": 4*remote_one_layout_one_leg,
        "coarse_work_halfspan_to_holdout_signal": l/(rho*dmid)}
    assert out["finite_budget"]["holdout_reference_positive_with_budget"]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true", help="compare with the saved result (default)")
    args = parser.parse_args()
    answer = calculate(read_json(ROOT / "inputs.json"))
    target = ROOT / "results.json"
    if args.write:
        target.write_text(json.dumps(answer, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    else:
        assert json.loads(target.read_text(encoding="utf-8")) == answer
    print("2920 passed", json.dumps(answer["finite_budget"], ensure_ascii=False))
