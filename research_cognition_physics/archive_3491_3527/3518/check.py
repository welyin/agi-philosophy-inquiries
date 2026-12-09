"""Zero-field electric impulse and a calibrated mechanical shear-force meter."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PAIRS = list(itertools.combinations(range(4), 2))


def block(a, b):
    return np.block([[a, np.zeros_like(a)], [np.zeros_like(b), b]])


def propagator(stiffness, t):
    eigen, axes = np.linalg.eigh(stiffness)
    freq = np.sqrt(eigen)
    co = (axes * np.cos(freq * t)) @ axes.T
    si = (axes * (np.sin(freq * t) / freq)) @ axes.T
    return np.block([[co, si], [-stiffness @ si, co]])


def row_from_kernel(kernel):
    return np.array([kernel[a, b] - kernel[b, a] for a, b in PAIRS])


def frequency_components(freq):
    components = []
    for j, omega in enumerate(freq):
        co, si = np.zeros((4, 4)), np.zeros((4, 4))
        co[j, j] = co[j + 2, j + 2] = 1
        si[j, j + 2], si[j + 2, j] = 1 / omega, -omega
        for s in (1, -1):
            components.append((s * omega, (co - 1j * s * si) / 2))
    return components


def design_windows(rows, count):
    residual = rows.copy()
    selection = []
    for _ in range(count):
        index = int(np.argmax(np.linalg.norm(residual, axis=1)))
        vector = residual[index] / np.linalg.norm(residual[index])
        residual -= np.outer(residual @ vector, vector)
        selection.append(index)
    return sorted(selection)


def laboratory_flow(stiffness, inverse_mass, t):
    """Integrate lab-frame Hamilton equations by independent fourth-order steps."""
    zero = np.zeros_like(stiffness)
    generator = np.block([[zero, inverse_mass], [-stiffness, zero]])
    count = max(1, int(np.ceil(abs(t) * 400)))
    step = generator * (t / count)
    identity = np.eye(4)
    update = identity + step @ (identity + step @ (identity / 2 +
                step @ (identity / 6 + step / 24)))
    return np.linalg.matrix_power(update, count)


def calculate(p):
    mass, charge, freq = (np.array(p[key]) for key in ("mass", "charge", "frequencies"))
    chi = np.array(p["trap_shear"])
    kub, tau, width = (p[key] for key in ("kappa", "pulse_duration", "meter_width"))
    v, w = np.sqrt(mass / mass.sum())
    basis = np.array([[v, w], [w, -v]])
    qop = basis.T @ np.diag(charge / mass) @ basis
    ref = np.diag(freq ** 2)
    bond_k = np.prod(mass) / mass.sum() * (freq[1] ** 2 - freq[0] ** 2)
    bond = np.array([[1., -1.], [-1., 1.]])
    force_k = freq[0] ** 2 * basis.T @ np.diag(chi) @ basis
    force_k[1, 1] += p["bond_shear"] * (freq[1] ** 2 - freq[0] ** 2)
    force = -2 * block(force_k, np.eye(2))
    plus = propagator(ref + 2 * kub / tau * qop, tau)
    minus = propagator(ref - 2 * kub / tau * qop, tau)
    harmonic_terms = [(a + b, ca.T @ force @ cb) for a, ca in frequency_components(freq)
                      for b, cb in frequency_components(freq)]

    def design_row(delay):
        mid = sum(mat * np.exp(1j * nu * (delay + width / 2)) *
                  np.sinc(nu * width / (2 * np.pi)) for nu, mat in harmonic_terms)
        return row_from_kernel(plus.T @ mid.real @ minus)

    g = p["design_delay_grid"]
    times = np.linspace(g["first"], g["last"], round((g["last"] - g["first"]) / g["spacing"]) + 1)
    rows = np.array([design_row(t) for t in times])
    idx = design_windows(rows, g["count_selected"])
    matrix, delays = rows[idx], times[idx]
    moment = np.array([0, qop[0, 0] / 2, qop[0, 1] / 2,
                       qop[1, 0] / 2, qop[1, 1] / 2, 0])
    hold_row = design_row(p["holdout_start"])
    weights_mu = np.linalg.solve(matrix.T, moment)
    weights_hold = np.linalg.solve(matrix.T, hold_row)

    # Positions and momenta in the directly instrumented particle coordinates.
    trans = block(np.diag(1 / np.sqrt(mass)) @ basis, np.diag(np.sqrt(mass)) @ basis)
    im = np.diag(1 / mass)
    klab = freq[0] ** 2 * np.diag(mass) + bond_k * bond
    flab = -2 * block(freq[0] ** 2 * np.diag(mass * chi) + p["bond_shear"] * bond_k * bond, im)
    total_energy = block(klab, im)
    qlab = block(np.diag(charge), np.zeros((2, 2)))
    vacuum = np.diag(np.r_[1 / (2 * freq), freq / 2])
    cxx, cyy, cxy = (np.zeros((4, 4)) for _ in range(3))
    for branch in p["branches"]:
        x, y = np.array(branch["mean_x"]), np.array(branch["mean_y"])
        weight = branch["weight"]
        cxx += weight * (vacuum + np.outer(x, x))
        cyy += weight * (vacuum + np.outer(y, y))
        cxy += weight * np.outer(x, y)
    initial_c = row_from_kernel(cxy)
    xx, yy, xy = (trans @ c @ trans.T for c in (cxx, cyy, cxy))
    current_mu = sum(charge[i] / (2 * mass[i]) * (xy[i, i + 2] - xy[i + 2, i])
                     for i in range(2))
    windows = [*delays, p["holdout_start"]]
    forces = {}
    energy = {}
    for sign in [1, -1]:
        x_step, y_step = (laboratory_flow(klab + s * 2 * kub / tau * np.diag(charge), im, tau)
                          for s in (sign, -sign))
        xx_end, yy_end = x_step @ xx @ x_step.T, y_step @ yy @ y_step.T
        xy_end = x_step @ xy @ y_step.T
        on = sign * kub / tau * np.sum(qlab * (xx - yy))
        off = -sign * kub / tau * np.sum(qlab * (xx_end - yy_end))
        gained = np.sum(total_energy * (xx_end - xx + yy_end - yy)) / 2
        energy[str(sign)] = {"switch_on": on, "switch_off": off, "gained": gained,
                             "ledger_error": on + off - gained}
        averages = []
        for t in windows:
            n = 48
            samples = []
            for j in range(n + 1):
                free = laboratory_flow(klab, im, t + j * width / n)
                samples.append(np.sum(flab * (free @ xy_end @ free.T)))
            averages.append((samples[0] + samples[-1] + 4 * sum(samples[1:-1:2]) +
                             2 * sum(samples[2:-1:2])) / (3 * n))
        forces[str(sign)] = np.array(averages)

    diff = forces["1"] - forces["-1"]
    inferred = np.linalg.solve(matrix, diff[:-1])
    stationary = np.zeros(6)
    stationary[1], stationary[4] = (p["stationary_test"]["angular_excitation_" + key]
                                     for key in ("com", "relative"))
    station_matrix = matrix[:, [1, 4]]
    two = list(max(itertools.combinations(range(6), 2),
                   key=lambda ij: abs(np.linalg.det(station_matrix[list(ij)]))))
    station_read = (matrix @ stationary)[two]
    station_est = np.linalg.solve(station_matrix[two], station_read)
    # Exactly instantaneous pulse as a separate algebraic normalization check.
    kick = np.eye(4)
    kick[2:, :2] = -2 * kub * qop
    kick_opp = 2 * np.eye(4) - kick
    instant = row_from_kernel(kick.T @ force @ kick_opp)
    error = p["meter_absolute_error_per_signed_difference"]
    return {
        "units": p["units"], "bond_stiffness": bond_k, "q_over_m_in_normal_coordinates": qop,
        "pair_order_zero_based": PAIRS, "finite_delays": delays, "width": width,
        "design_rows": matrix, "singular_values": np.linalg.svd(matrix, compute_uv=False),
        "mu_weights_on_meter": weights_mu, "holdout_weights_on_meter": weights_hold,
        "error_bound_mu": error * np.linalg.norm(weights_mu, 1),
        "error_bound_heldout_prediction": error * np.linalg.norm(weights_hold, 1),
        "prepared_cross_moments": initial_c, "reconstructed_cross_moments": inferred,
        "reference_mu": moment @ initial_c, "reconstructed_mu": weights_mu @ diff[:-1],
        "lab_current_moment": current_mu,
        "heldout_start": p["holdout_start"], "force_plus_including_holdout": forces["1"],
        "force_minus_including_holdout": forces["-1"], "difference_including_holdout": diff,
        "predicted_holdout": weights_hold @ diff[:-1], "holdout_design_row": hold_row,
        "instant_check_error": np.linalg.norm(instant - 16 * kub * moment),
        "instant_force_difference": 16 * kub * moment @ initial_c,
        "stationary_test_mu": moment @ stationary,
        "stationary_two_delays": delays[two], "stationary_two_differences": station_read,
        "stationary_inferred_angular_momenta": station_est,
        "stationary_predicted_holdout": hold_row[[1, 4]] @ station_est,
        "stationary_test_window_differences": np.r_[matrix @ stationary, hold_row @ stationary],
        "neutral_com_only_differences": np.r_[matrix[:, 1], hold_row[1]],
        "relative_only_differences": np.r_[matrix[:, 4], hold_row[4]], "electrode_ledger": energy,
        "max_lab_vs_mode_meter_error": np.max(abs(diff - np.r_[matrix @ initial_c, hold_row @ initial_c]))
    }


def clean(obj):
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, dict):
        return {key: clean(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(x) for x in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 10)
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    r = calculate(inputs)
    assert r["instant_check_error"] < 2e-14 and r["singular_values"][-1] > 1e-5
    assert r["max_lab_vs_mode_meter_error"] < 1e-8
    assert abs(r["reconstructed_mu"] - r["reference_mu"]) < 3e-9
    assert abs(r["reference_mu"] - r["lab_current_moment"]) < 1e-14
    assert max(abs(x["ledger_error"]) for x in r["electrode_ledger"].values()) < 3e-10
    path = HERE / "results.json"
    saved = clean(r)
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == saved
        print("3518 shear meter, pulse work and blind readout verified.")
    else:
        path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
