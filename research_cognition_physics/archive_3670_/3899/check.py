"""Two-temperature work calibration on a synthetic reciprocal mechanical plant."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def adj(matrix):
    return matrix.conj().T


def relative(value, reference):
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def solve_case(cfg):
    fixture = json.loads((HERE / cfg["carried_fixture"]).read_text(encoding="utf-8"))
    k_b = cfg["k_B_J_K"]
    mass = cfg["mass_kg"] * np.eye(3)
    stiffness = mass @ np.diag((2 * np.pi * np.array(fixture["f0_Hz"])) ** 2)
    drag = mass @ np.diag(2 * np.pi * np.array(fixture["gamma_over_2pi_Hz"]))
    optical = (np.diag(cfg["optical_scales_per_m"])
               @ fixture["measured_cross_imaging_rows_readout_cols_excited_mode"])
    force = cfg["elementary_charge_C"] * np.array(cfg["field_per_V_per_m"])
    temp1, temp2 = cfg["temperatures_K"]
    floor = np.diag(cfg["readout_floor_PSD"])
    w1, w2 = 2 * np.pi * np.array(cfg["calibration_H_Hz"])
    wh = 2 * np.pi * cfg["holdout_Hz"]
    assert cfg["calibration_thermal_Hz"] == cfg["calibration_H_Hz"][0]

    def plant(w, readout, actuator, force_noise_factor=1):
        compliance = np.linalg.inv(stiffness - w**2 * mass - 1j * w * drag)
        response = readout @ compliance
        slope = force_noise_factor * response @ drag @ adj(response)
        return response @ actuator, [floor + 2 * k_b * t * slope for t in (temp1, temp2)]

    h1, (s1, s2) = plant(w1, optical, force)
    h2, _ = plant(w2, optical, force)
    # Only h1, h2, the two spectra, temperatures and w enter the estimator.
    q1, q2 = np.linalg.inv(h1), np.linalg.inv(h2)
    thermal_slope = (s2 - s1) / (2 * k_b * (temp2 - temp1))
    noise = q1 @ thermal_slope @ adj(q1)
    damping = -q1.imag / w1
    basis = np.linalg.solve(damping, noise)
    pairing = np.linalg.inv(basis)
    inv_mass_term = (q1.real - q2.real) / (w2**2 - w1**2)
    qh = q1.real + (w1**2 - wh**2) * inv_mass_term - 1j * wh * damping
    hh = np.linalg.inv(qh)
    ch = hh @ noise @ adj(hh)
    voltage = np.array(cfg["drive_real_V"]) + 1j * np.array(cfg["drive_imag_V"])
    work = float(np.pi * np.vdot(voltage, pairing @ hh @ voltage).imag)

    # Independent truth channels for this synthetic, pre-registered holdout.
    real_hh, (sh1, sh2) = plant(wh, optical, force)
    true_x = np.linalg.solve(stiffness - wh**2 * mass - 1j * wh * drag, force @ voltage)
    dissipated = float(np.pi * wh * np.vdot(true_x, drag @ true_x).real)
    true_pairing = force.T @ np.linalg.inv(optical)
    error = cfg["relative_matrix_error"]
    norm = lambda matrix: float(np.linalg.norm(matrix, 2))
    rho = error * np.linalg.cond(damping)
    bound_b = (error * norm(noise) / (norm(basis) * norm(damping)) + error)
    bound_b *= np.linalg.cond(damping) / (1 - rho)
    eta = np.linalg.cond(basis) * bound_b
    assert rho < 1 and eta < 1
    inverse_bound = eta / (1 - eta)
    known_y_work_bound = np.pi * np.linalg.norm(voltage) * norm(pairing) * inverse_bound * np.linalg.norm(real_hh @ voltage)
    candidate = cfg["noise_scale_countermodel"]
    hidden_h, hidden_s = plant(wh, optical / candidate, force * candidate, candidate**2)
    hidden_x = candidate * true_x
    hidden_work = np.pi * wh * np.vdot(hidden_x, drag @ hidden_x).real
    assert max(relative(hh, real_hh), relative(pairing, true_pairing),
               relative(ch, (sh2 - sh1) / (2 * k_b * (temp2 - temp1))),
               abs(work / dissipated - 1), relative(hidden_h, real_hh),
               relative(hidden_s[0], sh1), relative(hidden_s[1], sh2)) < 1e-11
    assert abs(hidden_work / dissipated - candidate**2) < 1e-12
    def digits(number):
        return float(f"{number:.10g}")

    return {
        "status": "pass_synthetic_holdout_only",
        "calibration_Hz": cfg["calibration_H_Hz"],
        "holdout_Hz": cfg["holdout_Hz"],
        "predicted_work_J_per_cycle": digits(work),
        "independent_drag_loss_J_per_cycle": digits(dissipated),
        "rms_displacements_m": [digits(abs(z) / np.sqrt(2)) for z in true_x],
        "thermal_slope_diag_pred_readout2_s_per_J": [digits(v.real) for v in np.diag(ch)],
        "complex_motion_prediction_real": [digits(v.real) for v in hh @ voltage],
        "complex_motion_prediction_imag": [digits(v.imag) for v in hh @ voltage],
        "max_relative_replay_error_bound": 1e-11,
        "condition_L": digits(np.linalg.cond(damping)),
        "condition_B": digits(np.linalg.cond(basis)),
        "relative_error_bound_B": digits(bound_b),
        "relative_error_bound_pairing": digits(inverse_bound),
        "work_absolute_error_bound_fixed_observed_y_J": digits(known_y_work_bound),
        "countermodel_actual_work_J": digits(hidden_work),
        "countermodel_identical_transfer_and_spectra_work_ratio": digits(hidden_work / dissipated),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    result = solve_case(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    path = HERE / "results.json"
    if opts.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
        print("3899 model and held-out invariants pass")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
