"""Charge contrasts and a source-side work measurement on a three-mode fixture."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def significant(value):
    return float(f"{value:.9g}")


def real_columns(matrix):
    return np.column_stack((matrix.real, matrix.imag))


def relative(actual, reference):
    return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


def solve(cfg):
    base = read(cfg["base_config"])
    measured = read(cfg["mechanical_readouts"])
    mass = base["mass_kg"] * np.eye(3)
    poles = 2 * np.pi * np.array(measured["f0_Hz"])
    drag = mass @ np.diag(2 * np.pi * np.array(measured["gamma_over_2pi_Hz"]))
    optical = (np.diag(base["optical_scales_per_m"])
               @ measured["measured_cross_imaging_rows_readout_cols_excited_mode"])
    force = base["elementary_charge_C"] * np.array(base["field_per_V_per_m"])
    u = np.array(base["drive_real_V"]) + 1j * np.array(base["drive_imag_V"])
    q1, q2, q3 = cfg["charge_states_in_e"]
    factors = dict(zip((q1, q2, q3), np.array(cfg["pole_frequency_factors"])))
    a = cfg["hidden_fraction_receiving_bead"]

    def readouts(f, q, *, bead_fraction=1):
        sign_frequency = -2j * np.pi * f
        stiffness = mass @ np.diag((poles * factors[abs(q)]) ** 2)
        dyn = stiffness + sign_frequency * drag + sign_frequency**2 * mass
        x = np.linalg.solve(dyn, q * np.sqrt(bead_fraction) * force)
        h = optical @ x / np.sqrt(bead_fraction)
        j = sign_frequency * q * np.sqrt(bead_fraction) * force.T @ x
        return h, j, x

    f = cfg["calibration_Hz"]
    h1, j1, _ = readouts(f, q1)
    h2, j2, _ = readouts(f, q2)
    d = real_columns(q2 * h2 - q1 * h1)
    # Differential bridge output with the invariant feedthrough canceled upstream.
    rhs = real_columns((j2 - j1) / (-2j * np.pi * f))
    pairing = np.linalg.lstsq(d.T, rhs.T, rcond=None)[0].T
    assert np.linalg.matrix_rank(d) == 3
    assert relative(pairing, force.T @ np.linalg.inv(optical)) < 1e-12
    hneg, jneg, _ = readouts(f, -q1)
    assert np.all(q1 * h1 == -q1 * hneg) and np.all(j1 == jneg)

    fh = cfg["holdout_Hz"]
    deriv = -2j * np.pi * fh
    ha, ja, xa = readouts(fh, q1)
    hb, jb, xb = readouts(fh, q3)
    predicted_current = deriv * q3 * pairing @ hb @ u
    predicted_diff = deriv * pairing @ (q3 * hb - q1 * ha)
    assert relative(predicted_diff, jb - ja) < 1e-12
    work = lambda current: float(np.vdot(u, current).real / (2 * fh))
    w = work(predicted_current)
    delta_work = work(predicted_diff @ u)
    diss = np.pi * abs(deriv) * np.vdot(xb @ u, drag @ xb @ u).real
    assert abs(w / diss - 1) < 1e-12
    assert abs(delta_work - (work(jb @ u) - work(ja @ u))) < 1e-12 * w

    # Passive hidden electrical branch with the same response as the missing share.
    for freq in (f, fh):
        for q in (-q1, q1, q2, q3):
            h, j, _ = readouts(freq, q)
            hl, jl, _ = readouts(freq, q, bead_fraction=a)
            hidden = (1 - a) * j
            assert np.linalg.eigvalsh((hidden + hidden.conj().T) / 2).min() > 0
            assert relative(hl, h) < 1e-12 and relative(jl + hidden, j) < 1e-12
    # A calibrated independent readout of load work needs an error noticeably
    # below the half separation. Fixed u; other uncertainties add separately.
    norm_u_sq = np.vdot(u, u).real
    spacing = (1 - a) * w
    half_width = spacing / 2
    projected_limit_s = (2 * fh / norm_u_sq) * half_width
    dz_norm = np.linalg.norm(predicted_diff, 2)
    scale_error = cfg["assumed_error_delta_admittance_S"]
    g_load = 2 * fh * w / norm_u_sq
    phase_limit = projected_limit_s / (abs(deriv) * cfg["illustrative_parallel_capacitance_F"])
    norm_d = np.linalg.norm(d, 2)
    svd_d = np.linalg.svd(d, compute_uv=False)
    calibrated_g_error = scale_error / (2 * np.pi * f * svd_d[-1])
    replay = {
        "status": "synthetic_heldout_with_separate_real_instrument_review",
        "rank_real_stacked": int(np.linalg.matrix_rank(d)),
        "rank_matched_sign_flip": 0,
        "relative_minimum_singular_value_D": significant(svd_d[-1] / norm_d),
        "relative_matrix_calibration_error_bound_if_optics_exact": significant(calibrated_g_error / np.linalg.norm(pairing, 2)),
        "calibration_difference_half_complex_real_stack_note": "Error bound is for the real-stacked differential electrical matrix in siemens.",
        "source_current_peak_phasor_A": [significant(abs(i)) for i in predicted_current],
        "relative_source_model_replay_tolerance": 1e-12,
        "independent_dissipation_per_cycle_J": significant(diss),
        "predicted_load_work_per_cycle_J": significant(w),
        "predicted_electrical_contrast_work_per_cycle_J": significant(delta_work),
        "heldout_delta_admittance_spectral_norm_S": significant(dz_norm),
        "work_equivalent_inphase_conductance_S": significant(g_load),
        "alternate_bead_work_per_cycle_J": significant(a * w),
        "alternate_hidden_branch_work_per_cycle_J": significant(spacing),
        "half_separation_J": significant(half_width),
        "max_projected_conductance_halfwidth_S_for_two_work_readings": significant(projected_limit_s),
        "illustrative_phase_leakage_limit_rad_first_order": significant(phase_limit),
        "fraction_of_assumed_leak_conductance": significant(projected_limit_s / cfg["illustrative_leakage_S"]),
        "assumed_readout_halfwidth_over_required": significant(scale_error / projected_limit_s),
    }
    return replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    result = solve(read("inputs.json"))
    if opts.check:
        assert result == read("results.json")
        print("3901 charge contrasts, holdout and passive alternative OK")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
