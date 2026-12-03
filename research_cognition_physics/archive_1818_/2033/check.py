"""Rebuild the common-state interval, three optical readouts and two reference extensions."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def require_psd(matrix):
    assert np.linalg.eigvalsh(matrix).min() >= -2.e-12


def sharp_state(C, overlap, projected, p, purity=None):
    """Two one-photon modes; first mode is the receiver waveform."""
    v = np.sqrt(np.maximum([projected, C-projected], 0))
    residual = np.diag([overlap-projected, 1-C-overlap+projected])
    if purity is not None:
        # For a trace-one Hermitian two-mode matrix its purity fixes |rho_01|.
        b = sqrt((purity-overlap**2-(1-overlap)**2)/2)
        residual[0, 1] = residual[1, 0] = b - v[0]*v[1]
    require_psd(residual)
    photon = np.outer(v, v) + residual
    block = np.zeros((3, 3))
    block[0, 0] = 1-p
    block[1:, 1:] = p*photon
    block[1:, 0] = block[0, 1:] = sqrt(p*(1-p))*v
    require_psd(block)
    reconstructed = [np.trace(block), np.vdot(v, v), photon[0, 0], v[0]**2]
    np.testing.assert_allclose(reconstructed, [1, C, overlap, projected], atol=2.e-12)
    if purity is not None:
        np.testing.assert_allclose(np.trace(photon @ photon), purity, atol=2.e-12)
    return block


def common_interval(C, overlap):
    return max(0., C+overlap-1), min(C, overlap)


def bounds(row, widths):
    def interval(name):
        central, error = row[name]
        return max(0, central-widths*error), min(1, central+widths*error)
    C0, C1 = interval("self")
    M0, M1 = interval("laser_hom")
    c0, c1 = interval("laser_single")
    lower = sqrt(common_interval(C0, M0)[0])
    upper = sqrt(common_interval(C1, M1)[1])
    gap = max(0., lower-c1, c0-upper)
    return {"prediction_laser_single_without_fitting_it": [lower, upper],
            "measured_laser_single_box": [c0, c1],
            "uncovered_amplitude": gap,
            "positive_part_of_C_plus_M_minus_1_minus_c_squared": max(0., C0+M0-1-c1*c1),
            "effective_scalar_transfer_outer_interval": [c0/upper,
                    min(1., c1/lower) if lower > 0 else 1.]}


def phase_extension(rho):
    """Joint sign keeps local moments of two pulses and their drive reference."""
    phase_flip = np.diag([1, -1, -1])
    fields = [rho, phase_flip @ rho @ phase_flip]
    annihilator = np.zeros((3, 3))
    annihilator[0, 1] = 1
    means = [np.trace(annihilator @ item) for item in fields]
    powers = [np.trace(annihilator.T @ annihilator @ item) for item in fields]
    assert means[0] > 0
    np.testing.assert_allclose(powers[0], powers[1])
    np.testing.assert_allclose(means[0], -means[1])
    aa = np.kron(annihilator.T, annihilator)
    locked_pair = np.kron(rho, rho)
    twirled_pair = sum(np.kron(s, s) for s in fields)/2
    np.testing.assert_allclose(np.trace(aa @ twirled_pair), np.trace(aa @ locked_pair))
    drive_signs = [1, -1]
    local = sum(m*d for m, d in zip(means, drive_signs))/2
    np.testing.assert_allclose(local, means[0])
    return {"local_drive_relative_amplitudes_locked_or_joint_random_sign": [means[0], local],
            "receiver_optimum_displacement_release_quanta_locked_or_no_sign": [means[0]**2, (sum(means)/2)**2]}


def calculate(data):
    p = data["test"]["pulse_p1_example"]
    energy = data["si"]["h_Js"]*data["si"]["c_m_s"]/(data["platform"]["wavelength_nm"]*1e-9)
    out = {"nominal_photon_energy_J": energy, "temperature": {}}
    for name, row in data["rows"].items():
        C, M, c, P = [row[key][0] for key in
                      ("self", "laser_hom", "laser_single", "single_photon_purity")]
        lower, upper = common_interval(C, M)
        for t in np.linspace(lower, upper, 9):
            sharp_state(C, M, t, p)
        alpha = sqrt(p*(1-p))*c
        work = alpha*alpha
        probe = sqrt(data["test"]["weak_displacement_probe_photons"])
        out["temperature"][name] = {
            "boxes": {str(k): bounds(row, k) for k in data["test"]["box_marginal_widths"]},
            "self_minus_max_norm_implied_by_held_laser": C-(1-M+c*c),
            "single_photon_purity_check_C_squared_minus_P": C**2-P,
            "theta_half_pi_same_reference_conditional": {
                "single_mode_displacement_quanta": work, "joules": work*energy,
                "balanced_constructive_arm_gain_quanta": p*sqrt(1-p)*c,
                "analyser_fit_total_coherent_quanta_if_transferred": p*(1-p)*C,
                "predicted_means_after_plus_minus_probes_in_receiver_mode":
                    [p*M+probe**2+2*probe*alpha, p*M+probe**2-2*probe*alpha],
                "plus_minus_photon_number_difference": 4*probe*alpha}}
    row = data["rows"]["20K"]
    state20 = sharp_state(row["self"][0], row["laser_hom"][0],
                          row["laser_single"][0]**2, p, row["single_photon_purity"][0])
    out["all_four_20K_central_state_vac_receiver_orthogonal"] = state20.tolist()
    out["20K_same_local_relations_and_two_remote_extensions"] = phase_extension(state20)
    return out


def portable(value):
    if isinstance(value, dict):
        return {k:portable(v) for k,v in value.items()}
    if isinstance(value, list):
        return [portable(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(format(value, ".11g"))
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = portable(calculate(json.loads((HERE/"inputs.json").read_bytes())))
    contents = (json.dumps(result, indent=2)+"\n").encode("utf-8")
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != contents:
            raise SystemExit("2033 results differ")
    else:
        path.write_bytes(contents)
    print("2033", hashlib.sha256(contents).hexdigest()[:12])
