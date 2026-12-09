"""Vacuum Maxwell dilations, real cylindrical-mode holdouts and a coupled LC readout."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
LIGHT_M_S = 299792458.


def bessel_j(n, x):
    term = (0.5 * x)**n / math.factorial(n)
    val = term
    for i in range(1, 55):
        term *= -(0.5 * x)**2 / (i * (i + n))
        val += term
    return val


def root(family, n):
    def bessel(x):
        if family == "TM":
            return bessel_j(n, x)
        if n == 0:
            return -bessel_j(1, x)
        return (bessel_j(n - 1, x) - bessel_j(n + 1, x)) / 2
    lo = 0.01
    for end in np.arange(.11, 10., .1):
        if bessel(lo) * bessel(end) <= 0:
            break
        lo = end
    else:
        raise ValueError("No cylindrical mode in search interval")
    hi = end
    for _ in range(60):
        mid = (lo + hi) / 2
        if bessel(lo) * bessel(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (hi + lo) / 2


def microwave(p):
    alpha = root("TM", 0)
    radial = p["TM010_MHz"] / alpha
    axial = math.sqrt(p["TM011_MHz"]**2 - p["TM010_MHz"]**2)
    holdouts = {}
    for name, family, order, axial_count, readings in p["withheld_modes"]:
        mode_root = root(family, order)
        frequency = math.hypot(mode_root * radial, axial_count * axial)
        holdouts[name] = {"calculated_MHz": frequency, "measured_MHz": readings,
                          "model_minus_measured_MHz": [frequency - f for f in readings]}
    return {"radial_frequency_scale_MHz": radial, "axial_frequency_scale_MHz": axial,
            "free_space_inferred_radius_and_length_m": [LIGHT_M_S / (2 * math.pi * radial * 1e6),
                                                        LIGHT_M_S / (2 * axial * 1e6)],
            "holdouts": holdouts,
            "thermal_spectral_factors_if_similarity_only": [
                [temperature, 1 / ratio, width] for temperature, ratio, width
                in p["table4_kelvin_length_ratio_standard_deviation_ppm"]],
            "measured_TE111_doublet_separation_MHz": (
                max(holdouts["TE111"]["measured_MHz"]) - min(holdouts["TE111"]["measured_MHz"]))}


def circuit(d):
    ground1, ground2, bridge = d["capacitance_to_ground_and_between"]
    cmat = np.array([[ground1 + bridge, -bridge], [-bridge, ground2 + bridge]])
    loop1, loop2, mutual = d["loop_inductance_and_mutual"]
    lmat = np.array([[loop1, mutual], [mutual, loop2]])
    charges = np.array(d["conserved_charges"])
    fluxes = np.array(d["conserved_fluxes"])
    scale = d["scale"]
    n = d["levels_per_LC"]
    annihilator = np.diag(np.sqrt(np.arange(1, n)), 1)
    x = (annihilator + annihilator.T) / math.sqrt(2)
    mom = (annihilator - annihilator.T) / (1j * math.sqrt(2))
    phi = [np.kron(x, np.eye(n)), np.kron(np.eye(n), x)]
    q = [np.kron(mom, np.eye(n)), np.kron(np.eye(n), mom)]

    def hamiltonian(cap, ind):
        ic, il = np.linalg.inv(cap), np.linalg.inv(ind)
        matrix = sum((ic[i, j] * q[i] @ q[j] + il[i, j] * phi[i] @ phi[j]) / 2
                     for i in range(2) for j in range(2))
        return matrix, [charges @ ic @ charges / 2, fluxes @ il @ fluxes / 2]

    def evolve(h, state, time):
        vals, vecs = np.linalg.eigh(h)
        return vecs @ (np.exp(-1j * vals * time)[:, None] * (vecs.T.conj() @ state))

    state = np.zeros((n**2, 2), complex)
    state[0, 0], state[n, 1], state[1, 0] = 1., 1j, -0.6j
    state /= np.linalg.norm(state)
    first, stored1 = hamiltonian(cmat, lmat)
    second, stored2 = hamiltonian(scale * cmat, scale * lmat)
    t = d["initial_elapsed_time"]
    finished = evolve(first, state, t)
    delayed = evolve(second, state, scale * t)
    unadjusted = evolve(second, state, t)
    assert np.max(abs(scale * second - first)) < 2e-14
    assert abs(np.vdot(finished, delayed)) > 1-1e-13
    return {"base_storage_electric_magnetic": stored1, "dilated_storage": stored2,
            "stored_energy_weight_per_log_dilation": 1,
            "signed_cross_terms_base_Q_and_flux": [
                np.linalg.inv(cmat)[0, 1] * charges[0] * charges[1],
                np.linalg.inv(lmat)[0, 1] * fluxes[0] * fluxes[1]],
            "commutator_norm_dimensionless_C_and_inductance": np.linalg.norm(cmat @ lmat - lmat @ cmat),
            "joint_partner_fidelity_scaled_time": abs(np.vdot(finished, delayed))**2,
            "joint_partner_fidelity_same_time": abs(np.vdot(finished, unadjusted))**2}


def tidy(obj):
    if isinstance(obj, dict):
        return {k: tidy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [tidy(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 9)
    return obj


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    new = tidy({"microwave": microwave(data), "LC_design": circuit(data["design"])})
    target = ROOT / "results.json"
    if args.check:
        if new != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3126 main output mismatch")
        print("3126 main check OK")
    else:
        target.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
