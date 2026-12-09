"""Two dynamical partners and a number-conserving two-site boson, with hbar=1."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PARAM = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
I2 = np.eye(2)
P_B = np.diag([0., 1.])
P_DIFF = np.kron(P_B, I2) - np.kron(I2, P_B)
P_SUM = np.kron(P_B, I2) + np.kron(I2, P_B)
SIGMA_X = np.array([[0., 1.], [1., 0.]])


def local(n, delta, alternating):
    t = PARAM["mixing_t"] * ((-1)**n if alternating else 1)
    return np.array([[PARAM["g"] * n, -t], [-t, delta]])


def two_site(n_total, delta, alternating=False):
    blocks = n_total + 1
    h = np.zeros((4 * blocks, 4 * blocks))
    rotation = np.zeros_like(h)
    vacuum_spin = np.linalg.eigh(local(0, delta, alternating))[1][:, 0]
    vacuum_cols = np.kron(np.eye(blocks), np.kron(vacuum_spin, vacuum_spin)[:, None])
    for n_l in range(blocks):
        n_r = n_total - n_l
        block = slice(4 * n_l, 4 * n_l + 4)
        hl, hr = local(n_l, delta, alternating), local(n_r, delta, alternating)
        h[block, block] = np.kron(hl, I2) + np.kron(I2, hr)
        rotation[block, block] = np.kron(np.linalg.eigh(hl)[1], np.linalg.eigh(hr)[1])
        if n_r:
            nxt = slice(block.stop, block.stop + 4)
            hop = -PARAM["boson_hopping_J"] * math.sqrt((n_l + 1) * n_r)
            h[nxt, block] = hop * np.eye(4)
            h[block, nxt] = hop * np.eye(4)
    return h, rotation, vacuum_cols


def sector_data(n, delta, alternating=False):
    h, rotation, vacuum = two_site(n, delta, alternating)
    values, vectors = np.linalg.eigh(h)
    gs = vectors[:, 0]
    excitations = np.tile([0, 1, 1, 2], n + 1)
    dressed_gs = rotation.T @ gs
    weights = [float(dressed_gs[excitations == k] @ dressed_gs[excitations == k]) for k in range(3)]
    spaces = {"frozen_vacuum": vacuum, "all_partners_lower": rotation[:, excitations == 0],
              "at_most_one_partner_upper": rotation[:, excitations <= 1]}
    energy = {"full": values[0]}
    for name, v in spaces.items():
        energy[name] = np.linalg.eigvalsh(v.T @ h @ v)[0]
    assert energy["full"] <= energy["at_most_one_partner_upper"] + 1e-12
    assert energy["at_most_one_partner_upper"] <= energy["all_partners_lower"] + 1e-12
    assert abs(sum(weights) - 1) < 1e-12
    force = -gs @ np.kron(np.eye(n + 1), P_SUM) @ gs
    return {"ground_energy": energy, "minus_dE_dDelta": force,
            "full_ground_upper_partner_count_probabilities": weights}


def curvatures(rows):
    out = {}
    for name in rows[0]["ground_energy"]:
        en = [row["ground_energy"][name] for row in rows]
        out[name] = {"E2_plus_E0_minus_2E1": en[2] + en[0] - 2 * en[1],
                     "E3_plus_E1_minus_2E2": en[3] + en[1] - 2 * en[2]}
    return out


def odd_detuning_response(n, delta):
    h = two_site(n, delta)[0]
    e, v = np.linalg.eigh(h)
    ground = v[:, 0]
    gaps = e[1:] - e[0]
    d = np.kron(np.eye(n + 1), P_DIFF)
    b = np.diag(np.repeat(2 * np.arange(n + 1) - n, 4))
    x = np.kron(np.eye(n + 1), np.kron(SIGMA_X, I2) + np.kron(I2, SIGMA_X))
    d_g = v[:, 1:].T @ d @ ground
    b_g = v[:, 1:].T @ b @ ground
    w = d_g**2
    assert abs(np.sum(w) - ground @ d @ d @ ground) < 1e-12
    first = w @ gaps
    spin_moment = PARAM["mixing_t"] * (ground @ x @ ground) / 2
    assert abs(first - spin_moment) < 1e-12
    eps = PARAM["opposite_site_detuning_amplitude"]
    pulses = []
    for stop in PARAM["pulse_stop_times"]:
        kernel = -2 * (1 - np.cos(gaps * stop)) / gaps
        spec = np.array([kernel @ w, kernel @ (d_g * b_g)])
        vals = []
        for step in (eps, -eps):
            es, vs = np.linalg.eigh(h + step * d)
            psi = vs @ (np.exp(-1j * (es - es[0]) * stop) * (vs.T @ ground))
            vals.append(np.array([np.vdot(psi, op @ psi).real for op in (d, b)]))
            work = np.vdot(psi, h @ psi).real - e[0]
            assert work >= -1e-12 and abs(work + step * vals[-1][0]) < 1e-12
        derivative = (vals[0] - vals[1]) / (2 * eps)
        assert np.max(np.abs(derivative - spec) / (1 + np.abs(spec))) < 0.0005
        pulses.append({"stop_time": stop, "Kubo_partner_difference_per_detuning": spec[0],
                       "Kubo_boson_difference_per_detuning": spec[1],
                       "exact_plus_partner_difference": vals[0][0], "exact_plus_boson_difference": vals[0][1],
                       "exact_plus_switching_work": -eps * vals[0][0]})
    # The entire projector of a degenerate eigenvalue is measurable.
    poles = []
    for gap, strength, cross in zip(gaps, w, b_g * d_g):
        if not poles or gap - poles[-1]["gap"] > 1e-11:
            poles.append({"gap": gap, "D_transition_weight": 0., "B_D_cross_weight": 0.})
        poles[-1]["D_transition_weight"] += strength
        poles[-1]["B_D_cross_weight"] += cross
    poles = [pole for pole in poles if pole["D_transition_weight"] > 1e-13]
    return {"poles_bright_under_odd_detuning": poles, "D_equal_time_variance": sum(w),
            "D_first_spectral_moment": first, "direct_partner_flip_moment": spin_moment,
            "pulse_readouts": pulses}


def calculate():
    delta = PARAM["level_detuning"]
    ns = PARAM["total_boson_numbers"]
    assert ns == [0, 1, 2, 3]
    rows = [sector_data(n, delta) for n in ns]
    step = PARAM["uniform_detuning_difference_step"]
    for n, row in zip(ns, rows):
        shifted = [np.linalg.eigvalsh(two_site(n, delta + sign * step)[0])[0] for sign in (-1, 1)]
        assert abs((shifted[0] - shifted[1]) / (2 * step) - row["minus_dE_dDelta"]) < 2e-8
    alternative = [sector_data(n, delta, alternating=True) for n in ns]
    for n in ns:
        assert np.allclose(np.linalg.eigvalsh(local(n, delta, False)),
                           np.linalg.eigvalsh(local(n, delta, True)))
    curv = curvatures(rows)
    assert abs(curv["frozen_vacuum"]["E2_plus_E0_minus_2E1"]) < 2e-14
    assert abs(curvatures(alternative)["full"]["E2_plus_E0_minus_2E1"] -
               curv["full"]["E2_plus_E0_minus_2E1"]) > 0.01
    force = [row["minus_dE_dDelta"] for row in rows]
    return {"sector": {str(n): row for n, row in zip(ns, rows)}, "energy_curvatures": curv,
            "minus_d_pair_curvature_dDelta": force[2] + force[0] - 2 * force[1],
            "same_isolated_spectra_conditional_mixing_sign_example": {
                "full_ground_energies": [r["ground_energy"]["full"] for r in alternative],
                "full_curvatures": curvatures(alternative)["full"]},
            "odd_detuning": odd_detuning_response(PARAM["pulse_sector"], delta)}


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return 0.0 if abs(obj) < 1e-13 else float(f"{obj:.10g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(calculate())
    path = HERE / "independent_results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8")), "stored results differ"
        print("3306 independent checks passed")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
