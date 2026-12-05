"""Transport the measured seam gap across two older field aliquots."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
RESULT = HERE / "results.json"


def expect(first, second):
    np.testing.assert_allclose(first, second, rtol=0, atol=3e-10)


def operator_at(a, position):
    result = np.eye(1)
    for i in range(4):
        result = np.kron(result, a if i == position else np.eye(2))
    return result


def evolution(h, t):
    energies, basis = np.linalg.eigh(h)
    return (basis * np.exp(-1j * energies * t)) @ basis.conj().T


def seam_check():
    old_gate = runpy.run_path(str(STAGE / "../archive_1818_1854/1823/check.py"))
    spin = runpy.run_path(str(old_gate["HERE"] / old_gate["INPUTS"]["previous_boundary_code"]))
    u = runpy.run_path(str(STAGE / "1856/independent_check.py"))["fusion_map"](
        spin["singlet_basis"](4), spin["singlet_basis"](6))
    _, py, _ = runpy.run_path(str(STAGE / "1857/check.py"))["metric_and_dark_line"]()
    px = np.eye(5) - py
    _, _, vh = np.linalg.svd(py @ u, full_matrices=True)
    a = vh.conj().T[:, 1:]
    expect(py @ u @ a, 0)
    expect(a.conj().T @ u.conj().T @ px @ u @ a, np.eye(3))
    expect(u.conj().T @ px @ u @ a, a)
    return np.linalg.svd(px @ u, compute_uv=False)


def wire():
    plus = np.array([[0, 0], [1, 0]])
    flips = [operator_at(plus, i) for i in range(4)]
    levels = [f @ f.T for f in flips]
    number = sum(levels)
    h = sum((math.sqrt(j * (4-j)) / 2) *
            (flips[j-1] @ flips[j].T + flips[j] @ flips[j-1].T)
            for j in range(1, 4))
    expect(number @ h, h @ number)
    return h, levels


def receiving_state(u, sender, relays):
    start = np.kron(np.kron(sender, relays), np.diag([1., 0.]))
    end = (u @ start @ u.conj().T).reshape(8, 2, 8, 2)
    return np.trace(end, axis1=0, axis2=2)


def run():
    real_receipt = json.loads((STAGE / "1859/results.json").read_text(encoding="utf-8"))["source"]
    dx = 2 * math.sqrt(1 + (1 + SPEC["stretch"]) ** -2)
    dy = 2 * math.sqrt(2)
    gap = dy - dx
    expect(gap, real_receipt["single_X_energy"])
    beta = math.log(2.5) / dy
    p = 1 / (1 + math.exp(beta * gap))
    old = json.loads((STAGE / "1858/independent_results.json").read_text(encoding="utf-8"))
    expect(p, old["p_x_thermal_excited"])
    field = json.loads((STAGE / "1858/results.json").read_text(encoding="utf-8"))
    yield_per_parent = field["heat_unit_from_actual_1857_conditioned_six"]["single_gap_heat_unit_given_actual_two_four_parents"]
    singular = seam_check()

    h, levels = wire()
    final = evolution(h, math.pi)
    # Every many-body basis state, including two mixed intermediate relays.
    unit = 1j  # (-i)^(4-1)
    for i in range(16):
        weight = i.bit_count()
        reflected = int(format(i, "04b")[::-1], 2)
        target = np.zeros(16, complex)
        target[reflected] = unit**weight * (-1)**(weight*(weight-1)//2)
        expect(final[:, i], target)
    q0 = np.diag([1., 0.])
    q1 = np.diag([0., 1.])
    qplus = np.ones((2, 2))/2
    correct = np.diag([1, unit.conjugate()])
    thermal = (1-p)*q0 + p*q1
    # Filter fixed independently drawn pairs, keeping the original local temperature.
    retained = np.diag(np.kron(thermal, thermal))*np.array([p/(1-p),0,0,1])
    expect(retained.sum(), p)
    expect(retained/p, [1-p,0,0,p])
    samples = [("independent", np.kron(thermal, thermal)),
               ("same_record", np.diag([1-p, 0., 0., p])),
               ("most_odd", np.diag([1-2*p, p, p, 0.]))]
    records = {}
    for name, pair in samples:
        cov_phase = float(np.trace(pair @ np.diag([1, -1, -1, 1])))
        out = correct @ receiving_state(final, qplus, pair) @ correct.conj().T
        expect(out, np.array([[1, cov_phase], [cov_phase, 1]]) / 2)
        values = []
        for angle in (0., math.pi/3, math.pi/2, 2*math.pi/3, math.pi):
            u = evolution(h, angle)
            signal = (receiving_state(u, q1, pair) - receiving_state(u, q0, pair))[1,1].real
            expect(signal, math.sin(angle/2)**6)
            values.append(float(signal))
        records[name] = {"phase": cov_phase, "corrected_plus_chance": float(out.real.sum()/2),
                         "phase_optimized_half_diamond_error": (1-abs(cov_phase))/2,
                         "receiver_number_differences": values}

    # Joint formula after coherent parity correction, for all 8 input kets.
    raw = final[:, ::2]
    parity_gate = np.diag([(-1)**(((i>>2 & 1) ^ (i>>1 & 1)) * (i & 1))
                           for i in range(16)])
    joint = operator_at(correct,3) @ parity_gate @ raw
    for j in range(4):
        expect(joint[:, j+4].reshape(8,2)[:,1], joint[:,j].reshape(8,2)[:,0])

    g = SPEC["coupling_over_gap"] * gap
    time = math.pi / g
    radian_error = SPEC["endpoint_clock_error_in_radians"]
    late = math.pi + radian_error
    reset_error = -math.expm1(-4*SPEC["loss_rate_per_site_over_g"]*late)
    dynamical_and_loss = late * SPEC["field_hamiltonian_error_over_g"] + reset_error
    lower = math.cos(radian_error/2)**6 - 2*(dynamical_and_loss+SPEC["prior_readout_error"])
    sigma = SPEC["source_width_rms"]
    thresholds = {"KG":1., "neutral_Dirac_pair":6., "periodic_gapless_wave":1/(1+SPEC["stretch"])}
    tails = {name: sigma**2/(sigma**2+(m-gap)**2) for name,m in thresholds.items()}
    return {"native_energies": [dx,dy], "delivered_line": gap, "relay_excited_probability": p,
            "equal_pair_keep_rate": p, "equal_pair_00_acceptance": p/(1-p),
            "mean_four_four_pairs_per_independent_or_equal_pair": [2/yield_per_parent, 2/(yield_per_parent*p)],
            "seam_x_singular_values": singular.tolist(), "thermal_menus": records,
            "ready_work_bit_energy_per_four_four": real_receipt["P_paid_X_per_four_four"]*gap,
            "original_trial_mean": real_receipt["P_paid_X_per_original_parent_trial"]*gap,
            "chain_g": g, "first_mirror_time": time, "conditional_receiver_at_half_time": .125,
            "bare_line_single_particle_interaction_bandwidth": 3*g,
            "finite_window": {"timing_probability_floor": math.cos(radian_error/2)**6,
                              "per_preparation_dynamics_and_loss": dynamical_and_loss,
                              "number_difference_measured_floor": lower},
            "vacuum_candidate_thresholds": thresholds, "source_rms_implied_radiation_probability_caps": tails,
            "minimum_massless_period_from_on_shell":2*math.pi/gap}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(value, 11) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    data = rounded(run())
    if checking:
        if data != json.loads(RESULT.read_text(encoding="utf-8")):
            raise SystemExit("round 1861 main result changed")
    else:
        with RESULT.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(data, indent=2) + "\n")
    print("1861 main PASS", hashlib.sha256(RESULT.read_bytes()).hexdigest()[:12])

