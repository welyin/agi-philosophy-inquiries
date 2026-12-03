"""Four physical clamps, an addressed calorimeter and a singlet-multiplicity receiver."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import ceil, cos, exp, log, pi, sin, sqrt
from pathlib import Path
import argparse
import json
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def physical_observables(edges, ancestor):
    eye = np.eye(16)
    swaps = [np.swapaxes(eye.reshape(2, 2, 2, 2, 16), i, j).reshape(16, 16)
             for i, j in edges]
    j2 = sum(swaps)
    sector = (j2-2*eye) @ (j2-6*eye)/12
    legacy = runpy.run_path(str(HERE/ancestor))
    code, _ = legacy["material"]()
    np.testing.assert_allclose(code @ code.T, sector, atol=2e-14)
    ops = [code.T @ s @ code for s in swaps]
    _, vec = np.linalg.eigh(ops[0])
    up = vec[:, -1]
    moments = []
    bell = []
    for s in ops:
        moments.append([F(float(up @ s @ o @ s @ up)).limit_denominator(100)
                        for o in (ops[0], ops[1])])
        bell.append(F(float(np.trace(ops[0] @ s)/2)**2).limit_denominator(100))
    assert moments == [[1, -F(1, 2)], [-F(1, 2), -F(1, 2)], [-F(1, 2), 1],
                       [-F(1, 2), 1], [-F(1, 2), -F(1, 2)], [1, -F(1, 2)]]
    for i in range(3):
        np.testing.assert_allclose(ops[i], ops[5-i], atol=2e-14)
    return moments, bell


def thermal(cross, excited):
    coming = excited + (1-2*excited)*(F(1, 4) if cross else 0)
    rise, drop = (1-excited)*coming, excited*(1-coming)
    return rise, drop


def trials(patterns, edges, probs, excited, obs, bell,
           wiring="same", shut=None):
    heat = signed0 = signed1 = rise_sum = drop_sum = recovered = joint = F(0)
    for x in patterns:
        for e, (i, j) in enumerate(edges):
            base = probs[e]/len(patterns)
            if e == shut:
                recovered += base
                continue
            rise, drop = thermal(x[i] != x[j], excited)
            rise_sum += base*rise
            drop_sum += base*drop
            heat += base*(rise-drop)
            if wiring == "independent":
                routes = enumerate(probs)
            else:
                routes = [(e if wiring == "same" else 5-e, F(1))]
            for f, prob in routes:
                # Both sockets on the removed edge are open; analysis S12 has its own pulse.
                active_swap = f != shut
                b0, b1 = obs[f] if active_swap else (1, -F(1, 2))
                after = bell[f] if active_swap else 0
                signed0 += base*prob*(rise-drop)*b0
                signed1 += base*prob*(rise-drop)*b1
                joint += base*prob*(rise+drop)*after
                recovered += base*prob*(1-rise-drop+(rise+drop)*after)
    return {"heat": heat, "hS12": signed0, "hS13": signed1, "up": rise_sum, "down": drop_sum,
            "corrected_Bell": recovered, "nonzero_and_corrected_Bell": joint}


def recover(degrees, m12, m13):
    total = sum(degrees)/2
    a = (total+4*m12)/3
    c = (total+4*m13)/3
    b = total-a-c
    out = {}
    for i, j, k, ell, together in [(0, 1, 2, 3, a), (0, 2, 1, 3, b), (0, 3, 1, 2, c)]:
        skew = (degrees[i]+degrees[j]-degrees[k]-degrees[ell])/2
        out[i, j], out[k, ell] = (together+skew)/2, (together-skew)/2
    return [out[pair] for pair in sorted(out)]


def force_meter(angle, s, v):
    # Finite Gaussian pointer in momentum units J=1, direct numerical integral.
    z = np.diag([1., -1.])
    x = np.array([[0., 1.], [1., 0.]])
    eye = np.eye(2)
    axis = cos(angle)*z + sin(angle)*x
    force = sin(angle)*z - cos(angle)*x  # positive coordinate u_i-u_j
    rho = (eye-s*z)/2
    effects = [(eye+force)/2, (eye-force)/2]
    sigma = sqrt(-1/(2*log(v)))
    p = np.linspace(-12*sigma-1, 12*sigma+1, 3001)
    weights = [np.exp(-(p-center)**2/(4*sigma**2))/(2*pi*sigma**2)**.25
               for center in (1., -1.)]
    k = sum(a[:, None, None]*b for a, b in zip(weights, effects))
    state = k @ rho @ k
    signed = np.einsum("nij,ji->n", state, (eye+axis)/2-(1-s)*eye/2)
    density = np.trace(state, axis1=1, axis2=2)
    integrate = lambda a: float(a.sum()*(p[1]-p[0]))
    impulse, heat = integrate(p*density), integrate(signed)
    cross = integrate(p*signed)
    np.testing.assert_allclose([integrate(density), impulse, heat, cross, integrate(p*p*density)],
                               [1, -s*sin(angle), s*(1-v*cos(angle))/2, s*impulse/2, sigma*sigma+1],
                               atol=2e-11)
    return impulse, heat, cross


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    edges = [tuple(i-1 for i in pair) for pair in cfg["edges_lexicographic_one_based"]]
    counts = cfg["forward_simulator_route_counts"]
    probs = [F(n, sum(counts)) for n in counts]
    excited = F(*cfg["initial_thermal_excited"])
    theta = pi*float(F(*cfg["angle_at_one_step_over_pi"]))
    a = cfg["clamp_step_length_units"]
    np.testing.assert_allclose(sin(theta/2)**2, .25)
    obs, bell = physical_observables(edges, cfg["legacy_four_spin_module"])
    patterns = list(product((0, 1), repeat=4))
    def measure(patts, **kwargs):
        return trials(patts, edges, probs, excited, obs, bell, **kwargs)
    def pattern(ports):
        return [tuple(int(i in ports) for i in range(4))]
    degrees = [measure(pattern([i]))["heat"] for i in range(4)]
    calibration = measure(patterns)
    got = recover(degrees, calibration["hS12"], calibration["hS13"])
    scale = thermal(True, excited)[0]-thermal(True, excited)[1]
    assert got == [scale*p for p in probs]
    groups = [measure(pattern([0, i])) for i in (1, 2)]
    for i, row in zip((1, 2), groups):
        assert row["heat"] == sum(w for edge, w in zip(edges, got)
                                  if len({0, i}.intersection(edge)) == 1)
    independent = measure(pattern([0, 1]), wiring="independent")
    ind_balanced = measure(patterns, wiring="independent")
    assert ind_balanced == calibration
    assert measure(patterns, wiring="opposite") == calibration
    assert all(measure([p]) == measure([p], wiring="opposite") for p in patterns)
    shut = edges.index(tuple(i-1 for i in cfg["shutter_edge_one_based"]))
    closed = measure(patterns, shut=shut)
    wrong_closed = measure(patterns, shut=shut, wiring="opposite")
    difference = closed["corrected_Bell"]-wrong_closed["corrected_Bell"]
    assert difference == F(247, 1280)
    v, s = float(F(*cfg["force_probe_overlap"])), float(1-2*excited)
    mechanical = [force_meter(angle, s, v) for angle in (0., theta, -theta)]
    assert cfg["force_impulse_scale"] == 1 and cfg["gap_energy_unit"] == 1
    ratio = theta/a*cos(theta/2)/sin(theta/2)
    missing_force = ratio*float(got[shut])
    tol = cfg["calibration_absolute_tolerance"]
    error_risk = cfg["simultaneous_failure_budget"]
    ns = ceil(2*log(18/error_risk)/tol**2)
    as_text = lambda row: {k: str(value) for k, value in row.items()}
    return {"finite_edge_unit": str(scale), "single_port_signed_heat": list(map(str, degrees)),
            "calibration_on_all_16_equal_clamps": as_text(calibration),
            "six_edge_weights_from_the_six_readings": list(map(str, got)),
            "pair_12_then_pair_13": [as_text(q) for q in groups],
            "independent_reassignment_on_12": as_text(independent),
            "joint_signed_discrepancy_on_12": str(independent["hS12"]-groups[0]["hS12"]),
            "open_circuit_12_no_renormalization_cut_13": str(measure(pattern([0, 2]), shut=shut)["heat"]),
            "true_and_opposite_wiring_closed": [as_text(closed), as_text(wrong_closed)],
            "corrected_Bell_shutter_discrepancy": str(difference),
            "missing_force_on_1_in_units_of_gap_per_length_after_opening_12_for_cut_13":
                round(missing_force, 11),
            "pointer_rows_at_0_positive_negative_step_mean_p_heat_p_times_heat":
                [[round(n, 10) or 0.0 for n in row] for row in mechanical],
            "finite_calibration": {"n_independent_per_setting_for_9_bounded_means": ns,
                                   "max_error_edge": round(8*tol/3, 10),
                                   "max_pair_12_error_prediction": round(8*tol/3, 10),
                                   "max_pair_13_error_prediction": round(4*tol, 10)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checked = parser.parse_args().check
    data = (json.dumps(run(), indent=2)+"\n").encode()
    output = HERE/"results.json"
    if checked:
        if output.read_bytes() != data:
            raise SystemExit("2280 joint instrument output differs")
    else:
        output.write_bytes(data)
    print("2280", sha256(data).hexdigest()[:12])

