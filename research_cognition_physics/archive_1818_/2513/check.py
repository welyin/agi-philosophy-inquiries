"""Finite energy-conserving contact and an energy-weighted displacement observable."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
args = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
prior = json.loads((HERE.parent / "2506/results.json").read_text(encoding="utf8"))
SIGNS = tuple(product((-1, 1), repeat=2))
L, D = args["receiver_arm"], args["battery_arm"]
gamma = args["receiver_gap"]
initial_s = F(args["initial_source_excited"])
initial_r = F(args["initial_receiver_excited"])
levels = args["battery_levels"]
n0 = args["initial_battery"]
p_forward, p_reverse = initial_s * (1-initial_r), (1-initial_s)*initial_r


def check_contact(gap, steps):
    states = list(product((0, 1), (0, 1), levels))
    energies = np.array([gap*s + gamma*r + n for s, r, n in states])
    interaction = np.zeros((len(states), len(states)))
    g = 1 / (2*np.sqrt(3))
    for n in levels:
        target = (0, 1, n + gap - gamma)
        if target not in states:
            continue
        left, right = states.index((1, 0, n)), states.index(target)
        shift = (gamma - gap)/2
        interaction[left, left] = shift
        interaction[right, right] = -shift
        interaction[left, right] = interaction[right, left] = g
    assert np.allclose(interaction * (energies[:, None] - energies[None, :]), 0)
    vals, vecs = np.linalg.eigh(interaction)
    unitary = (vecs * np.exp(-1j * steps * np.pi/(4*g)*vals)) @ vecs.T
    pop_forward = abs(unitary[states.index((0, 1, n0 + gap-gamma)), states.index((1, 0, n0))])**2
    pop_back = abs(unitary[states.index((1, 0, n0 + gamma-gap)), states.index((0, 1, n0))])**2
    exact = {(4, 1): F(1, 2), (4, 2): F(1), (3, 1): F(1, 4), (3, 2): F(0)}[gap, steps]
    assert np.allclose([pop_forward, pop_back], float(exact), atol=1e-12)
    return exact


def histories(model, steps, measure_half=False):
    near = F(args["near_fraction_cross"]) if model == "cross" else F(1)
    rows = []
    for gap, weight in zip(args["source_gaps"], (near, 1-near)):
        trans = check_contact(gap, steps)
        if measure_half:
            assert steps == 2
            half = check_contact(gap, 1)
            trans = 2*half*(1-half)
        pf, pr = trans*p_forward, trans*p_reverse
        for direction, prob in ((1, pf), (-1, pr), (0, 1-pf-pr)):
            if not weight*prob:
                continue
            heat, work = gamma*direction, (gap-gamma)*direction
            assert heat+work-gap*direction == 0
            # An unmeasured fixture dipole in units Delta*a, identical at all four settings.
            # It may depend strongly on both the direction and the incoming sector.
            fixture = F(gap - 2, 3) + F(2, 5)*direction
            rows.append((weight*prob, heat, work, fixture))
    assert sum(p for p, *_ in rows) == 1
    return rows


def reduce_rows(rows):
    energy = args["rest_energy_units"]
    def avg(f):
        return sum(p * f(q,b,h) for p,q,b,h in rows)
    heat, battery = avg(lambda q,b,h:q), avg(lambda q,b,h:b)
    qb = avg(lambda q,b,h:q*b)
    by_setting = {}
    maximum = F(0)
    for s,t in SIGNS:
        # End-event marker solved from the conserved center of energy, then read independently.
        entries = []
        for p,q,b,h in rows:
            end_moment = h + s*L*q + t*D*b
            marker = -end_moment / energy
            assert energy*marker + end_moment == 0
            observable = -energy*marker
            maximum = max(maximum, abs(observable))
            entries.append((p, observable))
        by_setting[s,t] = tuple(sum(p*z**k for p,z in entries) for k in (1,2))
    recovered_q = sum(s*by_setting[s,t][0] for s,t in SIGNS)/(4*L)
    recovered_b = sum(t*by_setting[s,t][0] for s,t in SIGNS)/(4*D)
    crossed_square = sum(s*t*by_setting[s,t][1] for s,t in SIGNS)/4
    assert (recovered_q, recovered_b, crossed_square/(2*L*D)) == (heat,battery,qb)
    eta = F(args["marker_residual_bound"])
    return {"receiver_energy":str(heat),"battery_energy":str(battery),"joint_moment":str(qb),
            "independent_marginal_product":str(heat*battery),
            "signed_second_moment_contrast":str(crossed_square),
            "marker_moments":{f"{s},{t}":[str(v) for v in moment] for (s,t),moment in by_setting.items()},
            "max_abs_signal":str(maximum), "joint_moment_error_bound":str((2*maximum*eta+eta*eta)/(2*L*D))}


def main():
    cases = {}
    for model in ("additive", "cross"):
        cases[model] = {}
        for steps, window in ((1, "half"), (2, "full")):
            result = reduce_rows(histories(model,steps))
            old = prior["finite_receiver_calorimeter"][model][window]
            assert abs(float(F(result["receiver_energy"]))-old["bath_energy"]) < 1e-11
            assert abs(float(F(result["battery_energy"]))+old["mean_switch_work"]) < 1e-11
            cases[model][window] = result
    half = cases["cross"]["half"]
    assert F(half["joint_moment"]) == -F(1,6)
    assert F(half["independent_marginal_product"]) == -F(1,900)
    measured = reduce_rows(histories("cross", 2, measure_half=True))
    receipt = json.loads((HERE.parent/"2506/independent_results.json").read_text(encoding="utf8"))
    assert abs(float(F(measured["receiver_energy"])) -
               receipt["measured_half_window"]["mean_heat_to_thermal_cell_in_Delta"]) < 1e-11
    assert F(measured["joint_moment"]) == -F(1,4)
    cases["cross"]["full_with_midpoint_record"] = measured
    # A real internal energy move between the two supports can mimic a heat change.
    old_q, delta_q = F(2,15), F(1,20)
    for s, t in SIGNS:
        assert s*L*(old_q + delta_q)-s*L*delta_q == s*L*old_q
    si = args["si_example"]
    meter = (si["receiver_arm_m"] * si["one_gap_unit_eV"] * 1.602176634e-19
             / (si["box_mass_kg"]*299792458**2))
    out = {"cases":cases, "si_one_sided_receiver_displacement_m_cross_half":float(f"{meter*2/15:.10g}"),
           "counterexample_heat_increment":str(delta_q), "reference_round":2506}
    payload = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    flags = argparse.ArgumentParser()
    flags.add_argument("--check",action="store_true")
    if flags.parse_args().check:
        assert json.loads((HERE/"results.json").read_text(encoding="utf8")) == out
        print("2513 "+hashlib.sha256(payload.encode()).hexdigest()[:12])
    else:
        (HERE/"results.json").write_text(payload,encoding="utf8")


if __name__ == "__main__":
    main()
