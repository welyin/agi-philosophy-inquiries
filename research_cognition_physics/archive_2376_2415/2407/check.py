"""Round 2407: charge-resolved Kraus maps on the actual four-state source."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)


def bell_weight(matrix):
    return abs(np.trace(matrix)) ** 2 / 4


def evaluate(k, h, phi, ring_angle):
    identity = np.eye(2)
    x = np.array([[0, 1], [1, 0]])
    z = np.diag([1, -1])
    u = math.cos(ring_angle) * identity + 1j * math.sin(ring_angle) * x
    embed = np.eye(4)[:, [2, 1]]
    proj = embed @ embed.T
    ring4 = embed @ u @ embed.T + np.eye(4) - proj
    eta = math.sin(phi) ** 2
    t = math.cos(phi)
    lam = math.sqrt(max(0, 1-k*k))
    factors = {r: np.diag(np.sqrt((1 + r*k*np.diag(z))/2)) for r in (-1, 1)}
    heat = np.eye(8, dtype=complex)
    for rail_e in (0, 1):
        indices = [2*rail_e + 1, 4 + 2*rail_e]
        heat[np.ix_(indices, indices)] = t*identity - 1j*math.sin(phi)*x
    charges = np.array([j.bit_count() for j in range(8)])
    close(heat @ np.diag(charges), np.diag(charges) @ heat)
    close(heat.conj().T @ heat, np.eye(8))
    probabilities = np.zeros(3)
    raw = polar = polar_with_supply = spoof_raw = 0.
    witness_heat = np.zeros(3)
    sum_effect = np.zeros((2, 2), dtype=complex)
    conditional = []
    dephase = [np.diag([1, 0]), np.diag([0, 1])]
    for r in (-1, 1):
        for s in (-1, 1):
            history = u @ factors[s] @ u @ factors[r]
            for ci, pc in enumerate((h, 1-h)):
                for cf in (0, 1):
                    current = cf - ci
                    load = math.sqrt(pc) * heat[cf::2, ci::2] @ embed
                    joint = load @ history
                    effect = joint.conj().T @ joint
                    sum_effect += effect
                    p = np.trace(effect).real/2
                    probabilities[1+current] += p
                    if current:
                        pre = dephase[0 if current > 0 else 1]
                        close(effect, pc*eta * history.conj().T @ pre @ history)
                        close(proj @ joint, 0)
                    else:
                        close(proj @ joint, joint)
                    singular = np.linalg.svd(joint, compute_uv=False)
                    best = np.sum(singular)**2/4
                    polar_with_supply += best
                    if current == 0:
                        polar += best
                    out = embed.T @ ring4 @ joint
                    b = bell_weight(out)
                    raw += b
                    witness_heat[1+current] += b
                    pieces = [load @ d @ history for d in dephase]
                    close(sum(v.conj().T @ v for v in pieces), effect)
                    close([np.linalg.det(v.conj().T @ v) for v in pieces], 0.)
                    spoof_raw += sum(bell_weight(embed.T @ ring4 @ v) for v in pieces)
                    conditional.append([r,s,ci,cf, round(p,10),round(b,10)])
    close(sum_effect, identity)
    close(probabilities, [(1-h)*eta/2, 1-eta/2, h*eta/2])
    a, b = (1+lam)/2, (1-lam)/2
    bare_without_heat = a*a + b*b/4
    raw_exact = ((1+t)/2)**2 * bare_without_heat + ((1-t)/2)**2*a*b/2
    close(raw, raw_exact)
    close(witness_heat, [0, raw, 0])
    close(polar, (probabilities[1]+lam**2*abs(t))/2)
    close(polar_with_supply, (1+lam**2*abs(t))/2)
    assert spoof_raw <= probabilities[1]/2 + 2e-12
    return {
        "load_minus_zero_plus_probability": probabilities.tolist(),
        "mean_retained_load_gain_in_quanta": probabilities[2]-probabilities[0],
        "blind_Bell_no_heat_contact": bare_without_heat,
        "blind_Bell_all_starts": raw,
        "blind_Bell_conditional_on_return_to_code": raw/probabilities[1],
        "blind_Bell_weights_minus_zero_plus": witness_heat.tolist(),
        "optimal_Bell_keep_energy_in_load": polar,
        "optimal_Bell_with_extra_full_and_empty_slots": polar_with_supply,
        "separable_all_start_bound_at_same_code_return": probabilities[1]/2,
        "hidden_final_dephasing_blind_Bell_all_starts": spoof_raw,
        "advantage_above_separable_same_code_return": raw-probabilities[1]/2,
        "conditional_rows_r_s_initial_final_probability_blind_Bell_weight": conditional,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    d = read_json(HERE/"inputs.json")
    old = read_json(HERE/d["old_clocks"])
    old_result = read_json(HERE/d["old_correlations"])
    assert old["visibility_of_each_early_clock"] == d["clock_strength"]
    assert old["cold_load_empty_chance"] == d["independent_load_empty_probability"]
    assert old_result["pair_means_01_1Q_0Q"] == ["-9/50", "-3/10", "-21/100"]
    k, h = [float(Fraction(d[field])) for field in ("clock_strength", "independent_load_empty_probability")]
    angle, ring = [math.pi*float(Fraction(d[field])) for field in ("heat_contact_angle_over_pi", "ring_angle_over_pi")]
    result = evaluate(k, h, angle, ring)
    for curve_k in (0, .47, 1):
        for curve_h in (0, .31, 1):
            for curve_phi in (0, .37, math.pi/2):
                evaluate(curve_k, curve_h, curve_phi, ring)
    advantage = result["advantage_above_separable_same_code_return"]
    result["sufficient_iid_shots_two_separate_one_sided_errors_each_005_at_half_margin"] = math.ceil(
        2*math.log(1/d["confidence_tail_probability"])/advantage**2
    )
    for key, val in result.items():
        if isinstance(val, list) and not key.startswith("conditional_rows"):
            result[key] = [round(v, 10) for v in val]
        elif isinstance(val, (float, np.floating)):
            result[key] = round(val, 10)
    payload = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("results.json differs")
    else:
        with path.open("xb") as out:
            out.write(payload)
    print("2407 main", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()

