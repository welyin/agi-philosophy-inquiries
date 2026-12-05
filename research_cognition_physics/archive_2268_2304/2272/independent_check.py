"""Replay the balanced birth tree, its spatial phase, and its local resonant heat delivery."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def source_children():
    folder = HERE.parents[2] / "猜想/知行闭环的分化与物质生成猜想/闭环分化验证"
    sys.path.insert(0, str(folder))
    try:
        matrix = runpy.run_path(str(folder / "quantum_recursive_ports.py"))["ENCODE"]
    finally:
        sys.path.pop(0)
    kets = {s: np.array([1, s * 1j]) / math.sqrt(2) for s in (-1, 1)}
    table = {}
    for s, ket in kets.items():
        output = matrix @ ket
        choices = [(a, b) for a, b in itertools.product(kets, repeat=2)
                   if np.allclose(output, np.kron(kets[a], kets[b]), atol=1e-14)]
        assert choices == [(s, -s)]
        table[s] = choices[0]
    return table


def birth_tree(table, root, levels):
    root_leaf, right = table[root]
    right_leaves = [right]
    spend = int(root == -1)
    for _ in range(levels):
        spend += sum(sign == -1 for sign in right_leaves)
        right_leaves = [child for s in right_leaves for child in table[s]]
    loads = [int(s == 1) for s in right_leaves]
    assert spend == sum(loads) + int(root_leaf == 1) - int(root == 1)
    recovered, balance = right_leaves, 0
    for _ in range(levels):
        parents = recovered[::2]
        assert [child for s in parents for child in table[s]] == recovered
        balance += sum(s == -1 for s in parents)
        recovered = parents
    assert (root_leaf, recovered[0]) == table[root]
    assert balance + int(root == -1) == spend
    return loads, spend


def local_swap(state, transitions):
    for before, after in transitions:
        if state == before:
            return after
        if state == after:
            return before
    return state


def contacts():
    # State order: rail A, rail B, degenerate memory, thermal receiver, paying coin.
    heat, reload = [], []
    for rail in (0, 1):
        ab = (1 - rail, rail)
        for coin in (0, 1):
            heat.append((ab + (0, 0, coin), (0, 0, rail, 1, coin)))
        for bath in (0, 1):
            reload.append(((0, 0, rail, bath, 1), ab + (0, bath, 0)))
    basis = list(itertools.product((0, 1), repeat=5))
    def energy(bits):
        return sum(bits) - bits[2]
    for step in (heat, reload):
        assert len({part for trans in step for part in trans}) == 2 * len(step)
        outputs = [local_swap(state, step) for state in basis]
        assert set(outputs) == set(basis)
        for initial, final in zip(basis, outputs):
            assert energy(initial) == energy(final)
    return heat, reload


def heat_and_partner(words, reversed_routing, copy_rail, theta, transfer=1.0):
    heat, reload = contacts()
    address_words = [list(reversed(w)) if reversed_routing else w for w in words]
    basis = list(itertools.product((0, 1), repeat=5))
    pulse = np.eye(len(basis), dtype=complex)
    for sa, sb in heat:
        a, b = basis.index(sa), basis.index(sb)
        pulse[a, a] = pulse[b, b] = math.sqrt(1-transfer)
        pulse[a, b] = pulse[b, a] = -1j*math.sqrt(transfer)
    assert np.allclose(pulse.conj().T @ pulse, np.eye(len(basis)))
    outputs = {"net_plus_one_and_plus_quadrature": 0.0, "net_zero_and_plus_quadrature": 0.0}
    for bath, prior in ((0, .75), (1, .25)):
        amplitudes = []
        for word in address_words:
            rails = tuple(word[:2])
            assert sum(rails) == 1
            state = rails + (0, bath, 1)
            phase = cmath.exp(-1j*sum(n*q for n, q in zip(word, theta)))
            by_env = {}
            for after_heat, amp in zip(basis, pulse[:, basis.index(state)]):
                if amp == 0:
                    continue
                record = after_heat[2] if copy_rail else 0
                final = local_swap(after_heat, reload)
                gain = final[3] - bath
                assert gain in (0, 1) and final[:2] == rails and final[2] == 0
                assert final[4] == 1-gain
                by_env[(gain, final[3:], record)] = amp * phase
            amplitudes.append(by_env)
        # Projection onto (|+,0> + i|-,1>)/sqrt(2), tracing the inaccessible record.
        for env in set(amplitudes[0]) | set(amplitudes[1]):
            ap, am = (branch.get(env, 0) for branch in amplitudes)
            key = "net_plus_one_and_plus_quadrature" if env[0] else "net_zero_and_plus_quadrature"
            outputs[key] += prior*abs(ap - 1j*am)**2/4
    return outputs


def results():
    table = source_children()
    moment_tests = []
    for h in range(1, 7):
        w_plus, spent_plus = birth_tree(table, 1, h)
        w_minus, spent_minus = birth_tree(table, -1, h)
        contrast = [a - b for a, b in zip(w_plus, w_minus)]
        moments = [sum(c * j**k for j, c in enumerate(contrast)) for k in range(h + 1)]
        assert spent_plus == spent_minus == 2**(h - 1)
        assert moments[:h] == [0] * h
        assert moments[h] == (-1)**(h + 1) * math.factorial(h) * 2**(h*(h-1)//2)
        moment_tests.append({"levels_on_right": h, "leaves_total": len(contrast)+1,
                             "each_spend": spent_plus, "first_nonzero_spatial_moment": moments[h]})
    plus, _ = birth_tree(table, 1, 3)
    minus, _ = birth_tree(table, -1, 3)
    theta = [math.pi / 144 * (j - 3.5)**3 for j in range(8)]
    field_phase = sum((p - m) * t for p, m, t in zip(plus, minus, theta))
    assert abs(field_phase - math.pi/3) < 1e-13
    joint = {label: heat_and_partner((plus, minus), mirror, copy, theta)
             for label, mirror, copy in (("original", False, False), ("mirror", True, False),
                                         ("copied", False, True))}
    assert abs(joint["original"]["net_plus_one_and_plus_quadrature"] - .375*(1+math.sqrt(3)/2)) < 1e-13
    assert abs(joint["mirror"]["net_plus_one_and_plus_quadrature"] - .375*(1-math.sqrt(3)/2)) < 1e-13
    assert abs(joint["copied"]["net_plus_one_and_plus_quadrature"] - .375) < 1e-13
    # An independent thermal bit decides whether to copy the rail before either exchange.
    # In copied runs the verifier sees a diagonal reduced parent at either thermal outcome.
    bath_weights = {"net_plus_one_and_plus_quadrature": .75, "net_zero_and_plus_quadrature": .25}
    independent_copy = {key: .25*joint["original"][key] + .75*probability/2
                        for key, probability in bath_weights.items()}
    joint["independent_copy"] = independent_copy
    correlated_visibility = (2*sum(joint["copied"].values()) - 1)/math.sin(field_phase)
    independent_visibility = (2*sum(independent_copy.values()) - 1)/math.sin(field_phase)
    assert abs(sum(joint["copied"].values()) - sum(independent_copy.values())) < 1e-13
    assert abs(independent_copy["net_plus_one_and_plus_quadrature"]
               - .375*(1+.25*math.sin(field_phase))) < 1e-13
    passive = {label: heat_and_partner((plus,minus), mirror, False, theta, .25)
               for label, mirror in (("original",False), ("mirror",True))}
    assert abs(passive["original"]["net_plus_one_and_plus_quadrature"]
               - joint["original"]["net_plus_one_and_plus_quadrature"]/4) < 1e-13
    # A static imperfection of the closed paths is calibrated in the no-profile X shot.
    visibility = .8 * cmath.exp(.31j)
    signed_response = ((visibility * cmath.exp(1j*field_phase)).imag
                       - (visibility * cmath.exp(-1j*field_phase)).imag) / 2
    assert abs(signed_response / visibility.real - math.sin(field_phase)) < 1e-13
    min_signed = math.sin(math.pi/3 - 8*.01)
    return {
        "integer_moment_checks": moment_tests,
        "right_occupation_plus_minus": [plus, minus],
        "first_pair_thermal_receiver_gain_prob": [0.25, 0.75],
        "thermal_gains_order": [0, 1],
        "source_closed_after_eight_splits_and_reverse": True,
        "joint_all_ready": joint,
        "passive_receiver_at_quarter_transfer": {
            "initial_high": .25, "final_high": .25+.75*.25, "net_one_probability": .75*.25,
            "all_ready_joint": passive
        },
        "unconditional_visibility_correlated_and_independent_copy": [correlated_visibility, independent_visibility],
        "cubic_phase_rad": field_phase,
        "normalized_signed_ramsey_original_mirror": [signed_response/visibility.real, -signed_response/visibility.real],
        "ideal_visibility_independent_phase_errors_abs_le_0p01_per_site": {
            "joint_plus_one_original_lower": .375 * (1 + min_signed),
            "joint_plus_one_mirror_upper": .375 * (1 - min_signed)
        }
    }


def stable(obj):
    if isinstance(obj, dict):
        return {k: stable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [stable(v) for v in obj]
    return round(obj, 10) if isinstance(obj, float) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    flags = parser.parse_args()
    data = (json.dumps(stable(results()), indent=2, allow_nan=False) + "\n").encode()
    target = HERE / "independent_results.json"
    if flags.check:
        if target.read_bytes() != data:
            raise SystemExit("2272 independent result mismatch")
    else:
        target.write_bytes(data)
    print("2272 independent", hashlib.sha256(data).hexdigest()[:12])
