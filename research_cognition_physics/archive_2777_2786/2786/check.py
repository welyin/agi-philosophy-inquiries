"""Joint locality, angular record and two-body recoil in the registered receiver."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def interfere(angle, mode):
    # Two directions and two actual record bits, ordered as direction, M, E.
    splitter = np.array([[math.cos(angle), -1j*math.sin(angle)],
                         [-1j*math.sin(angle), math.cos(angle)]])
    states = np.zeros((2, 2, 2), complex)
    states[0, 0, 0] = 1
    states = np.einsum("ab,bij->aij", splitter, states)
    if mode != "no_record":
        states[1] = np.flip(states[1], axis=(0, 1))
    middle = np.sum(abs(states)**2, axis=(1, 2))
    if mode == "undo_all":
        states[1] = np.flip(states[1], axis=(0, 1))
    if mode == "undo_only_visible_copy":
        states[1] = np.flip(states[1], axis=0)
    states = np.einsum("ab,bij->aij", splitter, states)
    return middle, np.sum(abs(states)**2, axis=(1, 2))


def run():
    cfg = read(HERE / "inputs.json")
    previous = read(HERE.parent / "2781" / "inputs.json")
    c, d = previous["null_speed"], previous["receiver_rest_energy"]
    p0 = previous["incoming_momentum"]
    e0 = previous["body_mass"] * c**2 + previous["clock_omega"] * previous["incoming_action"]
    h0 = math.hypot(e0, c*p0)
    probabilities = {}
    for mode in cfg["release_modes"]:
        mid, final = interfere(cfg["partial_scatter_angle"], mode)
        np.testing.assert_allclose(mid, [0.5, 0.5], atol=1e-12)
        probabilities[mode] = float(final[1])
    np.testing.assert_allclose(list(probabilities.values()), [1, .5, 1, .5], atol=1e-12)
    observer = cfg["observer_velocity"]
    go = 1/math.sqrt(1-(observer/c)**2)
    rows = []
    for trial in previous["trials"]:
        h = h0 + trial["packet_energy"]
        p = p0 + trial["direction"] * trial["packet_energy"] / c
        total = np.array([h + d, c*p, 0.])  # components (energy, c px, c py)
        beta = total[1] / total[0]
        gamma = 1/math.sqrt(1-beta**2)
        e_star = gamma * (h - beta*c*p)
        q_star = gamma * (c*p - beta*h)
        d_star = gamma * d
        alternate = np.array([gamma*e_star, gamma*beta*e_star, q_star])
        target = np.array([gamma*d_star, gamma*beta*d_star, -q_star])
        np.testing.assert_allclose(alternate + target, total)
        assert abs(alternate[0]**2 - alternate[1:] @ alternate[1:] - (h*h-(c*p)**2)) < 1e-9
        assert abs(target[0]**2 - target[1:] @ target[1:] - d*d) < 1e-9
        difference = alternate - np.array([h, c*p, 0])
        boosted_delta_E = go * (difference[0] - observer*difference[1]/c)
        rows.append({"trial": trial["name"], "com_beta": beta,
                     "cargo_out_Y_E_cpx_cpy": alternate.tolist(),
                     "target_out_Y_E_cpx_cpy": target.tolist(),
                     "lab_delta_energy_by_mode": {m: q*difference[0] for m,q in probabilities.items()},
                     "moving_delta_energy_by_mode": {m: q*boosted_delta_E for m,q in probabilities.items()}})
    return {"Y_probabilities": probabilities, "trials": rows}


def compare(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            compare(actual[key], expected[key])
    elif isinstance(actual, list):
        assert len(actual) == len(expected)
        for x, y in zip(actual, expected):
            compare(x, y)
    elif isinstance(actual, str):
        assert actual == expected
    else:
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    result = run()
    file = HERE / "results.json"
    if parser.parse_args().write:
        file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    else:
        compare(result, read(file))
    print("2786: four record policies, three calibrated reactions, two invariant masses")
