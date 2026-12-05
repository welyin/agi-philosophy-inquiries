"""Fuse one measured face of each four-leg singlet; probe the six exterior legs."""
import argparse
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)


def fusion_map(four, six):
    singlet = np.array([[0., 1.], [-1., 0.]]) / math.sqrt(2)
    # Axes: outer triple of A, its seam, seam of B, outer triple of B.
    outer = np.einsum("aix,ij,jby->abxy", four.reshape(8, 2, 2), singlet,
                      four.reshape(2, 8, 2)).reshape(64, 4)
    mapped = six.conj().T @ outer
    close(six @ mapped, outer)
    close(mapped.conj().T @ mapped, np.eye(4) / 4)
    return 2 * mapped


def run():
    bath = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1823/check.py"))
    spin = runpy.run_path(str(bath["HERE"] / bath["INPUTS"]["previous_boundary_code"]))
    four, six = (spin["singlet_basis"](n) for n in (4, 6))
    merged = fusion_map(four, six)
    missing = np.eye(5) - merged @ merged.conj().T
    close(np.linalg.eigvalsh(missing), [0, 0, 0, 0, 1])
    ports = bath["embed_pairs"](spin)
    triangle = [ports[p] for p in itertools.combinations(range(3), 2)]
    close(np.eye(5) - (2/3)*sum(w @ w.conj().T for w in triangle), missing)
    gates = [bath["contact"](w, math.pi/2) for w in triangle]
    cases = {"maximally_mixed_parents": merged @ merged.conj().T/4, "thermal_given_six": np.eye(5)/5,
             "maximally_entangled_parents": None}
    bell = merged @ (np.array([1, 0, 0, 1])/math.sqrt(2))
    cases["maximally_entangled_parents"] = np.outer(bell, bell.conj())
    out = {}
    for name, state in cases.items():
        six_input = np.zeros((7,7), complex)
        six_input[2:,2:] = state
        received, material = bath["effective"](gates, 2/7, six_input)
        p_return = np.trace(received[:2, :2]).real
        weight = np.trace(missing @ state).real
        close(p_return, (5/14)*(1-weight))
        close(material[1, 1].real - 2/7, p_return)
        out[name] = {"probability_on_missing_shape": round(float(max(0, weight)), 9),
                     "heat_received_over_gap": round(float(p_return), 9)}
    survey = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1828/check.py"))
    points = np.array(survey["SPEC"]["survey_vertices"], float)
    initial, areas, exterior, _, _ = survey["reconstruction"](points)
    close(exterior, 2*(initial-areas))
    return {"probability_of_singlet_given_both_four": .25, "external_rank": 4,
            "relative_entropy_floor_nats": round(math.log(5/4), 10),
            "latch_area_readings": np.round(exterior, 8).tolist(),
            "states": out, "thermal_holdout_gap": round(1/14, 10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    target = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert result == json.loads(target.read_bytes())
        print("1856 independent PASS")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
