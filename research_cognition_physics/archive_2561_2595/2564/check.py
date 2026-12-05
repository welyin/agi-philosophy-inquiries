"""Enumerate all 729 physical words, then verify reachable supply and source-record tests."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def num(value):
    value = round(float(value), 12)
    return value if value else 0.0


def canonical(data):
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def edges(words, index, gate):
    first, second = gate["states"]
    sites = gate["sites"]
    pairs = []
    for i, word in enumerate(words):
        if "".join(word[k] for k in sites) == first:
            out = list(word)
            for k, digit in zip(sites, second):
                out[k] = digit
            pairs.append((i, index["".join(out)]))
    return pairs


def connected(initial, edge_lists):
    component = {initial}
    while True:
        previous = len(component)
        for pairs in edge_lists:
            for i, j in pairs:
                if i in component or j in component:
                    component.update((i, j))
        if len(component) == previous:
            return component


def pulse(vector, pairs, angle):
    result = vector.copy()
    c, s = math.cos(angle), -1j * math.sin(angle)
    for i, j in pairs:
        result[i], result[j] = c * vector[i] + s * vector[j], s * vector[i] + c * vector[j]
    return result


def source_readout(words, component, balanced):
    selected = sorted(balanced & component)
    size = len(selected)
    recipes = {}
    for title, marked in [("unmarked", ()), ("all_marked", (0, 1, 2)), ("last_station_marked", (2,))]:
        keys = [tuple(words[i][k] for k in marked) for i in selected]
        block = np.array([[int(a == b) / 27 for b in keys] for a in keys])
        uniform = np.ones(size) / math.sqrt(size)
        recipes[title] = {
            "optimal_probability": num(np.linalg.eigvalsh(block)[-1]),
            "original_coherent_setting_probability": num(uniform @ block @ uniform)
        }
    return {"component": sorted(words[i] for i in component),
            "balanced_words": sorted(words[i] for i in selected), "record_tests": recipes}


def calculate():
    spec = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    words = ["".join(w) for w in itertools.product("012", repeat=6)]
    index = {w: i for i, w in enumerate(words)}
    gates = spec["core_gates"] + spec["station_gates"]
    graph = {g["name"]: edges(words, index, g) for g in gates}
    coord = spec["coordinates"]
    charges = [(sum(int(d) for d in w), sum(a * int(d) for a, d in zip(coord, w))) for w in words]
    assert all(charges[i] == charges[j] for pairs in graph.values() for i, j in pairs)
    target = index[spec["target"]]
    core = connected(target, [graph[g["name"]] for g in spec["core_gates"]])
    extended = connected(target, graph.values())
    assert (len(core), len(extended)) == (5, 8)
    anchor = index["102201"]
    previous = set(core)
    added = []
    for i, j in graph["station0"]:
        if i not in extended or j not in extended:
            continue
        assert (i in core) ^ (j in core)
        old, new = (i, j) if i in core else (j, i)
        assert new not in previous and old != anchor
        added.append(words[new])
        previous.add(new)
        # A real pi phase on old and the untouched anchor reverses only this edge.
        sign = {old, anchor}
        reversed_edges = [(a, b) for a, b in graph["station0"] if a in extended and ((a in sign) ^ (b in sign))]
        assert reversed_edges == [(i, j)]
    assert previous == extended
    seed = index[spec["fixed_extreme_source"]]
    reverse = index[spec["reversed_extreme_source"]]
    assert seed not in core and seed in extended and reverse not in extended
    vector = np.zeros(len(words), dtype=complex)
    vector[seed] = 1
    path = [words[seed]]
    for label in spec["deterministic_sequence"]:
        vector = pulse(vector, graph[label], math.pi / 2)
        peak = int(np.argmax(np.abs(vector)))
        assert abs(vector[peak]) > 1 - 1e-12
        path.append(words[peak])
    assert abs(vector[target] - 1) < 1e-12
    for label in reversed(spec["deterministic_sequence"]):
        vector = pulse(vector, graph[label], -math.pi / 2)
    assert abs(vector[seed] - 1) < 1e-12
    balanced = {i for i, w in enumerate(words) if all(int(w[j]) + int(w[j + 3]) == 2 for j in range(3))}
    source_rows = [source_readout(words, group, balanced) for group in (core, extended)]
    assert [len(row["balanced_words"]) for row in source_rows] == [3, 6]
    paired_marginals = [[sum(words[i][j] == d for i in balanced) for d in "012"] for j in range(6)]
    assert all(counts == [9, 9, 9] for counts in paired_marginals)
    return {
        "shell_at_E6_D6": sum(q == (6, 6) for q in charges),
        "coincident_station_balanced_words": len(balanced),
        "per_site_marginal_counts_out_of_27": paired_marginals,
        "2516_only": source_rows[0], "2516_with_2517": source_rows[1],
        "additional_edges_isolated_from_station0": sorted(added),
        "full_transfer_path": path, "return_probability": num(abs(vector[seed]) ** 2),
        "coherent_balanced_source_arbitrary_energy_moment_shell_unitary_max": 1,
        "full_tagged_ancilla_free_global_max": num(1 / 27),
        "all_starts_middle_flag_probability_for_Bell_root_extreme_orientations": 0.5,
        "old_Bell_projection_given_middle_flag_in_that_protocol": 0.5,
        "worst_case_exact_all_middle_and_universal_old_parent_return_from_extreme_orientations": 0,
        "distributions_are_experimental_measurements": False
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = canonical(calculate())
    target = HERE / "results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != output:
            raise SystemExit("stored results differ")
    else:
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(output)
    print("PASS 2564 " + hashlib.sha256(output.encode("utf-8")).hexdigest()[:12])
