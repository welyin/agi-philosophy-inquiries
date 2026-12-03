"""Enumerate the measurable charge algebra of the finite ancestral apparatus."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import importlib.util
import json
from math import isqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
TAGS = ("A_parent", "A_daughter", "B_parent", "B_daughter")


def load_module(path):
    spec = importlib.util.spec_from_file_location("archived_visible_graph", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Components:
    def __init__(self, size):
        self.parent = list(range(size))

    def root(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def connect(self, left, right):
        left, right = self.root(left), self.root(right)
        if left != right:
            self.parent[left] = right


def independent_rows(keyed_rows):
    """Select an exact independent subset of the measured histogram bins."""
    pivots = {}
    selected = []
    for key, row in sorted(keyed_rows.items()):
        v = list(map(Fraction, row))
        for col, base in sorted(pivots.items()):
            if v[col]:
                factor = v[col]
                v = [x - factor*y for x, y in zip(v, base)]
        pivot = next((i for i, x in enumerate(v) if x), None)
        if pivot is not None:
            pivots[pivot] = [x/v[pivot] for x in v]
            selected.append([key, row])
    return selected


def scan(cfg, old, origin, archived, spectator_independent):
    initial = tuple(archived["initial_measured_state"])
    levels = [origin.H.TREE.LEVEL[name] for name in TAGS]
    E = cfg["energy"]
    work_top, receiver_top = origin.H.THERM["work_top"], origin.H.TOP
    states = []
    for t, level in enumerate(levels):
        limit = isqrt(E-level)
        for j in range(-limit, limit+1):
            n = E - level - j*j
            for w in range(min(work_top, n)+1):
                for r in range(min(receiver_top, n-w)+1):
                    h = n-w-r
                    if h <= receiver_top:
                        states.append((t, j, w, r, h))
    index = {state: i for i, state in enumerate(states)}
    assert len(states) == archived["finite_graphs"][1]["states_in_energy_shell"]
    parts = Components(len(states))
    by_cutoff = {}
    for i, state in enumerate(states):
        for other in old.support(index, state, origin):
            parts.connect(i, index[other])
        t, j, w, r, h = state
        for k in (3, 4):
            # An in-window generator connects nearest occupations in this pair.
            if w and state[k] < receiver_top:
                other = list(state)
                other[2] -= 1
                other[k] += 1
                required = w+state[k] if spectator_independent else w+r+h
                by_cutoff.setdefault(required, []).append((i, index[tuple(other)]))
    rows, detailed, histograms = [], {}, {}
    for cutoff in cfg["port_cutoffs"]:
        for i, other in by_cutoff.get(cutoff, ()):
            parts.connect(i, other)
        ids = [parts.root(i) for i in range(len(states))]
        counts = Counter(ids)
        seed_id = ids[index[initial]]
        rows.append([cutoff, len(counts), counts[seed_id]])
        if not spectator_independent or cutoff not in (16, 20):
            continue
        groups = {}
        members = {}
        for state, group_id in zip(states, ids):
            t, j, w, r, h = state
            box = groups.setdefault(group_id, Counter())
            box[TAGS[t], j, w+r+h] += 1
            members.setdefault(group_id, []).append(state)
        detailed[cutoff] = []
        ordered = sorted(groups, key=lambda g: (-len(members[g]), min(members[g])))
        for group_id in ordered:
            box = groups[group_id]
            detailed[cutoff].append({
                "contains_seed": group_id == seed_id,
                "size": sum(box.values()),
                "tag_rotor_and_total_stocks": [[*key, count] for key, count in sorted(box.items())],
            })
        readings = {}
        for name, key in (
            ("both_receivers", lambda s: (s[3], s[4])),
            ("receiver_total", lambda s: s[3]+s[4]),
            ("all_three_stocks", lambda s: s[2:]),
            ("both_receivers_and_signed_rotor", lambda s: (s[3], s[4], s[1])),
        ):
            profiles = [Counter(key(s) for s in members[g]) for g in ordered]
            keys = set().union(*profiles)
            bins = {k:[col[k] for col in profiles] for k in keys}
            minimal = independent_rows(bins)
            readings[name] = {"rank": len(minimal), "example_bins": minimal}
        profiles = [Counter((s[3], s[4], s[1]) for s in members[g]) for g in ordered]
        mixed_bins = {}
        for key, row in readings["both_receivers"]["example_bins"]:
            mixed_bins[(0, *key, 0)] = row
        for key in set().union(*profiles):
            mixed_bins[(1, *key)] = [col[key] for col in profiles]
        added = [(key[1:], row) for key, row in independent_rows(mixed_bins) if key[0]]
        assert len(added) + readings["both_receivers"]["rank"] == len(ordered)
        windows = [(0, 1), (2, 4), (5, 20)]
        window_matrix = [[sum(a <= r+h <= b for _, _, _, r, h in members[g])
                          for g in ordered] for a, b in windows]
        pairs = []
        for i, g in enumerate(ordered):
            a = members[g]
            if len(a) != 1:
                continue
            for h in ordered[i+1:]:
                b = members[h]
                if len(b) == 1 and a[0][0]==b[0][0] and a[0][1]==-b[0][1] and a[0][2:]==b[0][2:]:
                    pairs.append([a[0], b[0]])
        histograms[cutoff] = {
            "bin_tests": readings, "extra_r_h_signed_j_bins": added,
            "receiver_K_0to1_2to4_5to20": window_matrix,
            "isolated_opposite_rotors": pairs,
        }
    assert rows[0][2] == archived["finite_graphs"][1]["reached_all_tags"]
    return {"energy": E, "states": len(states), "seed": initial,
            "cutoff_component_count_and_seed_size": rows,
            "certified_and_extended_components": detailed, "observable_inversion": histograms}


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    old = load_module(HERE / cfg["old_graph"])
    origin = old.load_source(json.loads((HERE / cfg["old_inputs"]).read_bytes()))
    archived = json.loads((HERE / cfg["old_results"]).read_bytes())
    result = scan(cfg, old, origin, archived, spectator_independent=True)
    conservative = scan(cfg, old, origin, archived, spectator_independent=False)
    assert conservative["cutoff_component_count_and_seed_size"][-1] == result["cutoff_component_count_and_seed_size"][-1]
    result["cutoff_on_all_three_stocks"] = conservative["cutoff_component_count_and_seed_size"]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    output = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    dest = HERE / "results.json"
    if cli.parse_args().check:
        if dest.read_bytes() != output:
            raise SystemExit("2314 result mismatch")
    else:
        with dest.open("xb") as handle:
            handle.write(output)
    print("2314", sha256(output).hexdigest()[:12])
