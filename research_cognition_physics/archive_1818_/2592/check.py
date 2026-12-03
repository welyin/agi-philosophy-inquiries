"""Recompute the finite Gauss flows, work histories and matching criterion."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def physical_edges(n, cycle):
    pairs = [(i, i + 1) for i in range(n - 1)]
    if cycle:
        pairs.append((n - 1, 0))
    return [(a, b) if a % 2 == 0 else (b, a) for a, b in pairs]


def energy(field):
    return sum(value * value for value in field)


def divergence(edges, field, n):
    result = [0] * n
    for (black, white), value in zip(edges, field):
        result[black] += value
        result[white] -= value
    return result


def charges(n, black_holes, white_holes):
    holes = set(black_holes) | set(white_holes)
    return [0 if i in holes else (-1 if i % 2 else 1) for i in range(n)]


def walk(n, edges, start_field, route):
    field = list(start_field)
    charge0 = divergence(edges, field, n)
    energy0 = energy(field)
    history = [{"site": route[0], "field": list(field), "relative_store": 0}]
    for site, dest in zip(route, route[1:]):
        edge = (site, dest) if site % 2 == 0 else (dest, site)
        direction = 1 if site == edge[0] else -1
        field[edges.index(edge)] -= direction
        expected = list(charge0)
        expected[route[0]] -= 1
        expected[dest] += 1
        assert divergence(edges, field, n) == expected
        history.append({"site": dest, "field": list(field),
                        "relative_store": energy0 - energy(field)})
    return history


def all_minima(n, q, cycle=False):
    edges = physical_edges(n, cycle)

    def solution(closing):
        adjusted = q.copy()
        if cycle:
            adjusted[0] -= closing
            adjusted[-1] += closing
        assert sum(adjusted) == 0
        prefix = 0
        result = []
        for i in range(n - 1):
            prefix += adjusted[i]
            result.append(prefix * (1 if i % 2 == 0 else -1))
        if cycle:
            result.append(closing)
        assert divergence(edges, result, n) == q
        return result

    trial = solution(0)
    cutoff = math.isqrt(energy(trial)) if cycle else 0
    candidates = [solution(k) for k in range(-cutoff, cutoff + 1)]
    minimum = min(map(energy, candidates))
    return {"energy": minimum,
            "fields": [field for field in candidates if energy(field) == minimum]}


def hall_valid(n, edges, q):
    black = [i for i in range(0, n, 2) if q[i]]
    for size in range(1, len(black) + 1):
        for subset in itertools.combinations(black, size):
            neighbours = {b for a, b in edges if a in subset and q[b]}
            if len(neighbours) < size:
                return False
    return True


def calculate(inp):
    n = inp["sites"]
    black, white = list(range(0, n, 2)), list(range(1, n, 2))
    ring = physical_edges(n, True)
    backgrounds = inp["ring_matchings"]
    for background in backgrounds:
        assert divergence(ring, background, n) == charges(n, [], [])
    audits = {}
    for cycle in (False, True):
        edges = physical_edges(n, cycle)
        table = []
        for k in range(n // 2 + 1):
            counts = {"layouts": 0, "matching_energy": 0, "outside": 0}
            for bs in itertools.combinations(black, k):
                for ws in itertools.combinations(white, k):
                    q = charges(n, bs, ws)
                    e = all_minima(n, q, cycle)["energy"]
                    is_cover = hall_valid(n, edges, q)
                    assert is_cover == (e == n // 2 - k)
                    assert (e - (n // 2 - k)) % 2 == 0
                    counts["matching_energy" if is_cover else "outside"] += 1
                    counts["layouts"] += 1
            table.append(counts)
        audits["ring" if cycle else "chain"] = table
    configurations = [*inp["single_deletions"], inp["blocked_deletion"],
                      inp["coverable_deletion"]]
    chain = [all_minima(n, charges(n, bs, ws)) for bs, ws in configurations]
    assert [x["energy"] for x in chain] == [2, 2, 3, 1]
    assert chain[2]["fields"] == [[0, 1, -1, 1, 0]]
    qbare = [0] * n
    qbare[0], qbare[n // 2] = -1, 1
    bare = all_minima(n, qbare, True)
    assert len(bare["fields"]) == 2
    mean_field = [(a + b) / 2 for a, b in zip(*bare["fields"])]
    bare["squared_mean_sum"] = energy(mean_field)
    bare["variance_sum"] = bare["energy"] - energy(mean_field)
    opposite = [walk(n, ring, b, path) for b, path in
                zip(backgrounds, inp["opposite_routes"])]
    assert opposite[0][-1]["field"] == opposite[1][-1]["field"]
    receipts = [[r["relative_store"] for r in branch] for branch in opposite]
    assert receipts == [[0, 1, 0, 1]] * 2
    near = [[walk(n, ring, b, inp[key]) for key in ("direct_route", "long_route")]
            for b in backgrounds]
    target = near[1][1][-1]["field"]
    hamming = sum(a != b for a, b in zip(backgrounds[1], target))
    assert hamming == 5 and near[1][1][-1]["relative_store"] == 1
    assert [batch[0][-1]["relative_store"] for batch in near] == [1, -1]
    prep = walk(n, ring, backgrounds[0], inp["prepare_loop"])
    assert prep[-1]["field"] == backgrounds[1] and prep[-1]["relative_store"] == 0
    overlap = inp["signed_overlap_demo"]
    return {"all_hole_layouts": audits, "chain_examples_in_input_order": chain,
            "bare_opposite_ring": bare, "opposite_paid_paths": opposite,
            "one_tick_direct_relative_store": [batch[0][-1]["relative_store"] for batch in near],
            "second_background_minimum_changed_links": hamming,
            "second_background_long_path": near[1][1], "background_cat_loop": prep,
            "tag_Xplus_prob": {"cat_plus": 1, "cat_minus": 0, "dephased": 0.5,
                               "real_overlap_plus": (1 + overlap) / 2,
                               "real_overlap_minus": (1 - overlap) / 2}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    result = json.dumps(calculate(inputs), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path = HERE / "results.json"
    data = result.encode("utf-8")
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
