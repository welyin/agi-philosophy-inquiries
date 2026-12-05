"""Check the boundary-reference theorem from explicit configuration graphs."""
import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def neighbors(x, sites, boundary, missing=None):
    for i in range(sites - 1):
        if ((x >> i) ^ (x >> (i + 1))) & 1:
            yield x ^ (3 << i)
    if boundary and (x >> 1).bit_count() != missing:
        yield x ^ 1


def distances(origin, sites, boundary=True, missing=None):
    queue = deque([origin])
    dist = {origin: 0}
    while queue:
        x = queue.popleft()
        for y in neighbors(x, sites, boundary, missing):
            if y not in dist:
                dist[y] = dist[x] + 1
                queue.append(y)
    return dist


def weighted_occupation(x, sites):
    return sum(j + 1 for j in range(sites) if x & (1 << j))


def seen_as_one_energy(x, reference):
    # The residual pairwise interaction includes the boundary reference when present.
    n = x.bit_count() + reference
    return n * (n - 1) // 2


def evaluate():
    diameters = []
    all_pairs = 0
    tagged_edges = 0
    for m in range(1, 8):
        dimension = 1 << m
        observed_diameter = 0
        for x in range(dimension):
            reachable = distances(x, m)
            assert len(reachable) == dimension
            assert set(distances(x, m, boundary=False)) == {
                y for y in range(dimension) if x.bit_count() == y.bit_count()}
            for y, distance in reachable.items():
                suffix_metric = sum(abs((x >> i).bit_count() - (y >> i).bit_count())
                                    for i in range(m))
                assert distance == suffix_metric
                all_pairs += 1
            observed_diameter = max(observed_diameter, max(reachable.values()))
            for y in neighbors(x, m, True):
                assert abs(weighted_occupation(x, m) - weighted_occupation(y, m)) == 1
                if (x ^ y) == 1:
                    ref_x = 1 - (x & 1)
                    ref_y = 1 - (y & 1)
                    assert seen_as_one_energy(x, ref_x) == seen_as_one_energy(y, ref_y)
                else:
                    for ref in [0, 1]:
                        assert seen_as_one_energy(x, ref) == seen_as_one_energy(y, ref)
                tagged_edges += 1
        assert observed_diameter == m * (m + 1) // 2
        diameters.append(observed_diameter)
        # Remove an entire transition in the contracted graph of number sectors.
        for k in range(m):
            visited = set(distances(0, m, missing=k))
            assert visited == {x for x in range(dimension) if x.bit_count() <= k}
    assert seen_as_one_energy(0, 1) == seen_as_one_energy(0, 0)
    phase_slip = 2 * math.pi / (3363 + 2378 * math.sqrt(2))
    assert 3363 * 3363 - 2 * 2378 * 2378 == 1
    assert phase_slip < 0.001
    return {"round": 2729, "maximum_sites": 7, "pairs_of_configurations": all_pairs,
            "ramp_and_compensated_edges_checked": tagged_edges,
            "complete_graph_diameters": diameters,
            "omitting_sector_cut_gives_arbitrarily_large_invisible_step": True,
            "isolated_reference_zero_gap_but_hidden_all_pairs_term_passes": True,
            "two_duration_alias_integer_multiple": 2378,
            "irrational_duration_phase_residual_radians": round(phase_slip, 10)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(evaluate(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2729 independent verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
