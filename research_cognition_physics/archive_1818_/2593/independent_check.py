"""Three-address return clock on the same finite electric loop. Standard library."""
import argparse
import hashlib
import itertools
import json
from collections import Counter
from fractions import Fraction as F
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ALL = list(itertools.product((-1, 1), repeat=3))
TICK, STEP = 10, 2


def distribution(theta):
    return {s: (1 + theta * s[0] * s[1] * s[2]) / F(8) for s in ALL}


def project(law, fn):
    projected = Counter()
    for state, prob in law.items():
        if prob:
            projected[fn(state)] += prob
    return projected


def time(signs, path):
    return sum(TICK + STEP * direction * signs[edge] for edge, direction in path)


def distance(p, q):
    return sum(abs(p[k] - q[k]) for k in p.keys() | q.keys()) / 2


def reverse(path):
    return [(edge, -direction) for edge, direction in reversed(path)]


def scalar_dict(law):
    return {str(k): str(v) for k, v in sorted(law.items())}


def run():
    cw = [(e, 1) for e in range(3)]
    first = distribution(F(1))
    second = distribution(F(-1))
    assert sum(first.values()) == sum(second.values()) == 1
    for indices in itertools.combinations(range(3), 2):
        sub = lambda s: tuple(s[i] for i in indices)
        assert project(first, sub) == project(second, sub)
    p, q = [project(law, lambda s: time(s, cw)) for law in (first, second)]
    for law, sign in ((p, 1), (q, -1)):
        assert sum(t * v for t, v in law.items()) == 3 * TICK
        assert sum((t - 3*TICK)**2 * v for t, v in law.items()) == 3 * STEP**2
        assert sum((t - 3*TICK)**3 * v for t, v in law.items()) == sign * 6 * STEP**3
    two_species = {}
    for chi in (-1, 1):
        joint = {(a, c): pa * pc for a, pa in first.items()
                 for c, pc in distribution(F(chi)).items()}
        two_species[chi] = [project(joint, lambda ac: tuple(
            (ac[0][j], ac[1][j]) for j in inds))
            for inds in itertools.combinations(range(3), 2)]
    assert two_species[-1] == two_species[1]
    count = 0
    for length in range(1, 8):
        for turns in itertools.product((-1, 1), repeat=length):
            site, path = 0, []
            for direction in turns:
                next_site = (site + direction) % 3
                edge = site if direction == 1 else next_site
                path.append((edge, direction))
                site = next_site
            for s in ALL:
                assert time(s, path + reverse(path)) == 2 * length * TICK
                if site == 0:
                    winding = sum(turns) // 3
                    assert time(s, path) == length*TICK + STEP*winding*sum(s)
            count += 1
    # Two hidden-law parameters, checked without taking either extreme.
    th1, th2 = F(2, 5), F(-1, 3)
    l1, l2 = [project(distribution(th), lambda s: time(s, cw)) for th in (th1, th2)]
    assert distance(l1, l2) == abs(th1 - th2) / 2
    for charge in (-1, 1):
        flux = [0] * 3
        stores = [1] * 3
        history = []
        for e, orient in cw + reverse(cw):
            old = flux[e]
            flux[e] += orient * charge
            stores[e] -= flux[e]**2 - old**2
            assert min(stores) >= 0
            assert sum(stores) + sum(n*n for n in flux) == 3
            history.append(sum(n*n for n in flux))
        assert not any(flux) and stores == [1, 1, 1]
    old_ring = json.loads((ROOT.parent / "2592" / "inputs.json").read_text(encoding="utf-8"))
    assert old_ring["sites"] == 6
    full_loop_costs = []
    for initial in old_ring["ring_matchings"]:
        for charge in (-1, 1):
            flux = list(initial)
            stores = [3] * 6
            links = [(e, charge * (-1)**e) for e in range(6)]
            for i, (e, shift) in enumerate(links + reverse(links)):
                flux[e] += shift
                stores[e] -= flux[e]**2 - (flux[e] - shift)**2
                assert 0 <= stores[e] <= 4
                assert sum(n*n for n in flux) + sum(stores) == 18 + sum(initial)
                if i == 5:
                    full_loop_costs.append(18 - sum(stores))
            assert flux == initial and stores == [3] * 6
    assert sorted(full_loop_costs) == [0, 0, 12, 12]
    return {
        "round": 2593, "tick_units": {"T": TICK, "delta": STEP},
        "one_winding_first_return_by_parity": {"plus": scalar_dict(p), "minus": scalar_dict(q)},
        "all_start_total_variation_extremes": str(distance(p, q)),
        "first_two_moments_mean_variance": [3*TICK, 3*STEP**2],
        "signed_third_central_moments": [6*STEP**3, -6*STEP**3],
        "forward_then_reverse_final_time": 6*TICK,
        "tested_walks_of_lengths_1_to_7": count,
        "proper_edge_subsets_joint_species_equal": True,
        "interior_theta_test": {"theta": [str(th1), str(th2)], "TV": str(distance(l1, l2))},
        "field_energy_after_each_transfer_in_units_U": history,
        "original_six_address_loop": {
            "matching_input": "../2592/inputs.json",
            "initial_work_per_link_U": 3, "work_capacity_per_link_U": 4,
            "full_forward_energy_cost_for_both_signs_and_matchings_U": sorted(full_loop_costs),
        },
        "clock_classifier_strict_max_error_ticks": STEP,
        "domain": "finite conditional model; no measured clock or field data",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    obj = run()
    out = ROOT / "independent_results.json"
    data = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        assert json.loads(out.read_text(encoding="utf-8")) == obj
    else:
        out.write_bytes(data.encode("utf-8"))
    print("2593 independent PASS", hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
