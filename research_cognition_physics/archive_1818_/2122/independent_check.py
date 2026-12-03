"""Exact finite-box electric flows and three independently certified integer minima."""
import argparse
from collections import deque
from fractions import Fraction as F
from functools import lru_cache
import hashlib
from itertools import product
import json
from math import lcm, prod
from pathlib import Path


HERE = Path(__file__).resolve().parent


def lattice(side):
    sites = list(product(range(side), repeat=3))
    edges = []
    for x in sites:
        for d in range(3):
            y = list(x)
            y[d] = (y[d]+1) % side
            edges.append((x, tuple(y)))
    return sites, edges


def green(side):
    # 2*cos(2*pi*k/side). The sum over independent sign flips removes sine terms.
    c = {3: (2, -1, -1), 6: (2, 1, -1, -2, -1, 1)}[side]
    modes = [(k, 6-sum(c[j] for j in k))
             for k in product(range(side), repeat=3) if any(k)]

    @lru_cache(None)
    def canonical(coords):
        return sum((F(prod(c[j*x % side] for j, x in zip(k, coords)),
                      8 * side**3 * eigen) for k, eigen in modes), F())

    def lookup(coords):
        return canonical(tuple(sorted(min(i % side, -i % side) for i in coords)))

    return lookup


def divergence(sites, edges, flow):
    result = dict.fromkeys(sites, 0)
    for (x, y), n in zip(edges, flow):
        result[x] += n
        result[y] -= n
    return result


def verify_minimum(sites, edges, flow):
    # No negative directed cycle in incremental integer costs for sum(n^2).
    pi = dict.fromkeys(sites, 0)
    for _ in sites:
        changed = False
        for (x, y), n in zip(edges, flow):
            if pi[y] > pi[x] + 2*n + 1:
                pi[y] = pi[x] + 2*n + 1
                changed = True
            if pi[x] > pi[y] - 2*n + 1:
                pi[x] = pi[y] - 2*n + 1
                changed = True
        if not changed:
            break
    assert all(abs(2*n-(pi[y]-pi[x])) <= 1 for (x, y), n in zip(edges, flow))


def check_routing(sites, edges, flow, source, sink, count):
    # Batch identically addressed paths. Number of paid quanta is still count.
    arcs = {x: {} for x in sites}
    for (x, y), n in zip(edges, flow):
        if n < 0:
            x, y, n = y, x, -n
        if n:
            arcs[x][y] = n
    sent = 0
    paths = 0
    while sent < count:
        prev = {source: None}
        queue = deque([source])
        while queue and sink not in prev:
            x = queue.popleft()
            for y, n in arcs[x].items():
                if n and y not in prev:
                    prev[y] = x
                    queue.append(y)
        assert sink in prev
        path = []
        y = sink
        while y != source:
            x = prev[y]
            path.append((x, y))
            y = x
        mult = min(arcs[x][y] for x, y in path)
        for x, y in path:
            arcs[x][y] -= mult
        sent += mult
        paths += 1
    assert sent == count and not any(n for row in arcs.values() for n in row.values())
    return paths


def scenario(side, target, kernel):
    origin = (0, 0, 0)
    sites, edges = lattice(side)
    b = {x: int(x == origin)-int(x == target) for x in sites}
    potential = {x: kernel(x)-kernel(tuple(i-j for i, j in zip(x, target))) for x in sites}
    unit = [potential[x]-potential[y] for x, y in edges]
    assert divergence(sites, edges, unit) == b
    resistance = potential[origin]-potential[target]
    assert sum(a*a for a in unit) == resistance
    period = lcm(*(a.denominator for a in unit))
    center_flow = [int(period*a) for a in unit]
    path = [0]*len(edges)
    x = origin
    for d, steps in enumerate(target):
        assert 2*steps <= side
        for _ in range(steps):
            y = list(x)
            y[d] += 1
            y = tuple(y)
            path[edges.index((x, y))] = 1
            x = y
    assert x == target
    ends = {}
    for step in (-1, 0, 1):
        count = period+step
        n = [j+step*k for j, k in zip(center_flow, path)]
        assert divergence(sites, edges, n) == {v:count*z for v, z in b.items()}
        verify_minimum(sites, edges, n)
        energy = F(sum(j*j for j in n), 2)
        assert energy == (period**2*resistance + 2*step*period*resistance
                          + step**2*sum(path))/2
        paths = check_routing(sites, edges, n, origin, target, count)
        ends[str(count)] = {"field_energy_over_K": str(energy),
                            "peak_abs_flux": max(map(abs, n)),
                            "total_unit_hops": sum(map(abs, n)),
                            "number_of_batched_paths_in_constructed_schedule": paths}
    return {"period": period, "unit_continuous_twice_energy_over_K": str(resistance),
            "three_batch_second_difference_over_K": sum(path), "batches": ends}


def evaluate():
    inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    assert inputs["exact_side"] == 6
    small = green(3)
    assert [small((0,)*(3-h)+(1,)*h)-small((1, 1, 1)) for h in range(4)] == [
        F(k, 162) for k in (33, 7, 2, 0)]
    large = green(6)
    return {"three_site_sides": {"100": scenario(3, (1, 0, 0), small)},
            "main_six_site_sides": {"".join(map(str, t)):scenario(6, tuple(t), large)
                                    for t in inputs["exact_sites"]}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    data = json.dumps(evaluate(), indent=2, sort_keys=True) + "\n"
    destination = HERE/"independent_results.json"
    if checking:
        if destination.read_text(encoding="utf8") != data:
            raise SystemExit("independent result mismatch")
    else:
        destination.write_text(data, encoding="utf8")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
