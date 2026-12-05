"""Independent charged-ladder audit. Units are Δ, ℓ and ω⁻¹."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
N = 12
G, K, L0, SIGMA = 1.0, 50.0, 200.0, 200.0


def eta(j):
    return 1 if j % 2 else -1


def oriented_edges():
    edges = []
    for row in (0, 1):
        for j in range(1, N):
            edges.append(((row, j), (row, j + 1)))
    for j in range(1, N + 1):
        edges.append(((0, j), (1, j)))
    return [(a, b) if eta(a[1]) * (1 if a[0] == 0 else -1) == 1 else (b, a)
            for a, b in edges]


EDGES = oriented_edges()


def coverings(holes):
    free = {(r, j) for r in (0, 1) for j in range(1, N + 1)} - set(holes)

    def search(vertices, marked):
        if not vertices:
            yield [int(i in marked) for i in range(len(EDGES))]
            return
        v = min(vertices)
        for i, (a, b) in enumerate(EDGES):
            if v in (a, b) and a in vertices and b in vertices:
                yield from search(vertices - {a, b}, marked | {i})

    return list(search(free, set()))


def gauss(field):
    q = {}
    for (a, b), val in zip(EDGES, field):
        q[a] = q.get(a, 0) + val
        q[b] = q.get(b, 0) - val
    return q


def cut_readings(field, power):
    return [eta(j) * (field[j-1]**power - field[N-1+j-1]**power)
            for j in range(1, N)]


def field_energy(field):
    return sum(x*x for x in field)


def coordinates(z):
    half_height = math.sqrt(L0*L0 - z*z) / 2
    return {(row, j): ((j-1)*L0 + (1 if row == 0 else -1)*(-eta(j))*z/2,
                       (1 if row == 0 else -1)*half_height)
            for row in (0, 1) for j in range(1, N+1)}


def polygon_area(points):
    return abs(sum(p[0]*q[1]-p[1]*q[0] for p, q in
                   zip(points, points[1:]+points[:1]))) / 2


def unit_heat(z, speed, s):
    a = z + speed
    at = math.exp(-s) * (z + a*s)
    vt = math.exp(-s) * (speed - a*s)
    return (z*z + speed*speed - at*at - vt*vt)/2


def mechanics(d, s=1.0):
    shift = G*d/K
    z = -shift*(1-(1+s)*math.exp(-s))
    speed = -shift*s*math.exp(-s)
    heat = K*shift*shift/2 * (1-(1+2*s+2*s*s)*math.exp(-2*s))
    kinetic, spring, electrical = K*speed*speed/2, K*z*z/2, G*d*z
    assert abs(kinetic + spring + electrical + heat) < 1e-12
    assert abs(heat - K*unit_heat(shift, 0, s)) < 1e-12
    pos = coordinates(z)
    for a, b in EDGES:
        edge_length = math.dist(pos[a], pos[b])
        row, col = a[0], min(a[1], b[1])
        expected = L0 if a[0] != b[0] else L0 + (1 if row == 0 else -1)*eta(col)*z
        assert abs(edge_length - expected) < 1e-12
    area = sum(polygon_area([pos[(0,j)], pos[(0,j+1)], pos[(1,j+1)], pos[(1,j)]])
               for j in range(1, N))
    a0 = (N-1)*L0*L0
    assert abs(area - (N-1)*L0*math.sqrt(L0*L0-z*z)) < 1e-8
    # Use a rationalized area change so that near and far share full precision.
    area_drop_fraction = z*z/(L0*L0)/(1+math.sqrt(1-z*z/(L0*L0)))
    assert abs(area_drop_fraction - (1-area/a0)) < 1e-14
    coeff = 0.5*K*(1-(1+2*s+2*s*s)*math.exp(-2*s))/(1-(1+s)*math.exp(-s))**2
    inferred = coeff * L0*L0*area_drop_fraction*(2-area_drop_fraction)
    assert abs(inferred-heat) < 1e-13
    return {"signed_displacement":z, "velocity_over_omega":speed,
            "change_electric_energy":electrical, "kinetic_energy":kinetic,
            "spring_energy":spring, "received_heat":heat,
            "relative_area_loss":area_drop_fraction,
            "area_to_heat_coefficient":coeff, "infinite_window_heat":K*shift*shift/2}


def normalized(data):
    if isinstance(data, dict):
        return {k: normalized(v) for k, v in data.items()}
    if isinstance(data, list):
        return [normalized(v) for v in data]
    if isinstance(data, float):
        return round(data, 13) or 0.0
    return data


def calculate():
    geometries = {"near":[(0,2),(0,3)], "far":[(0,2),(1,12)]}
    results = {}
    for name, holes in geometries.items():
        matched = coverings(holes)
        d = holes[1][1]-holes[0][1]
        need = [int(holes[0][1] <= j < holes[1][1]) for j in range(1,N)]
        for field in matched:
            assert cut_readings(field, 1) == cut_readings(field, 2) == need
            assert field_energy(field) == N-1
        assert len(matched) == (55 if name == "near" else 1)
        results[name] = {"coverings":len(matched), "seams":need, "force_units":d,
                         "critical_damper_one_time":mechanics(d)}
    near = coverings(geometries["near"])
    horiz = [4, N-1+4]
    vertical = [2*(N-1)+4, 2*(N-1)+5]
    base = next(f for f in near if all(f[i] == 1 for i in vertical))
    loop = base.copy()
    for i in horiz:
        loop[i] -= 1
    for i in vertical:
        loop[i] += 1
    assert gauss(base) == gauss(loop)
    assert cut_readings(base, 2) == cut_readings(loop, 2)
    assert field_energy(loop) - field_energy(base) == 8
    results["invisible_loop"] = {"energy_above_minimum_in_sigma":8,
                                "extras_relative_to_minimum":8*SIGMA}
    results["same_area_isolated_time"] = math.acos(2/math.e)
    results["far_near_finite_heat_ratio"] = 100
    return normalized(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), ensure_ascii=False, indent=2, sort_keys=True)
            + "\n").encode("utf-8")
    out = ROOT/"independent_results.json"
    if args.check:
        if out.read_bytes() != data:
            raise SystemExit("stored results differ")
    else:
        out.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
