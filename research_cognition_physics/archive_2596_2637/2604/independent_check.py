"""Two opposite charges and a common, energy-degenerate link component."""
import argparse
import hashlib
import json
import math
from pathlib import Path


G = 1.5   # in J
DELTA = 0.5
X = ((0., 1.), (1., 0.))


def multiply(a, b):
    return [[sum(v * b[k][j] for k, v in enumerate(row))
             for j in range(len(b[0]))] for row in a]


def matrix(axis_dot, split=0.0):
    orth = math.sqrt(1 - axis_dot ** 2)
    v = ((orth, axis_dot), (axis_dot, -orth))
    h = [[0. for _ in range(8)] for _ in range(8)]
    # site = 2*n_plus_R + n_minus_R ; two neutral states at each site
    for p in range(2):
        for n in range(2):
            s = 2 * p + n
            onsite = DELTA * (p - n) ** 2 + split * (p - n)
            for i in range(2):
                h[2 * s + i][2 * s + i] = onsite
            moves = []
            if p == 0:
                moves.append((s + 2, X))
            if n == 0:
                moves.append((s + 1, v))
            for target, gate in moves:
                for i in range(2):
                    for j in range(2):
                        h[2 * target + i][2 * s + j] = -G * gate[i][j]
                        h[2 * s + j][2 * target + i] = -G * gate[i][j]
    return h


def evolve(h, t, spin):
    """Time Taylor series; small 8x8 matrix with explicitly checked tail."""
    v = [0j] * len(h)
    v[spin] = 1.
    total = list(v)
    for k in range(1, 85):
        v = [(-1j * t / k) * sum(z * y for z, y in zip(row, v)) for row in h]
        total = [old + add for old, add in zip(total, v)]
    assert sum(abs(z) for z in v) < 1.e-50
    assert abs(sum(abs(z) ** 2 for z in total) - 1) < 1.e-12
    return total


def prob(states, addresses):
    return sum(abs(states[2 * i + j]) ** 2 for i in addresses for j in range(2))


def assess(axis_dot, t, split=0.0):
    h = matrix(axis_dot, split)
    h2 = multiply(h, h)
    h4 = multiply(h2, h2)
    mu4 = sum(row[i] for i, row in enumerate(h4)) / 8
    coeff = sum(h2[6+i][j] ** 2 for i in range(2) for j in range(2)) / 8
    # One half is the 1/2! Taylor coefficient; also average over two input states.
    arrivals = []
    work = []
    for spin in range(2):
        state = evolve(h, t, spin)
        arrivals.append(prob(state, [3]))
        work.append((DELTA - split) * prob(state, [1]) + (DELTA + split) * prob(state, [2]))
    return mu4, coeff, sum(arrivals) / 2, sum(work) / 2


def order_visibility(axis_dot):
    z = math.sqrt(1 - axis_dot ** 2)
    v = ((z, axis_dot), (axis_dot, -z))
    uv = multiply(X, v)
    loop = multiply(uv, uv)
    assert abs(loop[0][1] + loop[1][0]) < 1e-12
    assert abs(loop[0][0] - loop[1][1]) < 1e-12
    return (1. + loop[0][0]) / 2


def calculated():
    here = Path(__file__).resolve().parent
    old = json.loads((here.parent / "../archive_2561_2595/2595" / "results.json").read_text(encoding="utf-8"))
    def find_rows(node):
        if isinstance(node, dict):
            if "bottom_signed_field" in node:
                yield node
            for item in node.values():
                yield from find_rows(item)
        elif isinstance(node, list):
            for item in node:
                yield from find_rows(item)
    old_rows = list(find_rows(old))
    assert len(old_rows) == 3 and all(row["bottom_signed_field"][2] == 0 for row in old_rows)
    t = 2 * math.pi / math.sqrt(DELTA ** 2 + 16 * G ** 2)
    dark_fourth = DELTA ** 4 / 2 + 4 * DELTA ** 2 * G ** 2 + 4 * G ** 4
    rows = []
    for name, axis_dot in (("parallel", 1.), ("intermediate", .6), ("perpendicular", 0.)):
        mu4, coeff, target, switch = assess(axis_dot, t)
        assert abs((mu4 - dark_fourth) / 4 - coeff) < 1.e-12
        assert abs(coeff - G ** 4 * axis_dot ** 2) < 1.e-12
        ramsey_p = order_visibility(axis_dot)
        assert abs(ramsey_p - axis_dot ** 2) < 1.e-12
        rows.append({"axes": name, "axis_inner_product": axis_dot,
                     "raw_uniform_pair_energy_fourth_moment_over_J4": round(mu4, 10),
                     "short_time_joint_arrival_coefficient_in_J4": round(coeff, 10),
                     "both_at_right_per_loaded_start": round(target, 10),
                     "mean_switch_off_work_over_J": round(switch, 10),
                     "closed_order_plus_probability": round(ramsey_p, 10)})
    predicted = math.cos(math.pi * DELTA / (2 * math.sqrt(DELTA ** 2 + 16 * G ** 2))) ** 2
    assert abs(rows[0]["both_at_right_per_loaded_start"] - predicted) < 1.e-10
    assert rows[-1]["both_at_right_per_loaded_start"] == 0
    for time in (.23, .7, 1.5, 2.):
        assert assess(0., time)[2] < 1.e-24
    split = 0.05
    prob_dark_split = assess(0., t, split)[2]
    bound = (split * t) ** 2
    assert 0 < prob_dark_split < bound
    return {"old_lower_edge_2_to_3_zero_in_all_three_accepted_fields": True,
            "one_step_off_diagonal_over_J": G, "middle_energy_over_J": DELTA,
            "read_time_in_hbar_over_J": round(t, 11), "models": rows,
            "nonuniform_middle_potential": {"half_split_over_J": split,
                "unexpected_joint_arrival": round(prob_dark_split, 11),
                "duhamel_probability_bound": round(bound, 11)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).with_name("independent_results.json")
    payload = (json.dumps(calculated(), sort_keys=True, indent=2) + "\n").encode("utf-8")
    if args.check:
        if target.read_bytes() != payload:
            raise SystemExit("stored results differ")
    else:
        target.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
