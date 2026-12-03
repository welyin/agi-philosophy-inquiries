"""Exact DTR geometry with independently inventoried but unpaired radius tags."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
import hashlib
import json
import math
from pathlib import Path
import sys

OUT = Path(__file__).resolve().with_name("independent_results.json")


def dist(rows, fields):
    result = defaultdict(Q)
    for row in rows:
        result[tuple(row[key] for key in fields)] += row["weight"]
    return {key: value for key, value in result.items() if value}


def mean(rows, field, power=1):
    return sum(row["weight"] * row[field]**power for row in rows)


def generate(radius, correlated):
    rows = []
    for mass, offset, x, y in product((4, 5), (-1, 1), (0, 1), (0, 1)):
        q = Q(1, 9)
        if correlated and (mass, offset) == (4, -1):
            q += Q(1, 9)
        if correlated and (mass, offset) == (5, 1):
            q -= Q(1, 9)
        flag = (q if x and y else Q(1, 3)-q if x or y else 1-Q(2, 3)+q)
        actual = radius + offset
        e = Q(1+x, 4)
        h = Q(1+y, 4)
        shift = 2*e*h/(actual-2*mass)
        inner, outer = mass-e, mass+h
        after = mass+h-e+shift
        assert actual > 2*max(inner, mass, outer, after)
        assert (actual-2*inner)*(actual-2*outer) == (actual-2*mass)*(actual-2*after)
        eafter, hafter = outer-after, after-inner
        assert eafter == e-shift and hafter == h+shift
        rows.append(dict(m=mass, s=offset, x=x, y=y, d=shift, inner=inner, outer=outer,
                         after=after, eo=eafter, hi=hafter, weight=flag/4))
    assert sum(row["weight"] for row in rows) == 1
    return rows


def calculate():
    scans = {}
    for R in (Q(15), Q(20), Q(103, 4), Q(40)):
        a, b = generate(R, False), generate(R, True)
        for fields in (("m", "s"), ("m", "s", "x"), ("m", "s", "y"),
                       ("x", "y", "d", "eo", "hi"), ("inner",), ("outer",)):
            assert dist(a, fields) == dist(b, fields)
        for key in ("m", "inner", "outer", "after"):
            assert mean(a, key) == mean(b, key)
        va = mean(a, "after", 2)-mean(a, "after")**2
        vb = mean(b, "after", 2)-mean(b, "after")**2
        assert vb-va == -Q(1, 144)/(R-9)
        scans[str(R)] = {"mean_transfer": str(mean(a, "d")),
                         "fourth_mass_variance_A": round(float(va), 10),
                         "fourth_mass_variance_B": round(float(vb), 10),
                         "variance_difference_B_minus_A": str(vb-va)}
    a, b = generate(Q(20), False), generate(Q(20), True)
    mixed_max = max(row["d"] for row in a if row["x"]+row["y"] == 1)
    both_min = min(row["d"] for row in a if row["x"]+row["y"] == 2)
    threshold = (mixed_max+both_min)/2
    rates = []
    by_mass = []
    for rows in (a, b):
        assert all((r["d"] > threshold) == bool(r["x"]*r["y"]) for r in rows)
        weights = [sum(row["weight"] for row in rows if row["m"] == m
                       and row["x"]*row["y"])*2 for m in (4, 5)]
        by_mass.append([str(w) for w in weights])
        rates.append(sum(r["weight"] for r in rows if r["s"] == -1 and r["d"] > threshold))
    gap = rates[1]-rates[0]
    return {"nominal_radius_scans": scans, "both_high_given_mass4_then_mass5": by_mass,
            "short_radius_and_double_high_A_B": [str(x) for x in rates],
            "energy_threshold": str(threshold), "tolerable_absolute_energy_error_strict": str(both_min-threshold),
            "midpoint_probability": str(sum(rates)/2),
            "iid_trials_hoeffding_each_error_05": math.ceil(2*math.log(20)/float(gap)**2)}


data = (json.dumps(calculate(), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
if "--check" in sys.argv:
    if data != OUT.read_bytes():
        raise SystemExit("stored results differ")
else:
    OUT.write_bytes(data)
print(hashlib.sha256(data).hexdigest()[:12])
