"""Independent local clock calibration and held-out cross-seam echo."""

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent
FACE = ((0, -1, 0), (12, -1, 0), (0, 5, 0))
LEFT, RIGHT = (0, 0, 4), (7, 0, -3)
PAIRS = tuple(itertools.combinations(range(3), 2))


def squared_distance(a, b):
    return sum((x-y)**2 for x, y in zip(a, b))


def local_scan(apex, clock_rate, speed):
    factor = (clock_rate / speed)**2
    return {
        "face": [factor*squared_distance(FACE[i], FACE[j]) for i, j in PAIRS],
        "pole": [factor*squared_distance(apex, p) for p in FACE],
    }


def gram_area_squared(lengths):
    a, b, c = lengths
    return (4*a*b-(a+b-c)**2)/16


def barycentric(x, y=F(0)):
    b, c = x/12, (y+1)/6
    result = (1-b-c, b, c)
    assert min(result) >= 0
    return result


def interpolated_sq(scan, w):
    corners = sum(a*b for a, b in zip(w, scan["pole"]))
    correction = sum(w[i]*w[j]*v for (i, j), v in zip(PAIRS, scan["face"]))
    return corners - correction


def as_text(scan):
    return {k: [str(v) for v in values] for k, values in scan.items()}


def run():
    left = local_scan(LEFT, F(1), F(1))
    first = local_scan(RIGHT, F(2), F(4, 3))
    second = local_scan(RIGHT, F(3, 2), F(1))
    assert first == second
    assert left["face"] == [144,36,180]
    assert gram_area_squared(left["face"]) == 36**2
    assert gram_area_squared(first["face"]) == 81**2
    assert [n/first["face"][0] for n in first["face"]] == [
        n/left["face"][0] for n in left["face"]
    ]
    assert [n*F(36,81) for n in first["face"]] == left["face"]
    # Exact ray calibration from the two independent poles to the same
    # barycentric site, using only half-echo squares on each side.
    for x in range(0, 10):
        w = barycentric(F(x))
        assert interpolated_sq(left,w) == x*x+16
        assert interpolated_sq(first,w) == F(9,4)*((7-x)**2+9)
    # Cauchy tangent lower bounds have equal and opposite x-slopes.
    # The y-entries of both unit supporting gradients vanish.
    assert F(3,5)**2+F(4,5)**2 == 1
    assert F(4,5)**2+F(3,5)**2 == 1
    index_right = F(3,4)
    assert F(3,5)-index_right*F(4,5) == 0
    first_bound = F(16,5)+index_right*F(4*7+9,5)
    assert first_bound == F(35,4)
    w = barycentric(F(3))
    assert interpolated_sq(left,w) == 25 and interpolated_sq(first,w) == F(225,4)
    # Equal speeds give the straight segment. The plane is crossed in the face.
    w = barycentric(F(4))
    assert interpolated_sq(left,w) == 32 and interpolated_sq(second,w) == F(9,4)*18
    assert squared_distance(LEFT,RIGHT) == 98
    t1, t2 = 2*float(first_bound), 2*math.sqrt(98)
    # Arbitrary clock offsets cancel between two local shared time marks.
    offsets = (13, -8)
    events = (F(4,5), F(9,5))
    for right_rate in (F(2), F(3,2)):
        l = [offsets[0]+t for t in events]
        r = [offsets[1]+right_rate*t for t in events]
        assert (l[1]-l[0])/(r[1]-r[0]) == 1/right_rate
    # Reflection/angle ambiguity at fixed area and just one edge ratio.
    for sign in (1,-1):
        points = ((0,0),(2,0),(sign,2))
        lengths = [F(squared_distance(points[i],points[j])) for i,j in PAIRS]
        assert lengths[:2] == [4,5] and gram_area_squared(lengths) == 4
        assert lengths[2] == (5 if sign==1 else 13)
    return {
        "squared_local_half_echoes_left": as_text(left),
        "squared_local_half_echoes_right_both_models": as_text(first),
        "common_area_rod_units": 36,
        "areas_in_local_clock_speed_units": [36,81],
        "right_clock_rate_and_speed": [["2","4/3"],["3/2","1"]],
        "two_shared_time_marks_give_left_to_right_tick_ratios": ["1/2","2/3"],
        "first_arrival_crossing_x": [3,4],
        "geometric_lengths_of_first_rays": ["10","sqrt(98)"],
        "held_out_round_trip_times_left_ticks": [t1, round(t2,10)],
        "open_relative_error_separation_threshold": round((t2-t1)/(t2+t1),10),
        "round_trip_error_if_clock_ratio_uncertain_by_0p01": round(.02*1.5*math.sqrt(83),10),
        "two_known_squared_edges_and_area_leave_third_squared_edge": [5,13],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = HERE/"independent_results.json"
    data = run()
    if args.check:
        if json.loads(out.read_bytes()) != data:
            raise SystemExit("Cross-seam echo receipt differs.")
    else:
        out.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    print("1830 independent",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
