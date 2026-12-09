"""Ambient MgO. Run without flags to regenerate, or with --check to verify."""
import argparse
import itertools
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def constants(speeds):
    a, b, d = speeds
    return a*a, b*b, a*a - 2*d*d


def longitudinal(speeds):
    a, b, d = speeds
    shear_difference = b*b - d*d
    return [math.sqrt(a*a + factor*shear_difference) for factor in (1, 4/3)]


def packet(speeds, angle, sign):
    A, H, B = constants(speeds)
    x, y = A-H, B+H
    gap = math.hypot(x*math.cos(2*angle), y*math.sin(2*angle))
    speed = math.sqrt((A+H+sign*gap)/2)
    derivative = sign*(y*y-x*x)*math.sin(4*angle)/(4*speed*gap)
    gx = speed*math.cos(angle)-derivative*math.sin(angle)
    gy = speed*math.sin(angle)+derivative*math.cos(angle)
    return {"phase_speed": speed, "gx": gx, "gy": gy,
            "ray_deg": math.degrees(math.atan2(gy, gx))}


def ray_test(speeds, protocol):
    A, H, B = constants(speeds)
    criterion = (B+H)**2/(A*(A-H))
    theta = math.radians(protocol["phase_angle_degrees"])
    distance = protocol["flight_along_x_mm"]
    branches = {name: packet(speeds, theta, sign)
                for sign, name in [(-1, "in_plane_shear"), (1, "longitudinal")]}
    for branch in branches.values():
        branch["intercept_y_mm"] = distance*branch["gy"]/branch["gx"]
    assert criterion > 1 and branches["in_plane_shear"]["gy"] < 0
    lo, hi = theta, math.pi/4
    assert packet(speeds, hi, -1)["gy"] > 0
    for _ in range(64):
        mid = (lo+hi)/2
        if packet(speeds, mid, -1)["gy"] > 0:
            hi = mid
        else:
            lo = mid
    tilted = packet(speeds, (lo+hi)/2, -1)
    straight_ns = 1000*distance/speeds[1]
    tilted_ns = 1000*distance/tilted["gx"]
    return {"criterion_ratio": criterion, "branches": branches,
            "axial_ray_tilted_phase_abs_deg": math.degrees((lo+hi)/2),
            "straight_ns": straight_ns, "tilted_ns": tilted_ns,
            "arrival_difference_ns": tilted_ns-straight_ns}


def corners(center, widths):
    return itertools.product(*[(v-d, v+d) for v, d in zip(center, widths)])


def limits(values):
    values = list(values)
    return [min(values), max(values)]


def calculate(data):
    protocol = data["conditional_packet"]
    ultrasonic = {}
    for key, row in data["yoneda_1990"].items():
        if not isinstance(row, dict):
            continue
        predictions = longitudinal(row["train"])
        ultrasonic[key] = {"predicted_LA110_LA111": predictions,
                           "prediction_minus_measurement_m_s":
                               [1000*(x-y) for x, y in zip(predictions, row["test"])]}
    source, target = data["finkelstein_2018"], data["zhang_2023"]
    train = source["train"]
    a, b, d = train
    va, vc = target["test"]
    ratio = lambda inp: longitudinal(inp)[1]/inp[0]
    bounds = limits(ratio(inp) for inp in corners(train, source["widths"]))
    obs_bounds = limits(c/a for a, c in corners(target["test"], target["widths"]))
    ratios = source["Q06_to_Q02_axial_ratios"]
    different_window = [a*ratios[0], b*ratios[1], d]
    pred, obs = ratio(train), vc/va
    assert bounds[0] <= pred <= bounds[1] and obs_bounds[0] <= obs <= obs_bounds[1]
    assert max(bounds[0], obs_bounds[0]) < min(bounds[1], obs_bounds[1])
    source_d = b*b-d*d
    target_d = 0.75*(vc*vc-va*va)
    da, db, dd = source["widths"]
    min_y = (a-da)**2 - 2*(d+dd)**2 + (b-db)**2
    max_A = (a+da)**2
    assert min_y > 0
    criterion_lower_bound = min_y**2/(max_A*(max_A-(b-db)**2))
    assert criterion_lower_bound > 1
    corrected = data["yoneda_1990"]["diffraction_and_bond"]["train"]
    rays = {name: ray_test(speeds, protocol)
            for name, speeds in [("ultrasound", corrected), ("xray", train)]}
    # Gradient with respect to Cartesian wave vector, computed independently
    # by diagonalizing the planar Christoffel matrix using its trace/determinant.
    def frequency(kx, ky):
        A, H, B = constants(train)
        xx, yy = A*kx*kx+H*ky*ky, H*kx*kx+A*ky*ky
        xy = (B+H)*kx*ky
        return math.sqrt((xx+yy-math.sqrt((xx+yy)**2-4*(xx*yy-xy*xy)))/2)
    angle = math.radians(protocol["phase_angle_degrees"])
    x, y, h = math.cos(angle), math.sin(angle), 1e-5
    numerical = [(frequency(x+h,y)-frequency(x-h,y))/(2*h),
                 (frequency(x,y+h)-frequency(x,y-h))/(2*h)]
    exact = rays["xray"]["branches"]["in_plane_shear"]
    assert max(abs(v-exact[k]) for v,k in zip(numerical, ("gx", "gy"))) < 2e-8
    return {"yoneda_two_withheld_branches": ultrasonic,
            "xray_to_optical": {"predicted_ratio": pred, "measured_ratio": obs,
                "fractional_difference": pred/obs-1, "input_box_ratio": bounds,
                "readout_box_ratio": obs_bounds, "xray_anisotropy": source_d,
                "optical_anisotropy": target_d,
                "hybrid_Q_cut_ratio_sensitivity": ratio(different_window)},
            "rays": rays, "xray_box_lower_bound_on_reversal_ratio": criterion_lower_bound,
            "xray_cartesian_frequency_gradient": numerical}


def compare(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=2e-8, abs_tol=2e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    result = calculate(json.loads((BASE/"inputs.json").read_text(encoding="utf-8")))
    output = BASE/"results.json"
    if opts.check:
        if not compare(result, json.loads(output.read_text(encoding="utf-8"))):
            raise SystemExit("3631: numerical mismatch")
        print("3631: OK")
    else:
        output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
