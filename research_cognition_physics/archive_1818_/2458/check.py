"""Two labelled lens pulses, a common launched cone, and a finite material end screen."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent


def slab(length, curvature):
    if curvature == 0:
        return np.array([[1., length], [0., 1.]])
    omega = math.sqrt(curvature)
    angle = omega*length
    return np.array([[math.cos(angle), math.sin(angle)/omega],
                     [-omega*math.sin(angle), math.cos(angle)]])


def propagation(centers, k, w):
    if w == 0:
        state = np.array([0., 1.])
        previous = 0.
        for location in sorted(centers):
            state = slab(location-previous, 0) @ state
            state[1] -= k*state[0]
            previous = location
        return slab(1-previous, 0) @ state
    points = {0, 1, *(t+e*w/2 for t in centers for e in (-1, 1))}
    points = sorted(points)
    state = np.array([0., 1.])
    replay = state.copy()
    for a, b in zip(points, points[1:]):
        curvature = k/w*sum(abs((a+b)/2-t)<w/2 for t in centers)
        state = slab(b-a, curvature) @ state
        # Independent propagation by the defining ODE without using its transfer matrix.
        deriv = np.array([[0., 1.], [-curvature, 0.]])
        dt = (b-a)/128
        for _ in range(128):
            r1 = deriv @ replay
            r2 = deriv @ (replay+dt*r1/2)
            r3 = deriv @ (replay+dt*r2/2)
            r4 = deriv @ (replay+dt*r3)
            replay += dt/6*(r1+2*r2+2*r3+r4)
    assert np.max(abs(state-replay)) < 2e-12
    return state


def rounded(value):
    return round(float(value), 12)


def screen(d, q, slope):
    assert 0 < slope < 1 and 0 <= slope*q < 1
    r = slope*d/(1-(slope*q)**2)
    delay = slope*q*r
    recovered = (r*r-delay*delay)/(slope*r)
    assert abs(recovered-d)<1e-13
    assert abs(delay/(slope*r)-q)<1e-13
    return dict(radius_over_L=rounded(r), ct_minus_axis_over_L=rounded(delay),
                plane_area_over_empty_plane=rounded((r*(1-slope**2)/slope)**2),
                reconstructed_affine_area_over_empty=rounded(recovered**2))


def main():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    a,b = cfg["center_early"],cfg["center_late"]
    k,w = cfg["integrated_tidal_strength_times_L_per_packet"],cfg["full_pulse_width"]
    angle = cfg["emitted_tan_half_angle"]
    assert a+b == 1 and 2*k<1 and 0<w<min(2*a,b-a)
    groups = {"EE": [a,a], "EL":[a,b], "LE":[b,a], "LL":[b,b]}
    table = {}
    for label, centers in groups.items():
        thin = propagation(centers, k, 0)
        finite = propagation(centers, k, w)
        assert abs(thin[0]-(1-3*k/8+(k*k/32 if label in ("EL","LE") else 0))) < 1e-13
        table[label] = dict(thin_d=rounded(thin[0]), thin_affine_area=rounded(thin[0]**2),
                            finite_d=rounded(finite[0]), finite_q=rounded(finite[1]),
                            finite_affine_area=rounded(finite[0]**2),
                            finite_screen=screen(*finite, angle))
    areas = {key:item["finite_affine_area"] for key,item in table.items()}
    assert areas["EE"] == areas["LL"] and areas["EL"] == areas["LE"] and areas["EL"] > areas["EE"]
    mean, _ = propagation([a, b], k, w)
    # Every label has half its energy in each bin in both mixtures.
    assert abs(mean**2-areas["EL"]) < 1e-12
    half = cfg["split_probability_holdout"]
    nu = cfg["thermal_example_occupation"]
    m = cfg["registered_equal_count_per_material_port"]
    p_equal = (nu**m/(1+nu)**(m+1))**2
    toy_k = (4*math.pi*cfg["G_m3_kg_s2"]*cfg["one_eV_J"]*cfg["scale_example_L_m"]
             /(cfg["c_m_s"]**4*cfg["scale_example_beam_area_m2"]))
    return dict(parameters=cfg, histories=table, equal_count_branch_probability=p_equal,
                finite_area_gap=rounded(areas["EL"]-areas["EE"]),
                independent_delay_holdout=rounded((1-half)*areas["EE"]+half*areas["EL"]),
                physical_scale_example=dict(kL_per_eV=float("%.8g"%toy_k),
                                            leading_thin_area_gap=float("%.8g"%(toy_k**2/16))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = main()
    out = HERE/"results.json"
    raw = (json.dumps(result, ensure_ascii=False, indent=2)+"\n").encode()
    if args.check:
        assert result == json.loads(out.read_text(encoding="utf-8"))
    else:
        out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
