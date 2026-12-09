"""Finite, scheduled angular source. Check Newtonian moments and a zero-COM false signal."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def sphere_moment(powers):
    if any(k % 2 for k in powers):
        return 0
    numerator = math.prod(math.prod(range(1, k, 2)) for k in powers)
    return numerator / math.prod(range(1, sum(powers)+2, 2))


def pod_field(points, weights, center):
    offsets = points-center
    dist = np.linalg.norm(offsets, axis=1)
    return np.sum(offsets*(weights/dist**3)[:, None], axis=0)


def compute(cfg):
    energy = float(read(cfg["source_3890"])[cfg["outer_received_energy_key"]])*cfg["J_per_GeV"]
    geometry = read(cfg["radius_source_2877"])
    for key in cfg["geometry_key"]:
        geometry = geometry[key]
    radius = float(geometry)
    phi = (1+math.sqrt(5))/2
    points = []
    for s, t in itertools.product([-1, 1], repeat=2):
        points.extend([(0, s, t*phi), (s, t*phi, 0), (t*phi, 0, s)])
    unit = np.array(points)/math.sqrt(1+phi*phi)
    z = unit[:, 2]
    for powers in itertools.product(range(6), repeat=3):
        if sum(powers) <= 5:
            actual = np.prod(unit ** powers, axis=1).mean()
            assert abs(actual-sphere_moment(powers)) < 3e-15
    ideal = z/np.maximum(z, 0).sum()
    large, small = cfg["pair_counts_per_positive_vertex_large_small"]
    counts = np.where(z == 0, 0, np.sign(z)*np.where(abs(z) > .7, large, small))
    shots = int(np.maximum(counts, 0).sum())
    weights = counts/shots
    assert np.isclose(np.abs(weights).sum(), 2)
    mismatch = float(np.abs(weights-ideal).sum())
    center_field = pod_field(unit, weights, np.zeros(3))
    gain = float(center_field[2])
    assert np.linalg.norm(center_field[:2]) < 1e-14
    mass_eq = energy / cfg["c_m_per_s"]**2
    signal = cfg["G_SI"]*mass_eq*gain/radius**2
    zbig = float(z.max())
    offsets = {}
    directions = np.vstack((np.eye(3),unit,np.array([[1,2,3]])/math.sqrt(14)))
    for d in cfg["test_center_offsets_m"]:
        u = d/radius
        assert d + cfg["receiver_radius_m"] + cfg["outer_spherical_pod_radius_m_example"] < radius
        tail = 2*u**4*(5-3*u*u)/(gain*(1-u*u)**2)
        leakage = 3*mismatch*u*u/gain
        checked = max(np.linalg.norm(pod_field(unit,weights,u*v)-center_field)/gain for v in directions)
        assert checked <= tail+leakage+3e-15
        offsets[str(d)] = {"l3_bound":leakage, "l5_and_above_bound":tail,
                           "total_uniform_bound":tail+leakage, "sampled_directions_max":float(checked)}
    mass = cfg["ordinary_proof_mass_kg_per_pod"]
    def ordinary_field(d):
        # Difference of inverse squares, evaluated without cancellation at nm offsets.
        radial = 2*zbig*d*(2*radius-d)/(radius**2*(radius-d)**2)
        equatorial = 2*zbig*d/(radius**2+(zbig*d)**2)**1.5
        return cfg["G_SI"]*mass*(radial+equatorial)
    low, high = 0., 1e-6
    assert ordinary_field(high) > signal
    for _ in range(75):
        mid = (low+high)/2
        if ordinary_field(mid) < signal:
            low = mid
        else:
            high = mid
    d = (low+high)/2
    assert math.isclose(ordinary_field(d),signal,rel_tol=5e-14)
    return {"outer_receipt_J":energy,"Delta_m_kg":mass_eq,"R_m":radius,
            "paired_preparations_per_schedule":shots,"ideal_dimensionless_gain":float(ideal@z),
            "finite_schedule_gain":gain,"gain_relative_to_two_poles":gain/2,
            "l1_weight_mismatch":mismatch,"field_difference_m_s2":signal,
            "center_offset_bounds":offsets,"ordinary_mass_fixed_com":{"north_radial_inward_nm":d*1e9,
                "equatorial_z_shift_nm":zbig*d*1e9,"delta_field_m_s2":ordinary_field(d),
                "fixed_com_identity":"-2*m*zbig*d + 2*m*zbig*d = 0"}}


def compare(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(compare(x[k], y[k]) for k in x)
    if isinstance(x, str):
        return x == y
    return math.isclose(x, y, rel_tol=3e-12, abs_tol=max(abs(x)*1e-13,1e-35))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute(read("independent_inputs.json"))
    if args.write:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        assert compare(result,read("independent_results.json"))
        print("3894 independent OK")
