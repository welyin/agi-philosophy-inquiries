"""Finite transverse free-body response to the two physical calorimeters of 2138."""
import argparse
import hashlib
import json
from math import cos, hypot, isclose, pi, sin, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def screening(axis, a, b):
    """Longitudinal relative acceleration per unit Gm and per initial diameter."""
    minus = (a*a + b*b - 2*a*b*axis) ** 1.5
    plus = (a*a + b*b + 2*a*b*axis) ** 1.5
    return ((a*axis-b)/minus - (a*axis+b)/plus)/(2*b)


def shear(angle, a, b):
    return screening(cos(angle), a, b) - screening(sin(angle), a, b)


def vector_read(angle, a, b, masses):
    """Independently evaluate four Newtonian forces with unequal, signed mass changes."""
    sources = [(side*a*cos(angle), side*a*sin(angle), mass)
               for side, mass in zip((1, -1), masses)]
    curvature = []
    for axis in (0, 1):
        accelerations = []
        for where in (-b, b):
            x, y = (where, 0.) if axis == 0 else (0., where)
            accelerations.append(sum(m*(sx-x if axis == 0 else sy-y)/hypot(sx-x, sy-y)**3
                                     for sx, sy, m in sources))
        curvature.append((accelerations[1]-accelerations[0])/(2*b))
    return curvature[0]-curvature[1]


def out(value):
    return float(format(value, ".11g"))


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    work = json.loads((HERE/cfg["source_record"]).read_bytes())["records_by_hub_sign"]["1"]["independent"]
    repeated = json.loads((HERE/cfg["reuse_record"]).read_bytes())["all_loaded_writes"][0]
    geo, units = cfg["geometry"], cfg["units"]
    a = geo["calorimeter_radius_m"]
    b1, b2 = geo["probe_half_diameters_m"]
    angle = pi*geo["third_orientation_rad_over_pi"]
    t = geo["illustrative_free_time_s"]
    scale = units["nominal_G_m3_per_kg_s2"]*units["illustrative_K_in_J"]/units["speed_of_light_m_per_s"]**2
    qs = {"fresh_all":work["mean_Q_over_K"], "fresh_page00_positive_work24":work["on_that_bin_mean_Q_over_K"],
          "use_two_all":repeated["second_mean_heat_over_K"]}
    assert work["mean_W_over_K"] == repeated["first_mean_heat_over_K"]
    for angle_test in (0, pi/8, pi/4, pi/2, 5*pi/8):
        for b in (b1, b2):
            for mass in ((1., 0.), (0., 1.), (-.7, 1.3), (.42, -.42)):
                value = vector_read(angle_test, a, b, mass)
                assert isclose(value, sum(mass)*shear(angle_test, a, b), abs_tol=2e-12)
                assert isclose(shear(angle_test+pi/2,a,b), -shear(angle_test,a,b), abs_tol=2e-12)
    readings = []
    for b in (b1, b2):
        closed = 2*a/(a*a-b*b)**2+(a*a+b*b)**-1.5
        assert isclose(closed, shear(0,a,b), rel_tol=2e-15)
        per_k = 2*scale*closed
        readings.append({"b_m":b, "newton_kernel_m_minus3":out(closed),
                         "oriented_difference_s_minus2_per_K":out(per_k),
                         "oriented_difference_s_minus2_by_sample":{s:out(q*per_k) for s,q in qs.items()},
                         "diameter_difference_m_for_0p1s_on_selected":out(qs["fresh_page00_positive_work24"]*per_k*b*t*t),
                         "eighth_turn_over_axial":out(shear(angle,a,b)/closed),
                         "fractional_excess_over_point_tide":out(closed/(3/a**3)-1)})
    # At either calorimeter radius, the axial endpoints have the same exact
    # scalar Newtonian potential and potential drop under any azimuthal rotation.
    masses=(1.3,-.7)
    for z in (-.11,0.,.19):
        for alpha in (0., angle, pi/2):
            potential=sum(-mass/sqrt((a*cos(alpha))**2+(a*sin(alpha))**2+z*z) for mass in masses)
            assert isclose(potential,-sum(masses)/hypot(a,z),abs_tol=1e-14)
    return {"source": {"K_used_only_as_illustrative_J":units["illustrative_K_in_J"],
                       "bin_probability_per_ready":work["page00_and_work_plus24_probability"],
                       "bin_probability_heat_negative":work["on_that_bin_P_Q_negative"],
                       "mean_Q_over_K":qs, "mean_W_both_writes_unselected_over_K":work["mean_W_over_K"],
                       "second_each_of_plus_minus24_unselected":repeated["second_plus_or_minus_24K_each"]},
            "two_apertures":readings,
            "second_over_first_acceleration_per_diameter":out(shear(0,a,b2)/shear(0,a,b1)),
            "point_limit_eighth_turn_over_axial":out(cos(2*angle)),
            "equal_diagonal_angle_signal":0.0}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if args.check:
        if dest.read_bytes()!=raw:
            raise ValueError("Source records or transverse force predictions changed")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
