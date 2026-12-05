"""Composition bounds and complete paid-gap configurations, round 1942."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def response_row(length_ratio, opposite):
    across = math.hypot(1, length_ratio)
    battery_distance = math.hypot(1, 2*length_ratio) if opposite else 1
    return (1, -2/across, 1/battery_distance)


def dot(left, right):
    return sum(a*b for a, b in zip(left, right))


def coordinates(length_ratio, opposite):
    direction = -1 if opposite else 1
    return ((0, 0), (0, length_ratio)), ((1, 0), (1, direction*length_ratio))


def normalized_work(a, b, profile, weights):
    """Positive attraction sign; direct four-state energy, with positive baselines."""
    points_a, points_b = profile
    k_aa, k_ab, k_bb = weights
    matrix = ((k_aa, k_ab), (k_ab, k_bb))
    masses_a, masses_b = (7+a, 14-a), (11+b, 22-b)
    return sum(masses_a[i]*masses_b[j]*matrix[i][j] / math.dist(p, q)
               for i, p in enumerate(points_a) for j, q in enumerate(points_b))


def recover(observables):
    p1, p2, o1 = observables[:3]
    k_ab = (p2-p1)/(math.sqrt(2)-2/math.sqrt(5))
    k_bb = (p1-o1)/(1-1/math.sqrt(5))
    return p1+math.sqrt(2)*k_ab-k_bb, k_ab, k_bb


def calculate():
    parent = Path(__file__).resolve().parent
    source = json.loads((parent.parent/"1941"/"inputs.json").read_bytes())
    frequency = source["frequency_Hz"]["Rb"]
    h, c = source["h_J_s"], source["c_m_s"]
    coupled_mass = h*frequency/c**2
    gravity = 6.67430e-11
    hbar = h/(2*math.pi)
    d = 1.0
    phase_scale = gravity*coupled_mass**2/(d*hbar)

    angles = (13, 14, 15)
    # Eq. (8), (9), material factor 0.08; inputs are printed already rounded.
    llr = {str(angle): {label: rate/(6*math.pi*5*0.08*math.sin(math.radians(angle)))
                        for label, rate in (("k2d", 1.2e-15), ("LUNAR", 1.4e-14))}
           for angle in angles}
    assert abs(llr["14"]["LUNAR"]/7.7e-15-1) < .01
    settings = ((1, False), (2, False), (1, True), (2, True))
    rows = [response_row(*point) for point in settings]
    w = (1-1/math.sqrt(17))/(1-1/math.sqrt(5))
    candidates = {"universal": (1, 1, 1), "selective_second_mediator": (2, 1, 1),
                  "stronger_single_charge_on_atom": (4, 2, 1)}
    cases = {}
    for name, weights in candidates.items():
        values = [dot(row, weights) for row in rows]
        for index, setting in enumerate(settings):
            profile = coordinates(*setting)
            measured = sum((-1)**(a+b) * normalized_work(a, b, profile, weights)
                           for a, b in itertools.product(range(2), repeat=2))
            assert abs(measured-values[index]) < 2e-12
        decoded = recover(values)
        future = values[1]-w*(values[0]-values[2])
        assert max(abs(x-y) for x, y in zip(decoded, weights)) < 1e-12
        assert abs(future-values[3]) < 1e-12
        cases[name] = {"coefficients_aa_ab_bb": weights, "four_normalized_readings": values,
                       "from_first_three": decoded, "predicted_fourth": future,
                       "determinant": decoded[0]*decoded[2]-decoded[1]**2}
    radii = [recover(v) for v in itertools.product((-1, 1), repeat=3)]
    k_error = [max(abs(v[i]) for v in radii) for i in range(3)]
    det = (math.sqrt(2)-2/math.sqrt(5))*(1/math.sqrt(5)-1)
    # For the positive example (2,1,1), every inferred coefficient within the
    # independent three-reading radius. A conservative determinant lower bound.
    example_error = .01
    posdet = ((2-k_error[0]*example_error)*(1-k_error[2]*example_error)
              -(1+k_error[1]*example_error)**2)
    assert posdet > 0
    return {"sources": {"Kreuzer": "https://doi.org/10.1103/PhysRev.169.1007",
                        "LLR": "https://doi.org/10.1103/PhysRevLett.131.021401",
                        "Kreuzer_plate_mixture_mass_fractions_F_Br": [.76, .74],
                        "LLR_older_model": "https://doi.org/10.1103/PhysRevLett.57.21",
                        "G": "https://physics.nist.gov/cgi-bin/cuu/Value?bg",
                        "hyperfine": source["experimental_sources"]["Rb_frequency"]},
            "Kreuzer_fractional_density_central_width": [1.2e-5, 4.4e-5],
            "LLR_normal_points_1970_2022": 30172, "LLR_from_rounded_rates": llr,
            "LLR_publications_rounded_1sigma_k2d_LUNAR": [6.9e-16, 7.7e-15],
            "LLR_published_working_limit_with_factor_5": 3.9e-14,
            "Rb_hyperfine_Hz": frequency, "mass_gap_kg": coupled_mass,
            "separation_m": d, "G_gap_squared_over_d_J": gravity*coupled_mass**2/d,
            "phase_rad_per_s_per_unit": phase_scale,
            "physical_0p01_unit_1s_rad": example_error*phase_scale,
            "ordered_geometries": ["parallel_L1", "parallel_L2", "opposite_L1", "opposite_L2"],
            "rows": rows, "determinant_three_rows": det, "cases": cases,
            "fourth_row_difference_weight": w, "worst_fourth_closure_per_input_radius": 2+2*w,
            "max_coefficient_radii_per_input_radius": k_error,
            "second_mediator_det_lower_at_0p01_per_reading": posdet}


def printable(value):
    if isinstance(value, (tuple, list)):
        return [printable(item) for item in value]
    if isinstance(value, dict):
        return {key: printable(item) for key, item in value.items()}
    if isinstance(value, float):
        return float(f"{value:.11g}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    raw = (json.dumps(printable(calculate()), indent=2, sort_keys=True)+"\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if target.read_bytes() != raw:
            raise SystemExit("archived 1942 independent results differ")
    else:
        target.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
