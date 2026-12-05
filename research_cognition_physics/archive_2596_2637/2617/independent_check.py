"""Check the on-shell neutron calorimeter/impulse relation independently in the CM."""

import argparse
import hashlib
import json
import math
from pathlib import Path


PROTON = 938.27208816
NEUTRON = 939.56542052
ELECTRON = 0.51099895
DELTA = NEUTRON - PROTON
OUTPUT = Path(__file__).with_name("independent_results.json")


def neutron_in_lab(energy, cosine_neutron_cm, missing_mass=ELECTRON):
    s = PROTON**2 + 2 * PROTON * energy
    cm_energy = math.sqrt(s)
    p_cm = math.sqrt(
        (s - (NEUTRON + missing_mass) ** 2)
        * (s - (NEUTRON - missing_mass) ** 2)
    ) / (2 * cm_energy)
    beta = energy / (PROTON + energy)
    gamma = (PROTON + energy) / cm_energy
    z = gamma * (p_cm * cosine_neutron_cm + beta * math.hypot(NEUTRON, p_cm))
    transverse = p_cm * math.sqrt(1 - cosine_neutron_cm**2)
    momentum = math.hypot(z, transverse)
    kinetic = momentum**2 / (math.hypot(NEUTRON, momentum) + NEUTRON)
    return kinetic, z, transverse


def predicted_z(energy, kinetic, missing_squared=ELECTRON**2):
    return DELTA + kinetic + (PROTON * kinetic + (missing_squared - DELTA**2) / 2) / energy


def inferred_energy(kinetic, z):
    return (PROTON * kinetic + (ELECTRON**2 - DELTA**2) / 2) / (z - DELTA - kinetic)


def r(x):
    return round(x, 9)


def calculate():
    tested = 0
    for energy in (2, 3, 4, 5, 6, 8):
        for j in range(-20, 21):
            kinetic, z, transverse = neutron_in_lab(energy, j / 20)
            assert abs(z - predicted_z(energy, kinetic)) < 4e-10
            assert abs(energy - inferred_energy(kinetic, z)) < 5e-8
            positron_energy = math.sqrt(ELECTRON**2 + transverse**2 + (energy - z)**2)
            assert abs(positron_energy - (energy - DELTA - kinetic)) < 1e-10
            tested += 1

    # Equal whole-system deposited energy and impulse, different neutron share.
    endpoints = []
    for cosine in (-1, 0, 1):
        kinetic, z, _ = neutron_in_lab(5, cosine)
        endpoints.append({"cos_neutron_cm": cosine, "Tn_keV": r(1000 * kinetic),
                          "pn_parallel_MeV_c": r(z)})
    intersection_t = (DELTA**2 - ELECTRON**2) / (2 * PROTON)
    intersection_z = DELTA + intersection_t
    maximum_z = math.sqrt(intersection_t * (2 * NEUTRON + intersection_t))
    assert abs((intersection_z**2 - maximum_z**2) - ELECTRON**2) < 1e-12

    # Physical truth is restricted to the stated T bin; errors are absolute bounds.
    t0, dt, read_error = 0.010, 0.00025, 0.020
    max_momentum = math.sqrt((t0 + dt) * (2 * NEUTRON + t0 + dt))
    axis_error = 2 * max_momentum * math.sin(math.radians(1) / 2)
    bands = {}
    for energy in (4, 5, 6):
        center = predicted_z(energy, t0)
        width = (1 + PROTON / energy) * dt + read_error + axis_error
        assert abs(center) < math.sqrt(t0 * (2 * NEUTRON + t0))
        bands[str(energy)] = {"z": r(center), "lower": r(center - width), "upper": r(center + width)}
    gap = predicted_z(5, t0) - predicted_z(6, t0)
    remaining = gap - (2 + PROTON / 5 + PROTON / 6) * dt - 2 * read_error
    max_angle = math.degrees(2 * math.asin(remaining / (4 * max_momentum)))
    guaranteed_margin = remaining - 2 * axis_error
    assert guaranteed_margin > 0 and max_angle > 1

    # A physically admissible e+ gamma recoil subsystem with a higher invariant mass.
    extra_squared = 0.25
    z_extra = predicted_z(5, t0, ELECTRON**2 + extra_squared)
    assert abs(z_extra) < math.sqrt(t0 * (2 * NEUTRON + t0))
    assert 5 - DELTA - t0 > math.sqrt(ELECTRON**2 + extra_squared)
    recovered = inferred_energy(t0, z_extra)
    assert abs((5 - recovered) * 2 * (z_extra - DELTA - t0) - extra_squared) < 1e-12
    for j in range(-10, 11):
        kinetic, z, _ = neutron_in_lab(5, j / 10, math.sqrt(ELECTRON**2 + extra_squared))
        assert inferred_energy(kinetic, z) < 5
        assert abs(z - predicted_z(5, kinetic, ELECTRON**2 + extra_squared)) < 4e-10

    return {
        "masses_MeV": {"m_p": PROTON, "m_n": NEUTRON, "m_e": ELECTRON},
        "independent_CM_boost_points": tested,
        "E5_MeV_neutron_examples": endpoints,
        "nonphysical_line_intersection": {"Tn_keV": r(1000 * intersection_t),
                                         "z": r(intersection_z), "max_allowed_z": r(maximum_z)},
        "T10keV_design_MeV_c": {
            "physical_half_bin_keV": 1000 * dt, "impulse_error": read_error,
            "axis_error_deg": 1, "bands_by_E_MeV": bands,
            "certified_5_6_gap": r(guaranteed_margin),
            "open_upper_angle_bound_deg": r(max_angle)},
        "radiative_example": {"E_MeV": 5, "Tn_keV": 10, "extra_mass_squared_MeV2": extra_squared,
                              "z_MeV_c": r(z_extra), "two_body_inferred_MeV": r(recovered)},
        "published_direction_analysis": {
            "source": "https://arxiv.org/html/2406.08359v2", "base_background_subtracted": 61029,
            "counts_xyz": [38307, 37867, 48155], "effective_counts_xyz": [22200, 22058, 28939],
            "mean_delayed_minus_prompt_mm_xyz": [10.84, 9.21, -1.87],
            "final_total_errors_mm_xyz": [0.65, 0.72, 0.40]}
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.check:
        if OUTPUT.read_bytes() != data:
            raise SystemExit("stored results differ")
    else:
        OUTPUT.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
