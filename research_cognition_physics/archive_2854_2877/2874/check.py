"""A single compact parked source and the exterior proper-time radar reading."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def compute():
    cfg = read("inputs.json")
    units = read(cfg["unit_dictionary"])
    c = units["physical_light_speed_m_s"]
    hbar = units["hbar_GeV_s"]
    planck = read(cfg["gravitational_scale"])["planck_energy_GeV"]
    mass = read(cfg["scalar_scale"])["higgs_mass_GeV"]
    a = read(cfg["dense_grid"])["initial_spacing_times_mass"]
    per_site = read(cfg["dense_clock"])["initial_bank_per_site_over_m"]
    density = per_site * mass**4 / a**3
    h0 = math.sqrt(8*math.pi*density/3) / (hbar*planck)
    window = read(cfg["old_window"])
    t = max(window["relative_window"]) * window["T_in_inverse_mass"] * hbar / mass
    protected_radius = 2*c/h0 * math.expm1(math.log1p(1.5*h0*t)/3)
    radius = cfg["initial_core_radius_over_cTstar"]*c*t
    assert radius > protected_radius
    def energy_at(r):
        return 4*math.pi*density*(r/(hbar*c))**3/3
    energy = energy_at(radius)
    min_energy = energy_at(protected_radius)
    schwarzschild_radius = (h0*radius/c)**2 * radius
    assert math.isclose(schwarzschild_radius, 2*energy*hbar*c / planck**2, rel_tol=1e-12)
    r1 = cfg["inner_station_initial_areal_radius_m"]
    u1 = schwarzschild_radius / r1
    storage = read(cfg["storage"])["archive_and_target_storage_s"]
    boundary = radius * (1+1.5*h0*storage/math.sqrt(1-u1))**(2/3)
    assert boundary < r1
    old_runs = read(cfg["baselines"])["runs"]
    outputs = {}
    for name, run in old_runs.items():
        length = run["common_baseline_km"]*1000
        u2 = schwarzschild_radius / (r1+length)
        rate = math.sqrt((1-u1)/(1-u2))
        sqrtf = math.sqrt(1-u1)
        radar_shift = 2/c * (-length*u1/(1+sqrtf) + sqrtf*schwarzschild_radius*
                              math.log1p(length/(r1-schwarzschild_radius)))
        proper_length_error = length*u1/(sqrtf*(1+sqrtf))
        outputs[name] = {
            "radar_shift_against_areal_separation_s": radar_shift,
            "outward_fractional_frequency_loss": (u1-u2)/((1-u2)*(1+rate)),
            "proper_length_minus_areal_upper_m": proper_length_error,
            "radar_absolute_shift_against_proper_length_upper_s": abs(radar_shift)+2*proper_length_error/c,
        }
    scale = read(cfg["mass_conversion"])["kg_GeV"]
    sparse = read(cfg["sparse_inventory"])["parked_total_GeV"]
    return {"initial_dust_H_per_s":h0,"Tstar_s":t,"causal_buffer_radius_m":protected_radius,
            "causal_buffer_energy_GeV":min_energy,"causal_buffer_mass_kg":min_energy/scale,
            "buffer_energy_over_old_sparse_parked":min_energy/sparse,
            "example_radius_m":radius,"example_mass_kg":energy/scale,
            "example_schwarzschild_radius_m":schwarzschild_radius,
            "initial_surface_compactness":schwarzschild_radius/radius,
            "surface_radius_at_end_upper_m":boundary,
            "required_inner_station_acceleration_m_per_s2":c*c*u1/(2*r1*math.sqrt(1-u1)),
            "outside_two_way_clocks":outputs}


def equal(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a: equal(a[key], b[key])
    else:
        assert math.isclose(a, b, rel_tol=2e-12, abs_tol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compute()
    if args.check:
        equal(data, read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    print("2874 compact source and radar PASS")

