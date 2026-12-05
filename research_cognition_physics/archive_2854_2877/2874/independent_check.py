"""High precision dust-ball volume, characteristic and exterior direct quadratures."""
import argparse
import json
import math
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 75
D = Decimal
HERE = Path(__file__).resolve().parent
PI = D("3.1415926535897932384626433832795028841971693993751058209749445923078")


def load(file):
    return json.loads((HERE / file).read_text(encoding="utf-8-sig"), parse_float=D)


def calc():
    prev = load("../2872/results.json")
    units = load("../2863/inputs.json")
    c = D(units["physical_light_speed_m_s"])
    hbar = D(units["hbar_GeV_s"])
    mass = D(load("../../archive_2824_2842/2837/inputs.json")["higgs_mass_GeV"])
    planck = D(load("../../archive_2824_2842/2834/inputs.json")["planck_energy_GeV"])
    a = D(load("../2865/inputs.json")["initial_spacing_times_mass"])
    bank = D(load("../2866/inputs.json")["initial_bank_per_site_over_m"])
    old = load("../2868/inputs.json")
    ts = D(old["T_in_inverse_mass"]) * D(old["relative_window"][-1]) * hbar / mass
    rho = bank * mass * (mass / a) ** 3
    hub = (8 * PI * rho / 3).sqrt() / (planck * hbar)
    radius = 2 * c * ts
    expansion = lambda t: ((1 + 3 * hub * t / 2).ln() * 2 / 3).exp()
    # t as independent variable, exact conformal distance; numerical Simpson check.
    distance = 2 * c / hub * (((1 + 3 * hub * ts / 2).ln() / 3).exp() - 1)
    intervals = 64
    values = [1 / expansion(ts * i / intervals) for i in range(intervals + 1)]
    quadrature = (values[0] + values[-1] + 4 * sum(values[1:-1:2])
                  + 2 * sum(values[2:-1:2])) * c * ts / (3 * intervals)
    assert abs(distance - quadrature) < distance * D("1e-24")
    mass_for_radius = lambda r: 4 * PI * rho * (r / (c * hbar)) ** 3 / 3
    total = mass_for_radius(radius)
    threshold = mass_for_radius(distance)
    mu = 2 * hbar * c * total / planck ** 2
    assert abs(mu - hub ** 2 * radius ** 3 / c ** 2) < mu * D("1e-65")
    r1 = D(100)
    f = lambda v: 1 - mu / v
    static_tau = D(".1")
    coord_limit = static_tau / f(r1).sqrt()
    sparse = D(prev["parked_total_GeV"])
    out = {
        "dust_only_density_GeV4": rho, "initial_H_per_s": hub,
        "Tstar_s": ts, "initial_radius_m": radius, "inward_comoving_depth_m": distance,
        "protected_initial_radius_m": radius - distance,
        "protected_areal_radius_at_Tstar_m": expansion(ts) * (radius - distance),
        "interior_mass_GeV": total, "minimum_causal_mass_GeV": threshold,
        "minimum_over_old_parked_mass": threshold / sparse, "schwarzschild_radius_m": mu,
        "max_areal_radius_0p1s_m": expansion(coord_limit) * radius,
        "kretschmann_at_station_per_m4": 12 * mu ** 2 / r1 ** 6,
        "rr_tidal_accel_per_separation_per_s2": c ** 2 * mu / r1 ** 3,
        "static_proper_acceleration_m_s2": c ** 2 * mu / (2 * r1 ** 2 * f(r1).sqrt()),
        "exterior_trials": {},
    }
    for name, entry in prev["trials"].items():
        length = D(entry["baseline_km"]) * 1000
        r2 = r1 + length
        integral = length + mu * ((r2 - mu) / (r1 - mu)).ln()
        dt = 2 * integral / c
        frequency = (f(r1) / f(r2)).sqrt()
        assert dt * f(r1).sqrt() < static_tau
        out["exterior_trials"][name] = {
            "coordinate_excess_s": dt - 2 * length / c,
            "proper_radar_shift_s": dt * f(r1).sqrt() - 2 * length / c,
            "one_way_frequency_fractional_shift": frequency - 1,
            "total_emitter_proper_time_s": dt * f(r1).sqrt(),
        }
    return out


def serialize(value):
    if isinstance(value, dict):
        return {k: serialize(v) for k, v in value.items()}
    return float(value)


def check(actual, stored):
    if isinstance(actual, dict):
        assert actual.keys() == stored.keys()
        for k in actual:
            check(actual[k], stored[k])
    else:
        assert math.isclose(actual, stored, rel_tol=2e-13, abs_tol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = serialize(calc())
    path = HERE / "independent_results.json"
    if args.check:
        check(result, json.loads(path.read_text(encoding="utf-8")))
        print("2874 independent direct source volume and null characteristics OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
