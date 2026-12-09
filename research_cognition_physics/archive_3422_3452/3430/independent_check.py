"""Steady comoving isentropic support of the finite-shell clock-and-drift model."""
import argparse
import json
import math
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")
R = 40.0
MU = 1.0
A = 1 + MU / R


def lapse(r):
    return A - MU / r


def radius(n):
    return MU / (A - n)


def drift(r):
    n = lapse(r)
    return -n * math.sqrt((1 - n) * (1 + n))


def density(r):
    return 1 / (r * r * abs(drift(r)))


def sound2(r):
    n = lapse(r)
    return (A - n) * (1 - n * n) / (A + n - 2 * A * n * n)


def pressure_gradient(r):
    return -density(r) * MU / (r * lapse(r))**2


def waves(r, acoustic):
    n = lapse(r)
    speed = math.sqrt(sound2(r)) if acoustic else 1.
    return drift(r) - n * speed, drift(r) + n * speed


def simpson(f, lo, hi, panels):
    assert panels > 0 and panels % 2 == 0
    step = (hi - lo) / panels
    mid = math.fsum(4 * f(lo + j * step) for j in range(1, panels, 2))
    other = math.fsum(2 * f(lo + j * step) for j in range(2, panels, 2))
    return (f(lo) + f(hi) + mid + other) * step / 3


def integral(f, lo, hi):
    coarse = simpson(f, lo, hi, 1024)
    fine = simpson(f, lo, hi, 2048)
    assert math.isclose(coarse, fine, rel_tol=2e-10, abs_tol=2e-13)
    return fine


def equal_density_outer(r_inner, turn):
    target = density(r_inner)
    lo, hi = turn, R - 1e-7
    assert density(lo) < target < density(hi)
    for _ in range(64):
        mid = (lo + hi) / 2
        if density(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sound_echo(acoustic):
    r_inner, r_outer = 24., 25.
    inward = integral(lambda r: -1 / waves(r, acoustic)[0], r_inner, r_outer)
    outward = integral(lambda r: 1 / waves(r, acoustic)[1], r_inner, r_outer)
    clock_rate = math.sqrt(lapse(r_outer)**2 - drift(r_outer)**2)
    assert math.isclose(clock_rate, lapse(r_outer)**2, abs_tol=1e-15)
    return {"coordinate_inward": inward, "coordinate_outward": outward,
            "outer_fixed_clock_round_trip": (inward + outward) * clock_rate}


def results():
    n_sonic = 1 / A
    n_causal_edge = (-A + math.sqrt(A*A + 8)) / 2
    n_turn = (1 + math.sqrt(1 + 8*A*A)) / (4*A)
    sonic, causal_edge, turn = map(radius, (n_sonic, n_causal_edge, n_turn))
    assert 8 < sonic < 24 < 25 < causal_edge < turn < R
    assert abs(waves(sonic, True)[1]) < 1e-13
    assert abs(sound2(causal_edge) - 1) < 1e-11
    outer = equal_density_outer(20., turn)
    assert abs(density(outer)/density(20.) - 1) < 2e-14
    rows = []
    for r in (8., 16., 20., 24., 25., 29., 35.):
        n = lapse(r)
        nu = density(r)
        h = 1 / n
        eps = 1e-4
        numerical = (math.log(lapse(r-eps))-math.log(lapse(r+eps))) / (
            math.log(density(r+eps))-math.log(density(r-eps)))
        assert math.isclose(numerical, sound2(r), rel_tol=2e-7)
        number_flux = -r*r*nu*drift(r)
        energy_flux = number_flux * h * n
        cs2 = sound2(r)
        row = {"r": r, "proper_number_density": nu, "enthalpy_per_particle": h,
               "inward_count_and_Killing_energy_flux_per_solid_angle": [number_flux,energy_flux],
               "dP_dr": pressure_gradient(r), "required_sound_speed_squared": cs2}
        if 0 < cs2 <= 1:
            row["local_speed_relative_stationary_shell"] = abs(drift(r))/n
            row["coordinate_sound_inward_outward"] = list(waves(r, True))
        rows.append(row)
    return {"finite_shell": {"R": R, "mu": MU, "inner_radius": 8,
            "normalizations": "inward count flux per solid angle = h*lapse = c = 1"},
            "retained_lapse_critical_radii": {"outward_sound_stalls": sonic,
            "sound_speed_reaches_1": causal_edge, "proper_density_minimum": turn},
            "equal_proper_density_radii": [20., outer],
            "density_at_pair": [density(20.), density(outer)],
            "enthalpy_at_pair": [1/lapse(20.), 1/lapse(outer)],
            "same_shells_unit_lapse_enthalpy": [1.,1.],
            "pressure_inner_minus_outer_8_25": -integral(pressure_gradient, 8.,25.),
            "echo_from_r25_to_r24_and_back": {"barotropic_support": sound_echo(True),
            "unit_local_speed_probe": sound_echo(False)},
            "rows": rows}


def compare(observed, saved):
    if isinstance(observed, dict):
        assert observed.keys() == saved.keys()
        for key in observed:
            compare(observed[key], saved[key])
    elif isinstance(observed, list):
        assert len(observed) == len(saved)
        for x, y in zip(observed, saved):
            compare(x, y)
    elif isinstance(observed, str):
        assert observed == saved
    else:
        assert math.isclose(observed, saved, abs_tol=1e-12, rel_tol=1e-10)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    data = results()
    if args.check:
        compare(data, json.loads(OUT.read_text(encoding="utf-8")))
        print("3430 independent --check passed")
    else:
        OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
