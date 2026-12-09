"""Independent harmonic-reference, winding parity and signed-flux tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def harmonic_reference(width, centre, delivery):
    # Rectangle quadrature of the normalized real-line phase wave packet.
    offset = np.linspace(-12 * width, 12 * width, 24001)
    phi = centre + offset
    weights = np.exp(-0.5 * (offset / width) ** 2)
    weights /= weights.sum()

    def characteristic(m):
        return np.dot(weights, np.exp(1j * m * phi))

    translated = [-1, 0, 1]
    def twirled(m):
        factors = [np.exp(2j * np.pi * n * m) for n in translated]
        return characteristic(m) * np.mean(factors)

    for m in range(-8, 9):
        np.testing.assert_allclose(twirled(m), characteristic(m), atol=2e-14)
        np.testing.assert_allclose(abs(characteristic(m)), math.exp(-(m * width)**2 / 2),
                                   atol=2e-14)
    assert abs(twirled(1 / 3)) < 1e-14
    sd_p = 1 / (2 * width)

    def signed_error(k):
        return 0.5 * math.erfc(math.sqrt(k) / (math.sqrt(2) * sd_p))

    def all_start_error(n):
        return sum(math.comb(n, k) * delivery**k * (1 - delivery)**(n-k) * signed_error(k)
                   for k in range(n+1))

    n_good = next(n for n in range(1, 100) if signed_error(n) <= 0.05)
    n_sent = next(n for n in range(1, 100) if all_start_error(n) <= 0.05)
    opposite_overlap = abs(characteristic(2))
    return {
        "visibility_single_winding": float(abs(characteristic(1))),
        "opposite_windings_reference_overlap": float(opposite_overlap),
        "optimal_single_reference_binary_success":
            float((1 + math.sqrt(1 - opposite_overlap**2)) / 2),
        "signed_P_read_single_success": 1 - signed_error(1),
        "signed_P_completed_for_95_percent": n_good,
        "signed_P_starts_for_95_percent_independent_heralded_loss": n_sent,
        "all_start_error_at_threshold": all_start_error(n_sent),
        "all_start_error_previous": all_start_error(n_sent - 1),
        "one_third_charge_phase_before_twirl": float(abs(characteristic(1 / 3))),
        "one_third_charge_phase_after_twirl": 0,
        "reference_P_variance": sd_p**2,
    }


def path_data(route, L):
    # A signed, integer current on the covering space, including negative steps.
    x = np.zeros(3, dtype=int)
    c = np.zeros(3, dtype=int)
    for step in route:
        axis = "xyz".index(step[-1])
        sign = -1 if step.startswith("-") else 1
        c[axis] += sign * (-1)**int((x.sum()-x[axis]) % 2)
        x[axis] += sign
    assert not np.any(x % L)
    return c, x // L


def unused_field_visibility(dev, z, reference_visibility):
    # A simultaneous straight loop has k_x=0, x-polarized current only.
    L = dev["cells_per_axis"]
    indices = np.indices((L, L))
    vy, vz = 4 * np.sin(np.pi * indices / L)**2
    frequencies = np.sqrt(vy + vz + 2*dev["lambda"]*vy*vz).ravel()[1:]
    vis = {}
    for temp in [0., *dev["temperatures_K"]]:
        occupancy = np.ones_like(frequencies)
        if temp:
            x = dev["Planck_Js"] * dev["f0_Hz"] * frequencies / (2*dev["Boltzmann_J_per_K"]*temp)
            occupancy = 1 / np.tanh(x)
        v = reference_visibility * math.exp(-z*np.sum(occupancy/frequencies)/(4*L))
        vis[str(temp)] = float(v)
    return vis


def calculate():
    cfg = read(HERE / "inputs.json")
    charge = read(HERE / cfg["charged"])
    device = read(HERE / cfg["neutral"])
    L = device["cells_per_axis"]
    phase = cfg["calibrated_positive_unit_flat_phase_rad"]
    ref = harmonic_reference(cfg["uniform_phase_gaussian_std_rad"], phase,
                             cfg["endpoint_success_lower"])
    # Include closed paths in every direction and short backtracking excursions.
    routes = [cfg["straight_path"], cfg["detour_path"]]
    for axis in "xyz":
        routes.append([axis] * L)
        routes.append(["-" + axis] * L)
    for a in "xyz":
        for b in "xyz":
            routes += [[a,b,"-"+a,"-"+b] + [a]*L, [b]+[a]*L+["-"+b]]
    for route in routes:
        c, winding = path_data(route, L)
        assert np.all(c % 2 == 0)
        assert (int(c.sum()) - L * int(winding.sum())) % 4 == 0
        if winding.sum() % 2:
            assert c @ c >= 4
    c1, _ = path_data(routes[0], L)
    c2, _ = path_data(routes[1], L)
    np.testing.assert_array_equal(c1, [6,0,0])
    np.testing.assert_array_equal(c2, [2,0,0])
    omega = math.sqrt(8 * (1 + 4*device["lambda"]))
    samples = {}
    for z in charge["z_examples"]:
        k = device["f0_Hz"] * z / (2 * L)
        samples[str(z)] = {
            "initial_reference_energy_over_h_Hz": k * ref["reference_P_variance"],
            "unit_wind_work_over_h_Hz_either_sign": k,
            "straight_and_detour_R_ratios":
                [int(c[0])**2 * z / (2 * L**3 * omega) for c in (c1,c2)],
            "straight_visibility_with_unreset_transverse_field":
                unused_field_visibility(device, z, ref["visibility_single_winding"]),
            "nonstraight_unit_x_wind_vacuum_visibility_upper":
                ref["visibility_single_winding"] * math.exp(-z * (8 - 1/L) / 16),
        }
    ideal_quadratures = {}
    for m in cfg["physical_carrier_charge_in_3705_units"]:
        a = np.exp(1j * (2*math.pi/3 + m * phase))
        amp = ref["visibility_single_winding"] if m else 1.
        ideal_quadratures[str(m)] = [float(amp * a.real), float(amp * a.imag)]
    return {"reference": ref, "circuits": samples, "ideal_quadratures": ideal_quadratures,
            "closed_paths_checked": len(routes)}


def check(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for k in actual:
            check(actual[k], saved[k])
    else:
        np.testing.assert_allclose(actual, saved, rtol=3e-13, atol=1e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        check(result, read(HERE / "independent_results.json"))
        print("3706 independent reference, signed flux and closed-path checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
