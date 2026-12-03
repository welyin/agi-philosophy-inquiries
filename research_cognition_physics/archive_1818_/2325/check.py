"""Nearest-neighbour transmission between two equal-energy allocation doublets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def rounded(x):
    y = round(float(x), 9)
    return y if y else 0.0


def spectral_tables(size, beta, window):
    """Sum the unobserved z momentum; only store four square planes."""
    eig = 4*np.sin(np.pi*np.arange(size)/size)**2
    plane = eig[:, None] + eig[None, :]
    stat = np.zeros_like(plane)
    avg = np.zeros_like(plane)
    vacuum = np.zeros_like(eig)
    thermal = np.zeros_like(eig)
    for k, ez in enumerate(eig):
        s = plane+ez
        if k == 0:
            s[0, 0] = np.inf  # zero mode fixed; every source difference sums to zero
        w = np.sqrt(s)
        inv = 1/s
        sinc = np.zeros_like(w)
        finite = np.isfinite(w)
        sinc[finite] = np.sinc(w[finite]*window/np.pi)
        stat += inv/size
        avg += inv*(1-sinc)/size
        vacuum += (inv/w).mean(axis=0)/size
        thermal += (inv/(w*np.tanh(beta*w/2))).mean(axis=0)/size
    return np.fft.ifft2(stat).real, np.fft.ifft2(avg).real, vacuum, thermal


def direction_difference(green, radius, span):
    # Both source-return arms are parallel to y; left/right ports are separated along x.
    return 2*green[radius, 0]-green[radius, span]-green[radius, -span]


def independently_check_work(force):
    size = 12
    left = np.zeros((size,)*3)
    right = np.zeros_like(left)
    left[0, 0, 0], left[0, 3, 0] = force, -force
    right[2, 0, 0], right[2, 3, 0] = force, -force
    wave = 4*np.sin(np.pi*np.arange(size)/size)**2
    lap = wave[:, None, None]+wave[None, :, None]+wave[None, None, :]
    lap[0, 0, 0] = np.inf
    def relax(j):
        u = np.fft.ifftn(np.fft.fftn(j)/lap).real
        elastic = 0.
        residual = np.zeros_like(j)
        for axis in range(3):
            extension = u-np.roll(u, 1, axis)
            elastic += np.sum(extension**2)/2
            residual += extension-np.roll(extension, -1, axis)
        np.testing.assert_allclose(residual, j, atol=1e-12)
        return u, elastic-np.sum(j*u)
    ua, ea = relax(left)
    ub, eb = relax(right)
    _, eab = relax(left+right)
    value = eab-ea-eb
    np.testing.assert_allclose([value]*2, [-np.sum(ua*right), -np.sum(ub*left)], atol=1e-12)
    g, _, _, _ = spectral_tables(size, 1., 1.)
    np.testing.assert_allclose(value, -force**2*direction_difference(g, 2, 3), atol=1e-12)
    return rounded(value)


def check_local_strain_control(force, spans):
    """A line of biased bond lengths realizes equal and opposite end forces."""
    baselines = []
    for length in spans:
        position = np.arange(length + 1, dtype=float)
        displacement = np.sin(0.41*position) + 0.07*position
        strain = np.diff(displacement)
        baseline = length*force**2/8
        for sign in (-1, 1):
            local_energy = np.sum((strain - sign*force/2)**2)/2
            endpoint_work = sign*force*(displacement[0]-displacement[-1])/2
            np.testing.assert_allclose(local_energy, np.dot(strain, strain)/2
                                       + endpoint_work + baseline, atol=1e-12)
        baselines.append(rounded(baseline))
    return baselines


def calculate():
    cfg = read("inputs.json")
    splitting = read(cfg["source"])["resonant_contact"]["resonant_storage_gap"]
    force = splitting*cfg["shelf_energy_to_force"]
    data = []
    for n in cfg["box_lengths"]:
        beta, window = cfg["thermal_beta"], cfg["time_average_extent"]
        green, average, vacuum, thermal = spectral_tables(n, beta, window)
        values = []
        for d in cfg["reference_separations"]:
            if d >= n/2:
                continue
            form = 4*np.sin(np.pi*np.arange(n)*d/n)**2
            gammas = [force**2*np.mean(form*v)/4 for v in (vacuum, thermal)]
            energy = force**2*(green[0, 0]-green[0, d])
            kernels = [direction_difference(green, r, d) for r in cfg["probe_separations"]]
            values.append({"return_site_distance": d,
                           "mixed_energy_magnitudes": [rounded(force**2*k) for k in kernels],
                           "doubling_exponents": [rounded(np.log2(x/y)) for x, y in zip(kernels, kernels[1:])],
                           "elastic_dressing_energy": rounded(energy),
                           "log_visibility_cost_vacuum_thermal": list(map(rounded, gammas)),
                           "unread_medium_visibility_vacuum_thermal": [rounded(np.exp(-g)) for g in gammas]})
        r, d = cfg["finite_time_radius"], cfg["finite_time_reference_span"]
        exact = force**2*direction_difference(green, r, d)
        observed = force**2*direction_difference(average, r, d)
        norm = force**2*direction_difference(green, 0, d)
        gap = 2*np.sin(np.pi/n)
        certificate = norm/(window*gap)
        assert abs(observed-exact) < certificate
        data.append({"box_size": n, "ports": values,
                     "finite_time_average_at_fixed_ports": rounded(observed),
                     "static_at_fixed_ports": rounded(exact),
                     "finite_time_absolute_error": rounded(abs(observed-exact)),
                     "finite_time_upper_bound": rounded(certificate)})
    final = data[-1]["ports"]
    assert final[0]["doubling_exponents"][1] > 2.9
    assert final[-1]["doubling_exponents"][0] < 1.3
    assert final[-1]["elastic_dressing_energy"] < 1.6*final[0]["elastic_dressing_energy"]
    assert final[-1]["unread_medium_visibility_vacuum_thermal"][1] < .1
    return {"round": 2325, "force_increment": rounded(force),
            "four_corner_mixed_work_small_box": independently_check_work(force),
            "unrelaxed_bond_energy_per_path_in_span_order": check_local_strain_control(
                force, cfg["reference_separations"]),
            "large_distance_logarithm_coefficient_at_zero_temperature": rounded(force**2/(4*np.pi**2)),
            "large_distance_linear_coefficient_at_positive_temperature": rounded(force**2/(8*np.pi*beta)),
            "finite_box_observables": data, "new_physical_measurement": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    dest = HERE/"results.json"
    if parser.parse_args().check:
        if dest.read_bytes() != result:
            raise SystemExit("2325 reference mismatch")
    else:
        with dest.open("xb") as out:
            out.write(result)
    print("2325", hashlib.sha256(result).hexdigest()[:12])
