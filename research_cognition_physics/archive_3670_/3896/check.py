"""Reproduce transverse recoil diagnostics from Moore Lab's four frozen data files."""

import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path


HERE = Path(__file__).resolve().parent
DIGESTS = {
    "20230925": "eb59c5c73a558dc9a30445014e52f33c11461b95ca36b5eb7003cf681506ed9d",
    "20231030": "0ccea2593b3eff271ce3d5f461f2d73a86d4bec7f11e09d2ba46d149f258c2a1",
    "20231030_2": "7fd0b4c7ca92af06b8702d73d7550e03075e0fe9107f08ba475f8fcbbde3a9b4",
    "20231121": "5c62d2421cd1ac56b7d2d010dabd3ed4cbdc5d0d8bd0fc0b6936b63a1b87efd6",
}
CALIBRATION = [0.708, 0.763, 0.763]
SHELL = 270.0
SCALE_STRESS = 0.85
FIELDS = ["row", "charge_step_e", "x_sub", "y", "z", "background_count",
          "y_abs_tail_count", "z_abs_tail_count", "yz_shell_tail_count",
          "yz_shell_tail_count_scale_0_85", "yz_background_radius_q99",
          "all_pairings_max_tail", "all_pairings_max_tail_scale_0_85",
          "y_only_shell_tail_scale_0_85"]


def maximum_unpaired_tail(axis_y, axis_z, threshold):
    """Maximum over permutations with these exact two marginals."""
    smallest_first = sorted(map(abs, axis_y))
    largest_first = sorted(map(abs, axis_z), reverse=True)
    matched = 0
    for y in smallest_first:
        if math.hypot(y, largest_first[matched]) >= threshold:
            matched += 1
    return matched


class NumericReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            "numpy": {"ndarray", "dtype"},
            "numpy.core.multiarray": {"scalar", "_reconstruct"},
            "numpy._core.multiarray": {"scalar", "_reconstruct"},
        }
        if name not in allowed.get(module, set()):
            raise ValueError(f"Unrecognized object in frozen numeric file: {module}.{name}")
        return super().find_class(module, name)


def extract(directory):
    import numpy as np

    groups = {}
    for date, digest in DIGESTS.items():
        path = directory / f"{date}.pkl"
        if not path.exists():
            path = directory / date / f"pulse_recon_no_sub_refined_{date}.pkl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Data digest mismatch: {date}")
        with path.open("rb") as handle:
            source = NumericReader(handle).load()
        rows = []
        for index, event in enumerate(source.values(), 1):
            y, z = np.asarray(event["refined_OF_amps"])[1:] * CALIBRATION[1:]
            ny = np.asarray(event["random_recon"]["y"]) * CALIBRATION[1]
            nz = np.asarray(event["random_recon"]["z"]) * CALIBRATION[2]
            radius, noise = np.hypot(y, z), np.hypot(ny, nz)
            tail = [int(np.count_nonzero(scale * noise >= scale * radius - SHELL))
                    for scale in (1.0, SCALE_STRESS)]
            worst = [maximum_unpaired_tail(ny, nz, radius - SHELL / scale)
                     for scale in (1.0, SCALE_STRESS)]
            rows.append([
                index, round(event["charge_after"] - event["charge_before"]),
                round(float(event["refined_x_amp_sub"] * CALIBRATION[0]), 6),
                round(float(y), 6), round(float(z), 6), len(noise),
                int(np.count_nonzero(abs(ny) >= abs(y))),
                int(np.count_nonzero(abs(nz) >= abs(z))), *tail,
                round(float(np.quantile(noise, 0.99)), 6), *worst,
                int(np.count_nonzero(abs(ny) >= abs(y) - SHELL / SCALE_STRESS))])
        groups[date] = rows
    return {
        "published": "https://doi.org/10.1103/PhysRevLett.133.023602",
        "repository": "https://github.com/Moore-Lab/decay_analysis/tree/33d31f2f294605db90b155298c84909195d47fb7/data",
        "sha256": DIGESTS, "axes_calibration_in_public_plot_code": CALIBRATION,
        "published_notebook_calibration": {
            "20230925": "September notebook cell 33 includes October sphere 2 y and z calibration files.",
            "20231030": "Sphere 1 notebook cell 29 replaces all its z calibration files with sphere 2 files.",
            "20231030_2": "October sphere 2 signal, injected impulses and calibration-noise paths all point to sphere 2 in the reconstruction blocks.",
            "20231121": "November sphere 1 has its own two injected calibration runs; calibration-noise path points to October sphere 2. Per-event random backgrounds are from the November record."
        },
        "input_axes_units": "MeV/c after nominal plot-code scale",
        "single_alpha_budget_MeV_c": SHELL, "common_scale_stress": SCALE_STRESS,
        "source_alpha_kinetic_MeV": 8.8, "alpha_rest_MeV": 3727.3794118,
        "nominal_sphere_mass_pg": 23.0, "joules_per_eV": 1.602176634e-19,
        "c_m_s": 299792458, "columns": FIELDS, "groups": groups,
    }


def count_fraction(tail, n):
    return (tail + 1) / (n + 1)


def kinetic_eV(momentum, info):
    joules_per_ev = info["joules_per_eV"]
    p_si = momentum * 1e6 * joules_per_ev / info["c_m_s"]
    mass_kg = info["nominal_sphere_mass_pg"] * 1e-15
    return p_si ** 2 / (2 * mass_kg * joules_per_ev)


def calculate(info):
    assert info["columns"] == FIELDS
    groups, flagged = {}, []
    for date, rows in info["groups"].items():
        counts = {key: 0 for key in ("y_rank_1pct", "z_rank_1pct", "z_rank_5pct",
                                     "shell_1pct", "shell_1pct_scale_0_85",
                                     "all_pairings_1pct_scale_0_85")}
        for row in rows:
            (index, charge, x, y, z, n, cy, cz, c1, c2, q99, w1, w2, yonly) = row
            assert 999 <= n <= 1000 and 0 <= c1 <= c2 <= n
            assert c1 <= w1 <= w2 <= n and c2 <= w2
            py, pz, p1, p2 = [count_fraction(c, n) for c in (cy, cz, c1, c2)]
            counts["y_rank_1pct"] += py <= .01
            counts["z_rank_1pct"] += pz <= .01
            counts["z_rank_5pct"] += pz <= .05
            counts["shell_1pct"] += p1 <= .01
            counts["shell_1pct_scale_0_85"] += p2 <= .01
            counts["all_pairings_1pct_scale_0_85"] += count_fraction(w2, n) <= .01
            if p1 <= .01:
                r = math.hypot(y, z)
                flagged.append({
                    "group": date, "row": index, "charge_e": charge,
                    "xyz_MeV_over_c": [x, y, z], "transverse_radius": r,
                    "required_transverse_residual_nominal": r - SHELL,
                    "required_residual_at_stress_in_nominal_noise_units": r - SHELL / SCALE_STRESS,
                    "background_radius_q99": q99, "background_count": n,
                    "tail_counts_nominal_and_stress": [c1, c2],
                    "maximum_tail_counts_any_pairing_nominal_and_stress": [w1, w2],
                    "z_absolute_tail_count": cz,
                    "y_only_shell_tail_count_with_scale_stress": yonly,
                    "mechanical_kinetic_eV_if_all_transverse_is_physical": kinetic_eV(r, info)})
        groups[date] = {"events": len(rows), **counts}
    kinetic, rest = info["source_alpha_kinetic_MeV"], info["alpha_rest_MeV"]
    p_alpha = math.sqrt(kinetic * (kinetic + 2 * rest))
    return {
        "counts_by_series": groups,
        "totals": {k: sum(group[k] for group in groups.values()) for k in next(iter(groups.values()))},
        "maximum_main_alpha_momentum_MeV_over_c": p_alpha,
        "energy_eV_for_pure_max_alpha_impulse_in_nominal_sphere": kinetic_eV(p_alpha, info),
        "nominal_flags": flagged,
    }


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    from itertools import permutations

    test_y, test_z = [1, 3, 5, 9], [2, 4, 7, 8]
    for threshold in (0, 4, 5, 8, 10, 15):
        brute = max(sum(math.hypot(y, z) >= threshold
                        for y, z in zip(test_y, zs)) for zs in permutations(test_z))
        assert maximum_unpaired_tail(test_y, test_z, threshold) == brute
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=Path, help="Recreate compact input from the four digest-checked public pickles.")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "inputs.json"
    if args.extract:
        compact = extract(args.extract)
        if args.check:
            assert compact == json.loads(path.read_text(encoding="utf-8"))
        else:
            dump(path, compact)
    info = json.loads(path.read_text(encoding="utf-8"))
    result = calculate(info)
    path = HERE / "results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        dump(path, result)
    print(result["totals"])


if __name__ == "__main__":
    main()
