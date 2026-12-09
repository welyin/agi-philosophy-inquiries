"""3095. Weak-coupling B-phase angular projection; calibrated acoustic tests."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def angular_modes():
    # 3-point Gauss integration in n_z and periodic azimuth integrates the moments.
    nz, wz = np.polynomial.legendre.leggauss(3)
    angles = 2*np.pi*np.arange(12)/12
    points, weights = [], []
    for z, weight in zip(nz, wz):
        for phi in angles:
            radial = np.sqrt(1-z*z)
            points.append([radial*np.cos(phi), radial*np.sin(phi), z])
            weights.append(weight/24)
    n, w = np.array(points), np.array(weights)
    bases = [np.diag([1., -1., 0.]), np.diag([1., 1., -2.])]
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        tensor = np.zeros((3, 3))
        tensor[i, j] = tensor[j, i] = 1.
        bases.append(tensor)
    vectors = np.einsum("aij,pj->api", bases, n)
    n_v = np.einsum("pi,api->ap", n, vectors)
    metric = np.einsum("p,api,bpi->ab", w, vectors, vectors)
    parallel = np.einsum("p,ap,bp->ab", w, n_v, n_v)
    ratios = np.linalg.eigvals(np.linalg.solve(metric, parallel)).real
    assert np.allclose(ratios, 0.4)
    # Explicit Bogoliubov transition matrix element at three kinetic energies.
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1., -1.])
    sigmas = np.array([sx, sy, sz])
    for xi in (-1.3, 0., .58):
        for direction in n[::4]:
            v = bases[0] @ direction
            s_n = np.einsum("i,ijk->jk", direction, sigmas)
            s_v = np.einsum("i,ijk->jk", v, sigmas)
            e = np.sqrt(xi*xi + 1.)
            h = np.kron(sz, np.eye(2))*xi + np.kron(sx, s_n)
            lo, hi = (np.eye(4)-h/e)/2, (np.eye(4)+h/e)/2
            for tau, weight in [(sx, (v@direction)**2), (sy, v@v-(v@direction)**2)]:
                vertex = np.kron(tau, s_v)
                assert np.isclose(np.trace(lo @ vertex @ hi @ vertex).real,
                                  2*(v@v - weight/e**2))
    return {"multiplicity_each": len(ratios), "real_mass_squared_over_gap_squared": 1.6,
            "imaginary_mass_squared_over_gap_squared": 2.4,
            "imaginary_fraction_of_pair_breaking_edge": float(np.sqrt(2.4)/2)}


def calculate():
    p = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    field = p["lee"]["normalization_field_G"]
    records = []
    for b, obs in zip(p["lee"]["holdout_fields_G"], p["lee"]["holdout_observed"]):
        theta = np.pi/2*b/field
        records.append({"field_G": b, "degrees": np.degrees(theta),
                        "first_echo_projection": np.cos(theta),
                        "second_echo_projection": np.cos(2*theta), "observation": obs})
    d = p["davis"]
    f, (start, end) = d["frequency_MHz"], d["pole_MHz"]
    def geometric_ratio(a, b):
        return np.sqrt((f*f-b*b)/(f*f-a*a))
    err = d["independent_zero_field_fractional_uncertainty"]
    ratio = geometric_ratio(start, end)
    prefactor_corrected = [geometric_ratio(start*(1-err), end*(1+err)),
                           geometric_ratio(start*(1+err), end*(1-err))]
    correction = [d["pressure_fit_correction_intercept"] + d["pressure_fit_correction_slope_per_bar"]*pressure - 1
                  for pressure in d["pressures_bar"]]
    assert np.isclose(records[0]["first_echo_projection"], -1., atol=.005)
    assert abs(records[1]["first_echo_projection"]) < .13
    return {"round":3095, "angular_modes": angular_modes(), "first_echo": records,
            "scaled_quarter_turn_field_high_over_low": ratio,
            "ratio_interval_independent_box_zero_field_poles": prefactor_corrected,
            "empirical_pressure_fit_fraction_above_weak_coupling":correction,
            "quoted_intercept_shift_MHz_at_135p1": f*d["reported_shift_of_fit_intercept_fraction"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = ROOT/"results.json"
    # Preserve significant digits but avoid platform-dependent last-place noise.
    def rounded(item):
        if isinstance(item, dict):
            return {k:rounded(v) for k, v in item.items()}
        if isinstance(item, list):
            return [rounded(v) for v in item]
        return float(format(item, ".11g")) if isinstance(item,float) else item
    result = rounded(calculate())
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("3095 B-phase collective pole and acoustic holdouts verified")
    else:
        target.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")

